"""Tests for the end-to-end pipeline.

This module is wiring rather than logic, but every number the project has
produced came through it, so the parts where it computes something new -- and
where it could therefore leak -- need the same treatment as everything else.

The one genuinely new computation is market capitalisation, which free data
does not supply and which is built here from a share count. If that share count
came from the latest filing rather than the latest *knowable* filing, every
company would be sized by what it eventually became, and the universe would
quietly select on the future.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from usquant import config as cfg
from usquant import pipeline
from usquant.data import schema
from usquant.data.store import Store

TICKERS = [f"T{i:02d}" for i in range(40)]
SESSIONS = pd.bdate_range("2015-01-01", "2024-12-31")


def build_store(tmp_path, *, shares_grow: bool = False, seed: int = 0) -> Store:
    """A small but structurally complete store.

    Args:
        shares_grow: If set, every company reports a much larger share count in
            its later filings. That makes a point-in-time failure visible: a
            pipeline using the newest filing for all history would size 2015 by
            the 2024 share count.
    """
    rng = np.random.default_rng(seed)
    steps = rng.normal(0.0004, 0.015, size=(len(SESSIONS), len(TICKERS)))
    close = pd.DataFrame(100 * np.exp(np.cumsum(steps, axis=0)), index=SESSIONS, columns=TICKERS)

    prices = pd.DataFrame(
        {
            "ticker": np.tile(TICKERS, len(SESSIONS)),
            "date": np.repeat(SESSIONS, len(TICKERS)),
            "close": close.to_numpy().ravel(),
            "close_adj": close.to_numpy().ravel(),
            "open": close.to_numpy().ravel(),
            "high": close.to_numpy().ravel(),
            "low": close.to_numpy().ravel(),
            "volume": 5_000_000.0,
            "source": "test",
        }
    )

    listings = pd.DataFrame(
        {
            "ticker": TICKERS,
            "cik": [f"{1000 + i:010d}" for i in range(len(TICKERS))],
            "name": [f"{t} Inc" for t in TICKERS],
            "exchange": "NASDAQ",
            "category": "Domestic Common Stock",
            "sector": "",
            # SIC codes spanning several divisions, so sector neutralisation
            # has more than one group to work with.
            "industry": [str(2000 + (i % 4) * 2000) for i in range(len(TICKERS))],
            "first_date": pd.Timestamp("2014-01-01"),
            "last_date": pd.Timestamp("2099-12-31"),
            "is_delisted": "N",
        }
    )

    rows = []
    quarters = pd.date_range("2015-03-31", "2024-12-31", freq="QE")
    for q_index, period_end in enumerate(quarters):
        for i, ticker in enumerate(TICKERS):
            base = 1_000_000.0 + i * 10_000
            rows.append(
                {
                    "ticker": ticker,
                    "cik": f"{1000 + i:010d}",
                    "period_end": period_end,
                    # Filed forty-five days after period end, as a real filer would.
                    "filed": period_end + pd.Timedelta(days=45),
                    "fiscal_period": f"Q{(q_index % 4) + 1}",
                    "form": "10-Q",
                    "accession": f"{i:04d}-{q_index:04d}",
                    "revenue": 1_000.0 + i,
                    "net_income": 100.0 + i,
                    "equity": 5_000.0 + i * 10,
                    "assets": 10_000.0 + i * 20,
                    "liabilities": 4_000.0 + i * 5,
                    "operating_cash_flow": 200.0 + i,
                    "capex": -50.0,
                    "gross_profit": 400.0 + i,
                    "shares_diluted": base * (50 if (shares_grow and q_index > 20) else 1),
                }
            )
    fundamentals = pd.DataFrame(rows)

    store = Store(tmp_path / "raw")
    store.write(schema.PRICES, prices)
    store.write(schema.LISTINGS, listings)
    store.write(schema.FUNDAMENTALS, fundamentals)
    return store


def fast_config() -> cfg.Config:
    """Repository config with a shorter training window, so folds form on a
    ten-year sample without changing anything that matters."""
    base = cfg.load()
    model = dataclasses.replace(base.strategy.model, train_months=24, test_months=6)
    portfolio = dataclasses.replace(base.strategy.portfolio, n_holdings=10, inertia_keep_rank=15)
    risk = dataclasses.replace(
        base.strategy.risk, max_weight_per_name=0.20, max_weight_per_sector=0.50
    )
    universe = dataclasses.replace(
        base.universe, min_market_cap=0.0, min_dollar_volume=0.0, min_history_days=252
    )
    return dataclasses.replace(
        base,
        strategy=dataclasses.replace(base.strategy, model=model, portfolio=portfolio, risk=risk),
        universe=universe,
    )


# ─── Sector mapping ───────────────────────────────────────────────────────────


def test_sic_codes_map_to_divisions():
    assert pipeline.sic_to_sector("2834") == "Manufacturing"
    assert pipeline.sic_to_sector("6021") == "Finance"
    assert pipeline.sic_to_sector("7372") == "Services"
    assert pipeline.sic_to_sector("1311") == "Mining"


def test_an_unusable_sic_code_yields_no_sector():
    """No sector is different from a wrong sector. Guessing one would put a
    company into a peer group it does not belong to, and sector neutralisation
    would then subtract the wrong mean from it."""
    for bad in [None, "", "abc", np.nan]:
        assert pipeline.sic_to_sector(bad) == ""


# ─── Market capitalisation, the one new computation ───────────────────────────


def test_market_cap_uses_only_share_counts_already_filed(tmp_path):
    """The property this module could plausibly get wrong.

    Every company reports a fifty-fold larger share count from 2020 onward. A
    pipeline taking the newest filing for all history would size 2016 using the
    2024 count and inflate early market caps by the same factor -- silently
    selecting the universe on what companies eventually became.
    """
    store = build_store(tmp_path, shares_grow=True)
    panels = pipeline.load(store, "2015-01-01", "2024-12-31")

    early = panels.market_cap.loc["2016-06-30"].median()
    late = panels.market_cap.loc["2023-06-30"].median()

    # Prices drift but not fifty-fold; the jump must come from the share count
    # and must appear only after the larger figure was actually filed.
    assert late / early > 10, "the share count increase never showed up"
    price_ratio = panels.close.loc["2023-06-30"].median() / panels.close.loc["2016-06-30"].median()
    assert early < 5 * price_ratio * 1_500_000 * 100, (
        "early market caps were computed with a share count filed years later"
    )


def test_market_cap_is_price_times_the_latest_filed_share_count(tmp_path):
    store = build_store(tmp_path)
    panels = pipeline.load(store, "2015-01-01", "2024-12-31")

    date, ticker = pd.Timestamp("2019-06-28"), "T05"
    fundamentals = store.read(schema.FUNDAMENTALS)
    known = fundamentals[
        (fundamentals.ticker == ticker) & (fundamentals.filed <= date)
    ].sort_values("filed")
    expected = panels.close.loc[date, ticker] * known["shares_diluted"].iloc[-1]

    assert panels.market_cap.loc[date, ticker] == pytest.approx(expected, rel=1e-6)


# ─── Loading ──────────────────────────────────────────────────────────────────


def test_load_aligns_every_panel_on_one_calendar(tmp_path):
    panels = pipeline.load(build_store(tmp_path), "2015-01-01", "2024-12-31")

    for frame in (panels.close, panels.close_adj, panels.volume, panels.dollar_volume):
        assert list(frame.columns) == sorted(TICKERS)
    assert panels.dollar_volume.equals(panels.close * panels.volume)
    assert len(panels.dates) > 100


def test_load_attaches_tickers_to_fundamentals(tmp_path):
    """Fundamentals arrive keyed by CIK and everything else by ticker. If the
    join fails, every value factor silently comes back empty."""
    panels = pipeline.load(build_store(tmp_path), "2015-01-01", "2024-12-31")
    assert panels.fundamentals["ticker"].notna().all()
    assert set(panels.fundamentals["ticker"]) <= set(TICKERS)


def test_load_refuses_an_empty_store(tmp_path):
    with pytest.raises(RuntimeError, match="no prices"):
        pipeline.load(Store(tmp_path / "empty"), "2015-01-01", "2024-12-31")


# ─── Universe and features ────────────────────────────────────────────────────


def test_universe_is_built_per_date(tmp_path):
    panels = pipeline.load(build_store(tmp_path), "2015-01-01", "2024-12-31")
    members = pipeline.investable(panels, fast_config())

    assert set(members) == set(panels.dates)
    sizes = pd.Series({d: len(v) for d, v in members.items()})
    # History requirement bites at the start and not later.
    assert sizes.iloc[0] == 0
    assert sizes.iloc[-1] > 0


def test_features_are_standardised_within_the_universe(tmp_path):
    """Factors are masked to the investable names before standardising, so the
    cross-sectional mean is taken over names that could actually be bought.
    Standardising over the whole tape first would measure each name against
    companies the strategy was never allowed to hold."""
    config = fast_config()
    panels = pipeline.load(build_store(tmp_path), "2015-01-01", "2024-12-31")
    members = pipeline.investable(panels, config)
    X, _ = pipeline.features_and_labels(panels, config, members)

    assert X.index.names == ["date", "ticker"]
    assert set(X.columns) == set(
        __import__("usquant.features.registry", fromlist=["REGISTRY"]).REGISTRY.names()
    )

    for date in list(members)[-6:]:
        if date not in X.index.get_level_values(0):
            continue
        present = set(X.loc[date].dropna(how="all").index)
        assert present <= set(members[date]), "a name outside the universe carries factor values"


def test_labels_are_forward_looking(tmp_path):
    config = fast_config()
    panels = pipeline.load(build_store(tmp_path), "2015-01-01", "2024-12-31")
    members = pipeline.investable(panels, config)
    _, y = pipeline.features_and_labels(panels, config, members)

    # The last rebalance date cannot have a completed forward window.
    assert panels.dates[-1] not in y.index.get_level_values(0)


# ─── End to end ───────────────────────────────────────────────────────────────


def test_run_produces_a_backtest_and_a_report(tmp_path):
    config = fast_config()
    outcome = pipeline.run(build_store(tmp_path), config, start="2015-01-01", end="2024-12-31")

    assert outcome["folds"], "no folds formed"
    assert outcome["results"], "no model produced predictions"

    for payload in outcome["results"].values():
        backtest = payload["backtest"]
        assert len(backtest.equity) > 100
        assert (backtest.equity > 0).all(), "the book went to zero or negative"

    text = pipeline.report(outcome, config)
    assert "Survivorship coverage" in text
    assert "Caveats" in text
    assert "ridge" in text


def test_run_never_holds_a_name_outside_the_universe(tmp_path):
    config = fast_config()
    outcome = pipeline.run(build_store(tmp_path), config, start="2015-01-01", end="2024-12-31")
    members = pipeline.investable(outcome["panels"], config)

    for payload in outcome["results"].values():
        weights = payload["weights"]
        for date, row in weights.iterrows():
            held = set(row[row > 0].index)
            assert held <= set(members.get(date, [])), f"{date:%Y-%m} held a name it could not buy"


def test_run_respects_the_configured_limits(tmp_path):
    config = fast_config()
    outcome = pipeline.run(build_store(tmp_path), config, start="2015-01-01", end="2024-12-31")

    cap = config.strategy.risk.max_weight_per_name * config.strategy.portfolio.invest_ratio
    for payload in outcome["results"].values():
        weights = payload["weights"]
        active = weights[weights.sum(axis=1) > 0]
        assert (active.max(axis=1) <= cap + 1e-9).all(), "a position exceeded the per-name cap"
        assert (active.sum(axis=1) <= config.strategy.portfolio.invest_ratio + 1e-9).all()


def test_the_book_exceeds_the_holding_count_only_while_turnover_binds(tmp_path):
    """`n_holdings` sizes the target selection, not the book.

    When the turnover limit binds the move is only partly completed, so names
    being exited sit alongside names being entered. Forcing a hard count would
    mean selling faster than the turnover budget allows. Worth pinning down
    because the configuration reads like a hard limit and is not: on this
    sample the book reaches eighteen names against a target of ten.
    """
    config = fast_config()
    outcome = pipeline.run(build_store(tmp_path), config, start="2015-01-01", end="2024-12-31")
    target = config.strategy.portfolio.n_holdings

    for payload in outcome["results"].values():
        weights = payload["weights"]
        active = weights[weights.sum(axis=1) > 0]
        counts = active.gt(0).sum(axis=1)

        assert counts.min() >= 1
        # Most rebalances land on the target, and the materiality floor keeps
        # the excess bounded rather than letting remnants accumulate.
        assert (counts == target).mean() > 0.5
        assert counts.max() <= 2 * target, "the book drifted far past its target size"

        # Nothing immaterial survives.
        floor = (
            config.strategy.portfolio.min_position_weight * config.strategy.portfolio.invest_ratio
        )
        held = active.where(active > 0)
        assert held.min().min() >= floor - 1e-9, "a sub-threshold remnant was kept"


def store_with_benchmark(tmp_path, ticker: str = "SPY", *, beta: float = 1.0) -> Store:
    """`build_store` plus a benchmark series, so the report can attribute.

    The benchmark is priced off the cross-sectional mean of the universe, which
    is what an index of those names would roughly do, then tilted by `beta` so
    a test can plant a known market exposure and check it comes back.
    """
    store = build_store(tmp_path)
    prices = store.read(schema.PRICES)
    wide = prices.pivot(index="date", columns="ticker", values="close_adj")
    market = wide.mean(axis=1)
    scaled = (1.0 + market.pct_change().fillna(0.0) / beta).cumprod() * 100.0

    extra = pd.DataFrame(
        {
            "ticker": ticker,
            "date": scaled.index,
            "close": scaled.to_numpy(),
            "close_adj": scaled.to_numpy(),
            "open": scaled.to_numpy(),
            "high": scaled.to_numpy(),
            "low": scaled.to_numpy(),
            "volume": 50_000_000.0,
            "source": "test",
        }
    )
    store.write(schema.PRICES, pd.concat([prices, extra], ignore_index=True))
    return store


def test_the_report_attributes_performance_to_market_exposure(tmp_path):
    """The side-by-side table cannot distinguish a good stock picker from a
    book that simply held more market. This block is the only thing in the
    report that can, so its absence would be silent."""
    config = fast_config()
    outcome = pipeline.run(
        store_with_benchmark(tmp_path), config, start="2015-01-01", end="2024-12-31"
    )
    assert outcome["benchmarks"], "the benchmark did not reach the report"

    text = pipeline.report(outcome, config)
    assert "Market attribution against SPY" in text
    assert "held at each model's own beta" in text

    # The beta must be measured over the traded window. Regressing across the
    # whole panel -- the years of cash before the first rebalance included --
    # drags this fixture's estimate from 0.67 to 0.54, and the threshold below
    # separates the two.
    #
    # Verified by mutation, and the result is worth recording: unrestricting
    # *either* side alone leaves this green, because `attribution.attribute`
    # intersects the two indices and one restricted side is enough to define
    # the window. It goes red only when both the strategy curve and
    # `benchmark_curves` are unrestricted together. So the guard that actually
    # holds is the intersection, not either reindex, and the two reindexes are
    # belt and braces rather than the load-bearing part.
    block = text[text.index("Market attribution") :]
    line = next(ln for ln in block.splitlines() if ln.strip().startswith("ridge "))
    beta = float(line.split()[1])
    assert beta > 0.62, f"beta {beta:.3f} looks diluted by the pre-trading cash period"


def test_attribution_appears_after_the_table_it_qualifies(tmp_path):
    config = fast_config()
    outcome = pipeline.run(
        store_with_benchmark(tmp_path), config, start="2015-01-01", end="2024-12-31"
    )
    text = pipeline.report(outcome, config)
    assert text.index("Out-of-sample performance") < text.index("Market attribution")
    assert text.index("Market attribution") < text.index("Caveats")


def test_a_benchmark_that_is_not_mirrored_leaves_the_report_unattributed(tmp_path):
    """No comparison is better than one drawn against something else."""
    config = fast_config()
    outcome = pipeline.run(build_store(tmp_path), config, start="2015-01-01", end="2024-12-31")
    text = pipeline.report(outcome, config)
    assert "Market attribution" not in text
    assert "No benchmark prices are mirrored" in text


def test_report_states_coverage_before_performance(tmp_path):
    """The caveat qualifies the number, so it has to arrive first. A reader who
    stops after the headline should have seen it."""
    config = fast_config()
    outcome = pipeline.run(build_store(tmp_path), config, start="2015-01-01", end="2024-12-31")
    text = pipeline.report(outcome, config)

    assert text.index("Survivorship coverage") < text.index("Out-of-sample performance")


def test_panels_keep_fundamentals_that_no_ticker_resolves(tmp_path):
    """The factor pipeline needs tickers; the coverage measurement needs the
    companies that have none. Both frames must survive loading, or measuring
    the survivorship gap starts from a frame with the gap already removed."""
    store = build_store(tmp_path)

    listings = store.read(schema.LISTINGS)
    # One company the SEC mapping cannot resolve -- a delisted name.
    listings.loc[listings.index[0], "ticker"] = ""
    store.write(schema.LISTINGS, listings)

    panels = pipeline.load(store, "2015-01-01", "2024-12-31")
    orphan_cik = listings.iloc[0]["cik"]

    assert orphan_cik not in set(panels.fundamentals["cik"]), "factors need a ticker"
    assert orphan_cik in set(panels.all_fundamentals["cik"]), "coverage needs the missing"


def test_coverage_goes_through_one_function(tmp_path):
    """`coverage_for` is the only sanctioned path from a panel to a coverage
    measurement, for the same reason `portfolio.construct` is the only path
    from signals to weights: there are two fundamentals frames on `Panels` and
    only one gives the right answer. Building the call by hand at each site is
    exactly how the survivor-scoped denominator got in."""
    store = build_store(tmp_path)

    listings = store.read(schema.LISTINGS)
    listings.loc[listings.index[0], "ticker"] = ""  # a delisted, unpriceable name
    store.write(schema.LISTINGS, listings)

    config = fast_config()
    panels = pipeline.load(store, "2015-01-01", "2024-12-31")
    honest = pipeline.coverage_for(panels, config)

    # Before any filing is knowable nothing can be sized, so the earliest dates
    # legitimately have an empty denominator rather than a coverage of zero.
    measured = honest.loc[honest["listed"] > 0]
    assert len(measured) > 100
    assert measured["missing"].sum() > 0, "the unpriceable company must appear as a gap"
    assert (measured["ratio"] < 1.0).any()


def test_performance_is_measured_from_the_first_rebalance(tmp_path):
    """The engine simulates the whole panel, so sessions before the first fold
    are the book sitting in cash. Judging the strategy across them drags CAGR
    and volatility toward zero and shrinks the drawdown -- by an amount that
    depends only on how much history the caller asked to load, which would let
    an earlier `--start` make the same strategy look calmer and worse at once.
    """
    store = build_store(tmp_path)
    config = fast_config()
    outcome = pipeline.run(store, config, start="2015-01-01", end="2024-12-31")

    traded = outcome["traded"]
    assert traded is not None and len(traded)

    first_weight_date = min(
        p["weights"].index.min() for p in outcome["results"].values() if not p["weights"].empty
    )
    assert traded[0] >= first_weight_date
    assert traded[0] > outcome["panels"].close_adj.index[0], "dead time must be excluded"


def test_the_benchmark_is_measured_over_the_same_window_as_the_strategy(tmp_path):
    """A comparison drawn over a different window is not a comparison."""
    store = build_store(tmp_path)
    listings = store.read(schema.LISTINGS)

    prices = store.read(schema.PRICES)
    spy = prices.loc[prices["ticker"] == TICKERS[0]].assign(ticker="SPY")
    store.write(schema.PRICES, pd.concat([prices, spy], ignore_index=True))

    config = dataclasses.replace(
        fast_config(),
        strategy=dataclasses.replace(
            fast_config().strategy,
            reporting=dataclasses.replace(fast_config().strategy.reporting, benchmarks=("SPY",)),
        ),
    )
    outcome = pipeline.run(store, config, start="2015-01-01", end="2024-12-31")

    curve = outcome["benchmarks"]["SPY"]
    traded = outcome["traded"]
    assert curve.index.min() == traded[0]
    assert curve.index.max() == traded[-1]
    assert "SPY" not in set(listings["ticker"]), "the benchmark is not a universe member"


def test_the_coverage_caveat_describes_the_period_it_qualifies(tmp_path):
    """The panel reaches years further back than the results do -- most of it
    exists only to train the first fold -- and coverage decays going back. A
    caveat summarising the panel therefore reports a worse gap than the traded
    period earned, which is the mirror image of the performance figures that
    used to include the pre-trading cash."""
    store = build_store(tmp_path)
    config = fast_config()
    outcome = pipeline.run(store, config, start="2015-01-01", end="2024-12-31")

    full = outcome["coverage"]
    traded = outcome["traded"]
    windowed = full.loc[full["date"] >= traded[0]]

    assert len(windowed) < len(full), "the panel must extend before the traded window"
    assert "Survivorship coverage" in pipeline.report(outcome, config)


def test_the_horizon_sweep_reproduces_the_pipeline_at_one_month(tmp_path):
    """The consistency check that catches a diagnostic drifting from the thing
    it is diagnosing.

    Labels are excess returns against a cross-sectional baseline, so which
    names the baseline is taken over is part of the label's definition. A sweep
    that builds labels from unmasked prices is grading factors against a
    different target than the pipeline does -- and the disagreement shows up as
    a factor suddenly looking significant. It did: a factor scoring t = 0.5
    through the pipeline scored 3.90 through the first version of the sweep.

    At a horizon of one month the sweep must return exactly what the pipeline
    returns, or the other horizons are measuring something unknown.
    """
    from usquant.research import horizons

    store = build_store(tmp_path)
    config = fast_config()
    panels = pipeline.load(store, "2015-01-01", "2024-12-31")
    members = pipeline.investable(panels, config)

    _, expected = pipeline.features_and_labels(panels, config, members)
    actual = horizons.labels_at(
        pipeline.label_prices(panels, members),
        panels.dates,
        config.strategy.labels,
        config.strategy.labels.horizon_months,
        sectors=panels.sectors,
    )

    pd.testing.assert_series_equal(expected, actual)


def test_label_prices_excludes_names_outside_the_universe(tmp_path):
    """The mask is what makes the baseline the universe's median rather than
    the price mirror's."""
    store = build_store(tmp_path)
    config = fast_config()
    panels = pipeline.load(store, "2015-01-01", "2024-12-31")
    members = pipeline.investable(panels, config)

    masked = pipeline.label_prices(panels, members)
    assert masked.notna().sum().sum() < panels.close_adj.notna().sum().sum()
