"""Tests for the factor registry, library, and cross-sectional pipeline.

The most valuable test here is `test_no_factor_can_see_the_future`, which
sweeps every registered factor rather than naming any. A factor added later
inherits it automatically, which is the point: the guarantee should not depend
on whoever adds the next factor remembering to write the test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from usquant.features import library, pipeline  # noqa: F401  (import populates registry)
from usquant.features.registry import (
    REGISTRY,
    FactorError,
    FactorInputs,
    Registry,
    as_of_sample,
    safe_divide,
)

TICKERS = [f"T{i:02d}" for i in range(20)]
SESSIONS = pd.bdate_range("2019-01-01", "2024-12-31")
REBALANCES = pd.date_range("2021-01-31", "2024-11-30", freq="ME")


def panel(seed: int = 0) -> FactorInputs:
    """A synthetic but structurally realistic input bundle."""
    rng = np.random.default_rng(seed)

    steps = rng.normal(0.0005, 0.02, size=(len(SESSIONS), len(TICKERS)))
    close_adj = pd.DataFrame(
        100 * np.exp(np.cumsum(steps, axis=0)), index=SESSIONS, columns=TICKERS
    )
    volume = pd.DataFrame(
        rng.lognormal(13, 0.5, size=(len(SESSIONS), len(TICKERS))),
        index=SESSIONS,
        columns=TICKERS,
    )
    market_cap = close_adj * 1e7

    # Quarterly filings, resolved point-in-time upstream.
    rows = []
    for date in REBALANCES:
        for i, ticker in enumerate(TICKERS):
            rows.append(
                {
                    "as_of_date": date,
                    "ticker": ticker,
                    "net_income": 100.0 + i,
                    "revenue": 1_000.0 + 10 * i,
                    "equity": 5_000.0 + 50 * i,
                    "assets": 10_000.0 + 100 * i,
                    "liabilities": 4_000.0 + 40 * i,
                    "operating_cash_flow": 200.0 + 5 * i,
                    "capex": -50.0 - i,
                    "gross_profit": 400.0 + 8 * i,
                    # Present because market cap is derived from it, so any
                    # name missing it already fails the universe size screen.
                    "shares_diluted": 1_000_000.0 + 10_000 * i,
                }
            )
    fundamentals = pd.DataFrame(rows).set_index(["as_of_date", "ticker"]).sort_index()

    return FactorInputs(
        dates=REBALANCES,
        close_adj=close_adj,
        close=close_adj,
        volume=volume,
        dollar_volume=close_adj * volume,
        market_cap=market_cap,
        fundamentals=fundamentals,
        insider=insider_filings(rng),
    )


def insider_filings(rng: np.random.Generator) -> pd.DataFrame:
    """Form 4 transactions spread across the sample.

    Deliberately messy in the ways the real data is: a mix of open-market and
    compensation codes, some amendments, and a filing lag that is usually two
    days and occasionally months.
    """
    rows = []
    codes = ["P", "S", "A", "M", "F", "G"]
    for day in pd.bdate_range(SESSIONS[0], SESSIONS[-1], freq="7D"):
        for i, ticker in enumerate(TICKERS):
            if rng.random() > 0.35:
                continue
            lag = int(rng.choice([2, 2, 2, 3, 45, 160]))
            rows.append(
                {
                    "accession": f"{ticker}-{day:%Y%m%d}",
                    "trans_sk": f"{i}",
                    "cik": f"{1000 + i:010d}",
                    "ticker": ticker,
                    "filed": day + pd.Timedelta(days=lag),
                    "period_of_report": day,
                    "form": "4/A" if rng.random() < 0.05 else "4",
                    "owner_cik": f"{9000 + int(rng.integers(0, 4)):010d}",
                    "owner_relationship": str(
                        rng.choice(["Officer", "Director", "TenPercentOwner"])
                    ),
                    "n_owners": 1,
                    "trans_date": day,
                    "trans_code": str(rng.choice(codes)),
                    "shares": float(rng.integers(100, 50_000)),
                    "price": float(rng.uniform(10, 200)),
                    "acquired_disposed": "A",
                    "direct_indirect": "D",
                    "shares_owned_after": 100_000.0,
                }
            )
    return pd.DataFrame(rows)


# ─── The property that sweeps every factor ────────────────────────────────────


def test_no_factor_can_see_the_future():
    """The guarantee that matters, applied to the whole registry at once.

    Every factor is computed twice. The second time, all daily data after a cut
    date is replaced with noise a hundred times larger. Values at or before the
    cut must be identical: if a factor reaches forward -- through a centred
    window, an interpolation, a backward fill -- the corrupted future leaks
    backwards and the comparison fails.

    Written as a sweep rather than per factor deliberately. Anyone adding a
    factor gets this check without having to remember it.

    It has one blind spot worth stating. The probe only detects a reach that
    crosses the cut, so a leak of a day or two at a date well before the cut
    slips through -- and month-end rebalance dates that fall on trading days
    resolve the same way whether sampling looks backward or forward. The
    dedicated `as_of_sample` tests below cover that case; neither check
    subsumes the other.
    """
    cut = pd.Timestamp("2023-06-30")
    clean = panel()

    rng = np.random.default_rng(99)
    future = clean.close_adj.index > cut

    corrupted_close = clean.close_adj.copy()
    corrupted_close.loc[future] = corrupted_close.loc[future] * rng.uniform(
        5, 100, size=corrupted_close.loc[future].shape
    )
    corrupted_volume = clean.volume.copy()
    corrupted_volume.loc[future] = corrupted_volume.loc[future] * 1000

    # Insider filings after the cut are inflated too. Without this the insider
    # factors pass the sweep for free -- and their trailing aggregation over
    # filing dates is exactly where a leak would live, since bucketing on
    # `trans_date` instead of `filed` would pull months of later filings back
    # across the cut.
    corrupted_insider = clean.insider.copy()
    later = corrupted_insider["filed"] > cut
    corrupted_insider.loc[later, "shares"] *= 10_000
    corrupted_insider.loc[later, "price"] *= 100

    dirty = FactorInputs(
        dates=clean.dates,
        close_adj=corrupted_close,
        close=corrupted_close,
        volume=corrupted_volume,
        dollar_volume=corrupted_close * corrupted_volume,
        market_cap=corrupted_close * 1e7,
        fundamentals=clean.fundamentals,
        insider=corrupted_insider,
    )

    before_cut = clean.dates[clean.dates <= cut]
    assert len(before_cut) > 12, "need a meaningful stretch of dates before the cut"

    for name in REGISTRY.names():
        original = REGISTRY.get(name).compute(clean).loc[before_cut]
        perturbed = REGISTRY.get(name).compute(dirty).loc[before_cut]

        pd.testing.assert_frame_equal(
            original,
            perturbed,
            check_exact=False,
            obj=(
                f"factor {name!r} changed at dates on or before {cut:%Y-%m-%d} when only later "
                f"data was altered, so it reaches into the future"
            ),
        )


def test_the_lookahead_probe_would_catch_a_leak():
    """Guard the guard. A deliberately leaky factor must fail the sweep above,
    or the sweep proves nothing."""
    clean = panel()
    cut = pd.Timestamp("2023-06-30")

    def leaky(inputs: FactorInputs) -> pd.DataFrame:
        # A centred window reads forward as well as back.
        smoothed = inputs.close_adj.rolling(63, center=True, min_periods=1).mean()
        return as_of_sample(smoothed, inputs.dates)

    corrupted = clean.close_adj.copy()
    corrupted.loc[corrupted.index > cut] *= 50
    dirty = FactorInputs(
        dates=clean.dates,
        close_adj=corrupted,
        close=corrupted,
        volume=clean.volume,
        dollar_volume=clean.dollar_volume,
        market_cap=clean.market_cap,
        fundamentals=clean.fundamentals,
    )

    before = clean.dates[clean.dates <= cut]
    with pytest.raises(AssertionError):
        pd.testing.assert_frame_equal(leaky(clean).loc[before], leaky(dirty).loc[before])


# ─── Registry mechanics ───────────────────────────────────────────────────────


def test_registry_is_populated():
    assert len(REGISTRY.names()) >= 14
    categories = REGISTRY.by_category()
    assert {"momentum", "value", "quality", "risk"} <= set(categories)


def test_every_factor_declares_what_it_means():
    """A factor whose meaning has to be reverse-engineered from code is one
    nobody will question later."""
    for name in REGISTRY.names():
        assert REGISTRY.get(name).description.strip(), f"{name} has no description"


def test_duplicate_registration_is_rejected():
    registry = Registry()
    registry.add(REGISTRY.get("mom_12_1"))
    with pytest.raises(FactorError, match="already registered"):
        registry.add(REGISTRY.get("mom_12_1"))


def test_unknown_factor_is_reported_clearly():
    with pytest.raises(FactorError, match="unknown factor"):
        REGISTRY.get("no_such_factor")


def test_every_factor_returns_the_expected_shape():
    inputs = panel()
    for name in REGISTRY.names():
        result = REGISTRY.get(name).compute(inputs)
        assert list(result.index) == list(inputs.dates), f"{name} returned the wrong dates"
        assert list(result.columns) == list(inputs.close_adj.columns), f"{name} wrong columns"


def test_every_factor_produces_some_values():
    """A factor that is entirely missing is dead weight that still costs a
    column in every fold."""
    inputs = panel()
    for name in REGISTRY.names():
        result = REGISTRY.get(name).compute(inputs)
        assert result.notna().to_numpy().any(), f"{name} produced nothing at all"


def test_panel_stacks_factors_into_the_model_frame():
    frame = REGISTRY.panel(panel())
    assert frame.index.names == ["date", "ticker"]
    assert set(frame.columns) == set(REGISTRY.names())


# ─── Individual factors, hand-checkable ───────────────────────────────────────


def test_momentum_skips_the_most_recent_month():
    """A name flat for a year, then doubling in the final month, must show no
    twelve-month momentum. If it does, the skip is not working and the factor
    is contaminated with short-horizon reversal."""
    sessions = pd.bdate_range("2022-01-03", periods=300)
    price = pd.Series(100.0, index=sessions)
    price.iloc[-15:] = 200.0
    close = pd.DataFrame({"A": price})

    inputs = FactorInputs(
        dates=pd.DatetimeIndex([sessions[-1]]),
        close_adj=close,
        close=close,
        volume=pd.DataFrame({"A": pd.Series(1e6, index=sessions)}),
        dollar_volume=pd.DataFrame({"A": pd.Series(1e8, index=sessions)}),
        market_cap=pd.DataFrame({"A": pd.Series(1e9, index=sessions)}),
        fundamentals=pd.DataFrame(),
    )

    momentum = REGISTRY.get("mom_12_1").compute(inputs).iloc[0, 0]
    reversal = REGISTRY.get("reversal_1m").compute(inputs).iloc[0, 0]

    assert momentum == pytest.approx(0.0, abs=1e-9)
    assert reversal == pytest.approx(1.0, abs=0.01)


def test_value_factors_use_the_point_in_time_panel():
    """Fundamental factors must read the resolved panel, never reach for a
    fiscal period. With no panel supplied they produce nothing rather than
    finding figures elsewhere."""
    inputs = panel()
    empty = FactorInputs(
        dates=inputs.dates,
        close_adj=inputs.close_adj,
        close=inputs.close,
        volume=inputs.volume,
        dollar_volume=inputs.dollar_volume,
        market_cap=inputs.market_cap,
        fundamentals=pd.DataFrame(),
    )
    for name in REGISTRY.by_category()["value"]:
        assert not REGISTRY.get(name).compute(empty).notna().to_numpy().any()


def test_earnings_yield_is_income_over_market_value():
    inputs = panel()
    result = REGISTRY.get("earnings_yield").compute(inputs)

    date, ticker = inputs.dates[10], "T05"
    income = inputs.fundamentals.loc[(date, ticker), "net_income"]
    cap = as_of_sample(inputs.market_cap, inputs.dates).loc[date, ticker]

    assert result.loc[date, ticker] == pytest.approx(income / cap)


def test_free_cash_flow_subtracts_capital_expenditure():
    """Capex is filed negative, so it is added. Getting the sign wrong makes
    heavy investors look like the strongest cash generators."""
    inputs = panel()
    result = REGISTRY.get("fcf_yield").compute(inputs)
    date, ticker = inputs.dates[10], "T05"

    row = inputs.fundamentals.loc[(date, ticker)]
    cap = as_of_sample(inputs.market_cap, inputs.dates).loc[date, ticker]
    expected = (row["operating_cash_flow"] + row["capex"]) / cap

    assert result.loc[date, ticker] == pytest.approx(expected)
    assert expected < row["operating_cash_flow"] / cap, "capex did not reduce the yield"


def test_no_factor_is_sign_corrected():
    """Momentum must rise with return, and leverage with debt. The old project
    negated factors by hand using full-sample information -- a lookahead, and
    one that did nothing to the tree model it fed."""
    sessions = pd.bdate_range("2022-01-03", periods=300)
    rising = pd.Series(np.linspace(100, 200, len(sessions)), index=sessions)
    falling = pd.Series(np.linspace(200, 100, len(sessions)), index=sessions)
    close = pd.DataFrame({"UP": rising, "DOWN": falling})

    inputs = FactorInputs(
        dates=pd.DatetimeIndex([sessions[-1]]),
        close_adj=close,
        close=close,
        volume=pd.DataFrame(1e6, index=sessions, columns=["UP", "DOWN"]),
        dollar_volume=pd.DataFrame(1e8, index=sessions, columns=["UP", "DOWN"]),
        market_cap=pd.DataFrame(1e9, index=sessions, columns=["UP", "DOWN"]),
        fundamentals=pd.DataFrame(),
    )
    momentum = REGISTRY.get("mom_12_1").compute(inputs).iloc[0]
    assert momentum["UP"] > momentum["DOWN"]


# ─── Helpers ──────────────────────────────────────────────────────────────────


def test_as_of_sample_takes_the_last_prior_observation():
    """A rebalance date falling on a weekend must resolve to the previous
    session, not to nothing and not to the next one."""
    sessions = pd.to_datetime(["2024-01-31", "2024-02-01", "2024-02-29"])
    daily = pd.DataFrame({"A": [1.0, 2.0, 3.0]}, index=sessions)

    sampled = as_of_sample(daily, pd.DatetimeIndex([pd.Timestamp("2024-02-03")]))
    assert sampled.iloc[0, 0] == pytest.approx(2.0)


def test_as_of_sample_never_reaches_forward():
    sessions = pd.to_datetime(["2024-02-01", "2024-03-01"])
    daily = pd.DataFrame({"A": [1.0, 99.0]}, index=sessions)

    sampled = as_of_sample(daily, pd.DatetimeIndex([pd.Timestamp("2024-02-15")]))
    assert sampled.iloc[0, 0] == pytest.approx(1.0)


def test_a_weekend_rebalance_resolves_to_the_previous_session():
    """The case the registry-wide probe cannot see. A month end landing on a
    Sunday must take Friday's close, not Monday's -- and Monday has not
    happened yet when the decision is made."""
    sessions = pd.bdate_range("2023-04-24", "2023-05-05")
    values = pd.Series(range(len(sessions)), index=sessions, dtype=float)
    daily = pd.DataFrame({"A": values})

    month_end = pd.Timestamp("2023-04-30")
    assert month_end.dayofweek == 6, "fixture assumes this month end is a Sunday"

    sampled = as_of_sample(daily, pd.DatetimeIndex([month_end]))
    friday = pd.Timestamp("2023-04-28")
    assert sampled.iloc[0, 0] == pytest.approx(values.loc[friday])


def test_safe_divide_treats_a_non_positive_denominator_as_undefined():
    """A ratio against zero or negative book value is undefined, not enormous.
    Letting an infinity through would dominate every cross-sectional statistic
    computed afterwards."""
    numerator = pd.DataFrame({"A": [1.0], "B": [1.0], "C": [1.0]})
    denominator = pd.DataFrame({"A": [2.0], "B": [0.0], "C": [-5.0]})

    result = safe_divide(numerator, denominator)
    assert result["A"].iloc[0] == pytest.approx(0.5)
    assert pd.isna(result["B"].iloc[0])
    assert pd.isna(result["C"].iloc[0])


# ─── Pipeline ─────────────────────────────────────────────────────────────────


def test_zscore_standardises_within_each_date():
    frame = pd.DataFrame(
        np.arange(40, dtype=float).reshape(2, 20),
        index=pd.to_datetime(["2024-01-31", "2024-02-29"]),
    )
    result = pipeline.zscore(frame)

    assert result.mean(axis=1).abs().max() < 1e-9
    assert result.std(axis=1).sub(1.0).abs().max() < 1e-9


def test_zscore_blanks_a_cross_section_too_small_to_standardise():
    """With a handful of names the mean and spread are mostly noise, and the
    resulting scores would look like real signal downstream."""
    frame = pd.DataFrame([[1.0, 2.0, 3.0]], index=pd.to_datetime(["2024-01-31"]))
    assert pipeline.zscore(frame, min_names=10).isna().all(axis=1).iloc[0]


def test_zscore_handles_a_constant_cross_section():
    """No dispersion to standardise by. Dividing would produce infinities."""
    frame = pd.DataFrame([[5.0] * 20], index=pd.to_datetime(["2024-01-31"]))
    assert not np.isinf(pipeline.zscore(frame).to_numpy(dtype=float)).any()


def test_winsorise_pulls_in_the_tails():
    row = [*range(19), 10_000]
    frame = pd.DataFrame([row], index=pd.to_datetime(["2024-01-31"]), dtype=float)

    clipped = pipeline.winsorise(frame, 0.05, 0.95)
    assert clipped.to_numpy().max() < 10_000


def test_winsorise_before_zscore_stops_one_outlier_dominating():
    """The reason quantiles beat sigma clipping: an outlier inflates the very
    standard deviation used to decide it is an outlier."""
    row = [*range(19), 10_000]
    frame = pd.DataFrame([row], index=pd.to_datetime(["2024-01-31"]), dtype=float)

    raw = pipeline.zscore(frame).abs().to_numpy().max()
    prepared = pipeline.prepare(frame).abs().to_numpy().max()
    assert prepared < raw


def test_missing_values_stay_missing():
    """Filling a gap with the cross-sectional mean asserts a company was
    exactly average on a measure it never reported."""
    frame = pd.DataFrame([[1.0, np.nan] + [3.0] * 18], index=pd.to_datetime(["2024-01-31"]))
    assert pd.isna(pipeline.prepare(frame).iloc[0, 1])


def test_neutralise_removes_the_group_mean():
    """Book-to-price without this largely ranks banks above software companies
    every month, which is a sector view dressed as a value signal."""
    frame = pd.DataFrame(
        [[10.0, 12.0, 1.0, 3.0]],
        index=pd.to_datetime(["2024-01-31"]),
        columns=["A", "B", "C", "D"],
    )
    groups = pd.Series({"A": "Fin", "B": "Fin", "C": "Tech", "D": "Tech"})

    result = pipeline.neutralise(frame, groups)
    assert result.loc["2024-01-31", "A"] == pytest.approx(-1.0)
    assert result.loc["2024-01-31", "C"] == pytest.approx(-1.0)


def test_neutralise_leaves_ungrouped_names_alone():
    frame = pd.DataFrame([[10.0, 12.0]], index=pd.to_datetime(["2024-01-31"]), columns=["A", "B"])
    groups = pd.Series({"A": None, "B": None})
    pd.testing.assert_frame_equal(pipeline.neutralise(frame, groups), frame)


def test_information_ratio_keeps_its_sign():
    """The old project ranked factors on absolute information ratio, which
    treats a reliably wrong factor as equal to a reliably right one -- then
    relied on a full-sample sign flip to repair it."""
    negative = pd.Series([-0.05, -0.06, -0.04, -0.05])
    assert pipeline.information_ratio(negative) < 0


def test_information_coefficient_measures_rank_agreement():
    dates = pd.to_datetime(["2024-01-31"])
    values = pd.DataFrame([[1.0, 2.0, 3.0, 4.0]], index=dates)
    aligned = pd.DataFrame([[1.0, 2.0, 3.0, 4.0]], index=dates)
    opposed = pd.DataFrame([[4.0, 3.0, 2.0, 1.0]], index=dates)

    assert pipeline.information_coefficient(values, aligned, min_names=3).iloc[0] == pytest.approx(
        1.0
    )
    assert pipeline.information_coefficient(values, opposed, min_names=3).iloc[0] == pytest.approx(
        -1.0
    )


def test_prepare_panel_produces_the_model_frame():
    factors = REGISTRY.compute_all(panel(), ["mom_12_1", "earnings_yield"])
    frame = pipeline.prepare_panel(factors)

    assert frame.index.names == ["date", "ticker"]
    assert set(frame.columns) == {"mom_12_1", "earnings_yield"}
