"""End to end: stored data in, backtest out.

The wiring that makes the separately tested pieces one system. Nothing here
invents behaviour -- the universe rules, the factors, the splits, the weights
and the costs all live in their own modules and are used as they are. What this
adds is the order they run in, and the insistence that every result arrives
with the caveats attached.

Two things are computed here rather than read, because free data does not
supply them:

- **Market capitalisation** is price times share count, and the share count
  comes from the latest filing knowable on each date. Using the most recent
  filing for all history would be a lookahead of exactly the kind the rest of
  the project exists to prevent, and it would silently classify a company by
  the size it eventually reached.
- **Sector** is derived from the SIC code on the filing, collapsed to the
  standard divisions. Coarse, but it is what the regulator publishes and it is
  available for every filer including ones that later disappeared.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from usquant.backtest import engine, metrics
from usquant.config import Config
from usquant.data import coverage as coverage_mod
from usquant.data import pit, schema, universe
from usquant.data.store import Store
from usquant.features import library  # noqa: F401
from usquant.features import pipeline as feature_pipeline
from usquant.features.registry import REGISTRY, FactorInputs
from usquant.labels import build as build_labels
from usquant.model import splits, train
from usquant.research import attribution

# SIC divisions. Coarse by design: a finer split leaves groups too small for a
# cross-sectional median to mean anything.
SIC_DIVISIONS = [
    (100, 999, "Agriculture"),
    (1000, 1499, "Mining"),
    (1500, 1799, "Construction"),
    (2000, 3999, "Manufacturing"),
    (4000, 4999, "Transport & Utilities"),
    (5000, 5199, "Wholesale"),
    (5200, 5999, "Retail"),
    (6000, 6799, "Finance"),
    (7000, 8999, "Services"),
    (9100, 9999, "Public Administration"),
]


def sic_to_sector(code) -> str:
    try:
        value = int(str(code).strip()[:4])
    except (TypeError, ValueError):
        return ""
    for low, high, name in SIC_DIVISIONS:
        if low <= value <= high:
            return name
    return ""


@dataclass
class Panels:
    """Every wide frame the rest of the run needs, aligned on one calendar.

    Fundamentals appear twice, and the distinction is load-bearing rather than
    an optimisation. `fundamentals` is resolved to tickers, because a factor
    can only be computed for a name there are prices for. `all_fundamentals`
    is not, because measuring what is *missing* must not start from a frame
    that has already dropped the missing. Feeding the resolved frame to
    `data.coverage` scopes the denominator to survivors and reports coverage
    near a hundred per cent no matter how much history is absent -- the same
    circularity recorded in RESEARCH_LOG section 1, arrived at from a
    different direction.
    """

    dates: pd.DatetimeIndex
    close: pd.DataFrame
    close_adj: pd.DataFrame
    volume: pd.DataFrame
    dollar_volume: pd.DataFrame
    market_cap: pd.DataFrame
    listings: pd.DataFrame
    fundamentals: pd.DataFrame
    insider: pd.DataFrame
    sectors: pd.Series
    # Fundamentals before ticker resolution drops anything. Required rather
    # than defaulted: a caller who forgets it would get an empty frame, and an
    # empty frame silently disables the size floor in `data.coverage` instead
    # of failing.
    all_fundamentals: pd.DataFrame


def load(store: Store, start: str, end: str, frequency: str = "ME") -> Panels:
    prices = store.read(schema.PRICES)
    listings = store.read(schema.LISTINGS)
    fundamentals = store.read(schema.FUNDAMENTALS)
    # Optional: the factor library handles an empty frame, so a store without
    # insider data runs the other seventeen factors rather than failing.
    insider = store.read(schema.INSIDER) if store.exists(schema.INSIDER) else pd.DataFrame()

    if prices.empty:
        raise RuntimeError("no prices in the store; run the price load first")

    prices = prices.loc[(prices["date"] >= start) & (prices["date"] <= end)]

    def wide(column: str) -> pd.DataFrame:
        return prices.pivot_table(index="date", columns="ticker", values=column).sort_index()

    close, close_adj = wide("close"), wide("close_adj")
    volume = wide("volume")
    dates = pd.date_range(start, end, freq=frequency)

    # Fundamentals are keyed by CIK; everything else by ticker. Resolving the
    # ticker drops every company the SEC's current mapping cannot resolve --
    # which is, almost exactly, the set of companies that delisted. That is
    # correct for the factor pipeline, which can only compute factors for names
    # it has prices for, and catastrophic for anything measuring what is
    # missing. The unresolved frame is kept for the latter.
    all_fundamentals = fundamentals
    ticker_of = listings.set_index("cik")["ticker"]
    fundamentals = fundamentals.assign(ticker=fundamentals["cik"].map(ticker_of))
    fundamentals = fundamentals.loc[fundamentals["ticker"].astype(str).str.len() > 0]

    sectors = pd.Series(
        {row.ticker: sic_to_sector(row.industry) for row in listings.itertuples()}
    ).reindex(close.columns)

    return Panels(
        dates=dates,
        close=close,
        close_adj=close_adj,
        volume=volume,
        dollar_volume=close * volume,
        market_cap=_market_cap(close, fundamentals, dates),
        listings=listings,
        fundamentals=fundamentals,
        insider=_insider_in_window(insider, start, end),
        sectors=sectors,
        all_fundamentals=all_fundamentals,
    )


def _insider_in_window(insider: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Insider filings inside the study window.

    Trimmed on `filed`, never on `trans_date`: the filing date is when the
    trade became public and is the only date a trailing window may be built on.
    """
    if insider.empty:
        return insider
    return insider.loc[(insider["filed"] >= start) & (insider["filed"] <= end)]


def _market_cap(
    close: pd.DataFrame, fundamentals: pd.DataFrame, dates: pd.DatetimeIndex
) -> pd.DataFrame:
    """Price times the share count that was public on each date.

    The share count is resolved through the point-in-time join, so a company is
    never sized using a filing that had not been submitted yet.
    """
    snapshots = pit.as_of_many(fundamentals, dates)
    if snapshots.empty:
        return pd.DataFrame(index=close.index, columns=close.columns, dtype=float)

    shares = snapshots["shares_diluted"].unstack(level=-1).reindex(columns=close.columns)
    # Carry each date's known share count forward across the daily calendar.
    daily = shares.reindex(close.index.union(shares.index)).ffill().reindex(close.index)
    return close * daily


def investable(panels: Panels, config: Config) -> dict[pd.Timestamp, pd.Index]:
    """Point-in-time universe per rebalance date."""
    price_rows = panels.close.stack(future_stack=True).rename("close").reset_index()
    price_rows.columns = ["date", "ticker", "close"]
    price_rows["volume"] = panels.volume.stack(future_stack=True).to_numpy()
    price_rows["close_adj"] = panels.close_adj.stack(future_stack=True).to_numpy()

    cap_rows = panels.market_cap.stack(future_stack=True).rename("market_cap").reset_index()
    cap_rows.columns = ["date", "ticker", "market_cap"]

    return {
        date: universe.investable_on(
            date,
            listings=panels.listings,
            prices=price_rows,
            market_cap=cap_rows,
            config=config.universe,
        )
        for date in panels.dates
    }


def universe_mask(panels: Panels, members: dict) -> pd.DataFrame:
    """True where a name was investable on a rebalance date."""
    mask = pd.DataFrame(False, index=panels.dates, columns=panels.close.columns)
    for date, names in members.items():
        if len(names):
            mask.loc[date, mask.columns.intersection(names)] = True
    return mask


def label_prices(panels: Panels, members: dict) -> pd.DataFrame:
    """Adjusted closes restricted to the investable universe, for labelling.

    Labels are excess returns against a cross-sectional baseline, so the set of
    names the baseline is computed over is part of the label's definition. Take
    the sector median over every name the price mirror carries and it is a
    different number from the median over the names the strategy could have
    bought -- which makes the label a different label, and any factor measured
    against it not comparable with anything else in this project.

    One function because a diagnostic that builds this differently from the
    pipeline will disagree with it and the disagreement will look like a
    finding. That happened: the first horizon sweep passed unmasked prices,
    and a factor that scores t = 0.5 through the pipeline scored 3.90 through
    the sweep -- clearing a pre-registered bar it had no business clearing.
    """
    mask = universe_mask(panels, members)
    return panels.close_adj.where(mask.reindex(panels.close_adj.index).ffill().fillna(False))


def features_and_labels(panels: Panels, config: Config, members: dict) -> tuple:
    """Standardised factor panel and forward excess returns, aligned."""
    inputs = FactorInputs(
        dates=panels.dates,
        close_adj=panels.close_adj,
        close=panels.close,
        volume=panels.volume,
        dollar_volume=panels.dollar_volume,
        market_cap=panels.market_cap,
        fundamentals=pit.as_of_many(panels.fundamentals, panels.dates),
        insider=panels.insider,
    )

    raw = REGISTRY.compute_all(inputs)
    # Mask each factor to the universe before standardising, so the
    # cross-sectional mean is taken over names we could actually have bought.
    mask = universe_mask(panels, members)
    masked = {name: frame.where(mask) for name, frame in raw.items()}
    X = feature_pipeline.prepare_panel(masked, groups=panels.sectors)

    y = build_labels(
        label_prices(panels, members),
        panels.dates,
        config.strategy.labels,
        sectors=panels.sectors,
    )
    return X.dropna(how="all"), y


def _traded_index(equity, results: dict):
    """Sessions from the first rebalance onward.

    The engine simulates the whole panel, so everything before the first fold's
    first rebalance is the book sitting in cash -- not a decision the strategy
    made, and not something it should be judged on. Reporting across it drags
    CAGR and volatility toward zero and shrinks the drawdown, by an amount that
    depends only on how much history the caller asked to load. A `--start` five
    years earlier would otherwise make the same strategy look calmer and worse
    at once.

    The benchmark uses this index too, so both sides are measured over the same
    window.
    """
    if equity is None or equity.empty:
        return None
    starts = [
        payload["weights"].index.min()
        for payload in results.values()
        if not payload["weights"].empty
    ]
    if not starts:
        return None
    return equity.index[equity.index >= min(starts)]


def coverage_for(panels: Panels, config: Config) -> pd.DataFrame:
    """The survivorship gap for this panel, per rebalance date.

    The only sanctioned way to measure coverage from a loaded panel, for the
    same reason `portfolio.construct` is the only way to turn signals into
    weights: there are two fundamentals frames on `Panels` and only one of them
    gives the right answer. Passing the ticker-resolved frame scopes the
    denominator to survivors and reports coverage near a hundred per cent --
    silently, and in the flattering direction. Building the call by hand at
    each site is how that happened.
    """
    price_rows = panels.close.stack(future_stack=True).rename("close").reset_index()
    price_rows.columns = ["date", "ticker", "close"]
    return coverage_mod.by_date(
        panels.dates,
        listings=panels.listings,
        prices=price_rows,
        config=config.universe,
        fundamentals=panels.all_fundamentals,
    )


def benchmark_curves(
    panels: Panels, config: Config, index: pd.Index, initial_capital: float
) -> dict[str, pd.Series]:
    """Buy and hold each configured benchmark over the backtest's own window.

    Drawn from the same price table, on the same dividend-adjusted column, as
    the strategy. That is the whole point of mirroring benchmarks alongside the
    universe rather than fetching them separately at report time: the previous
    project compared an unadjusted equity curve against an adjusted index, and
    a large part of its apparent underperformance was that mismatch rather than
    anything the strategy did.

    A benchmark the price mirror does not carry is omitted rather than
    substituted. A comparison silently drawn against a different index is worse
    than no comparison.
    """
    curves: dict[str, pd.Series] = {}
    for ticker in config.strategy.reporting.benchmarks:
        if ticker not in panels.close_adj.columns:
            continue
        series = panels.close_adj[ticker].reindex(index).ffill().dropna()
        if series.empty or series.iloc[0] <= 0:
            continue
        curves[ticker] = series / series.iloc[0] * initial_capital
    return curves


def run(
    store: Store,
    config: Config,
    *,
    start: str,
    end: str,
    initial_capital: float = 100_000.0,
) -> dict:
    """Load, model, allocate, backtest. Returns everything needed to report."""
    panels = load(store, start, end)
    members = investable(panels, config)
    X, y = features_and_labels(panels, config, members)

    folds = splits.from_config(panels.dates, config.strategy)
    results = {}
    for kind in ("ridge", "lightgbm"):
        outcome = train.walk_forward(X, y, folds, config.strategy, kind=kind)
        if outcome.predictions.empty:
            continue

        weight_frame = weights_from_scores(
            outcome.predictions.unstack(level=-1), members, config, panels.sectors
        )
        backtest = engine.run(
            weight_frame,
            panels.close_adj,
            config.strategy,
            initial_capital=initial_capital,
            dollar_volume=panels.dollar_volume,
            raw_prices=panels.close,
        )
        results[kind] = {"model": outcome, "weights": weight_frame, "backtest": backtest}

    cover = coverage_for(panels, config)

    # Benchmarks span whichever sessions the strategy actually traded, so the
    # comparison covers the same window rather than a more flattering one.
    any_equity = next((p["backtest"].equity for p in results.values()), None)
    traded = _traded_index(any_equity, results)
    benchmarks = (
        benchmark_curves(panels, config, traded, initial_capital) if traded is not None else {}
    )

    return {
        "panels": panels,
        "folds": folds,
        "coverage": cover,
        "results": results,
        "benchmarks": benchmarks,
        "traded": traded,
    }


def weights_from_scores(
    scores: pd.DataFrame,
    members: dict,
    config: Config,
    sectors: pd.Series,
) -> pd.DataFrame:
    """Scores to a weight frame, rebalance by rebalance.

    The only path from a per-date ranking to positions, whatever produced the
    ranking -- a fitted model, an equal-weight composite of factors, a noise
    replicate. Each of those is a different way of scoring names and none of
    them is allowed its own idea of what a portfolio is.

    This exists because comparing a model against a baseline is only
    meaningful if both are turned into positions the same way. The previous
    project's three implementations of "the strategy" differed in holdings
    count, fees and stop rules, so its comparisons measured the differences
    between the implementations rather than between the strategies.

    Carries `held` forward across dates so the turnover limit and the inertia
    rule see the book they actually inherited.
    """
    weights: dict = {}
    held = None
    for date in scores.index:
        row = scores.loc[date].dropna()
        allowed = row.index.intersection(members.get(date, pd.Index([])))
        built = _construct(row.loc[allowed], config, sectors, held)
        weights[date] = built
        held = built if len(built) else None

    if not weights:
        return pd.DataFrame()
    return pd.DataFrame(weights).T.fillna(0.0)


def _construct(scores: pd.Series, config: Config, sectors: pd.Series, held) -> pd.Series:
    from usquant.portfolio import construct

    if scores.empty:
        return pd.Series(dtype=float)
    return construct.build(scores, config.strategy, sectors=sectors, current_weights=held)


def report(outcome: dict, config: Config) -> str:
    """The write-up, with the caveats first because they qualify everything."""
    lines: list[str] = []

    # Coverage is summarised over the window the results actually cover. The
    # panel reaches back further -- five years of it exist only to train the
    # first fold -- and coverage decays going back, so summarising the panel
    # attaches a bleaker caveat than the traded period earned. The caveat has
    # to describe the thing it qualifies.
    cover = outcome["coverage"]
    traded = outcome.get("traded")
    if traded is not None and len(traded):
        window = cover.loc[cover["date"] >= traded[0]]
        if not window.empty:
            cover = window
    lines.append(coverage_mod.summarise(cover))
    lines.append("")

    folds = outcome["folds"]
    if folds:
        lines.append(
            f"Walk-forward: {len(folds)} folds, "
            f"{folds[0].test_start:%Y-%m} to {folds[-1].test_end:%Y-%m}"
        )
        lines.append("")

    if not outcome["results"]:
        lines.append("No model produced predictions.")
        return "\n".join(lines)

    traded = outcome.get("traded")
    if traded is not None and len(traded):
        lines.append(
            f"Out-of-sample performance, {traded[0]:%Y-%m} to {traded[-1]:%Y-%m} "
            f"(from the first rebalance; earlier sessions are cash, not a decision)"
        )
    else:
        lines.append("Out-of-sample performance")
    lines.append(f"  {'model':<10} {'CAGR':>8} {'vol':>8} {'Sharpe':>8} {'maxDD':>8} {'cost':>10}")
    for kind, payload in outcome["results"].items():
        bt = payload["backtest"]
        equity = bt.equity if traded is None else bt.equity.reindex(traded).dropna()
        stats = metrics.performance(equity, equity.iloc[0] if len(equity) else None)
        lines.append(
            f"  {kind:<10} {stats.cagr:>7.1%} {stats.volatility:>8.1%} "
            f"{stats.sharpe:>8.2f} {stats.max_drawdown:>8.1%} {bt.total_cost:>10,.0f}"
        )

    first = next(iter(outcome["results"].values()))["backtest"]

    benchmarks = outcome.get("benchmarks") or {}
    if benchmarks:
        lines.append("")
        lines.append("Benchmarks over the same window, buy and hold")
        for name, curve in benchmarks.items():
            stats = metrics.performance(curve, first.initial_capital)
            lines.append(
                f"  {name:<10} {stats.cagr:>7.1%} {stats.volatility:>8.1%} "
                f"{stats.sharpe:>8.2f} {stats.max_drawdown:>8.1%}"
            )
        missing = [b for b in config.strategy.reporting.benchmarks if b not in benchmarks]
        if missing:
            lines.append(
                f"  (no price history for {', '.join(missing)}; "
                f"run `usquant sync prices` to mirror them)"
            )
    else:
        lines.append("")
        lines.append(
            "No benchmark prices are mirrored, so this result is not compared to anything. "
            "Run `usquant sync prices`."
        )

    # Attribution goes below the side-by-side table because it qualifies it.
    # The table can only say which numbers are bigger; a book holding more
    # market than the index will out-return it in a rising market on that
    # alone, and this is the only line in the report that separates the two.
    if benchmarks:
        primary = config.strategy.reporting.benchmarks[0]
        market = benchmarks.get(primary)
        if market is not None and len(market) > 2:
            curves = {
                kind: (
                    payload["backtest"].equity
                    if traded is None
                    else payload["backtest"].equity.reindex(traded).dropna()
                )
                for kind, payload in outcome["results"].items()
            }
            try:
                results = attribution.attribute(curves, market, benchmark_name=primary)
            except attribution.ControlError as exc:
                lines.append("")
                lines.append(f"Market attribution failed its control: {exc}")
            else:
                lines.append("")
                lines.append(attribution.format_table(results))
                lines.extend(_levered_comparison(results, market, primary, first))

    lines.append("")
    lines.append("Caveats")
    lines.extend(f"  - {c}" for c in first.caveats)
    return "\n".join(lines)


def _levered_comparison(results, market, primary: str, first) -> list[str]:
    """The benchmark held at the strategy's own beta.

    A strategy running beta 1.2 should not be measured against beta 1.0. The
    honest question is whether it beat the same market exposure bought
    directly, which anyone can do and which costs one trade a year.
    """
    lines: list[str] = []
    betas = [r.beta for r in results if not pd.isna(r.beta)]
    if not betas:
        return lines
    lines.append("")
    lines.append(f"{primary} held at each model's own beta, for comparison")
    for r in results:
        if pd.isna(r.beta):
            continue
        curve = attribution.levered(market, r.beta)
        stats = metrics.performance(curve, float(curve.iloc[0]))
        lines.append(
            f"  {primary} x{r.beta:<5.2f} {stats.cagr:>7.1%} {stats.volatility:>8.1%} "
            f"{stats.sharpe:>8.2f} {stats.max_drawdown:>8.1%}   (matches {r.name})"
        )
    lines.append("  Borrowing costs are not charged here, which favours this comparison.")
    return lines
