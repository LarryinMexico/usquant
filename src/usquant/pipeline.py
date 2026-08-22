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
    """Every wide frame the rest of the run needs, aligned on one calendar."""

    dates: pd.DatetimeIndex
    close: pd.DataFrame
    close_adj: pd.DataFrame
    volume: pd.DataFrame
    dollar_volume: pd.DataFrame
    market_cap: pd.DataFrame
    listings: pd.DataFrame
    fundamentals: pd.DataFrame
    sectors: pd.Series


def load(store: Store, start: str, end: str, frequency: str = "ME") -> Panels:
    prices = store.read(schema.PRICES)
    listings = store.read(schema.LISTINGS)
    fundamentals = store.read(schema.FUNDAMENTALS)

    if prices.empty:
        raise RuntimeError("no prices in the store; run the price load first")

    prices = prices.loc[(prices["date"] >= start) & (prices["date"] <= end)]

    def wide(column: str) -> pd.DataFrame:
        return prices.pivot_table(index="date", columns="ticker", values=column).sort_index()

    close, close_adj = wide("close"), wide("close_adj")
    volume = wide("volume")
    dates = pd.date_range(start, end, freq=frequency)

    # Fundamentals are keyed by CIK; everything else by ticker.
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
        sectors=sectors,
    )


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
    )

    raw = REGISTRY.compute_all(inputs)
    # Mask each factor to the universe before standardising, so the
    # cross-sectional mean is taken over names we could actually have bought.
    mask = pd.DataFrame(False, index=panels.dates, columns=panels.close.columns)
    for date, names in members.items():
        if len(names):
            mask.loc[date, mask.columns.intersection(names)] = True

    masked = {name: frame.where(mask) for name, frame in raw.items()}
    X = feature_pipeline.prepare_panel(masked, groups=panels.sectors)

    y = build_labels(
        panels.close_adj.where(mask.reindex(panels.close_adj.index).ffill().fillna(False)),
        panels.dates,
        config.strategy.labels,
        sectors=panels.sectors,
    )
    return X.dropna(how="all"), y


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

        scores = outcome.predictions.unstack(level=-1)
        weights = {}
        held = None
        for date in scores.index:
            row = scores.loc[date].dropna()
            allowed = row.index.intersection(members.get(date, pd.Index([])))
            built = _construct(row.loc[allowed], config, panels.sectors, held)
            weights[date] = built
            held = built if len(built) else None

        weight_frame = pd.DataFrame(weights).T.fillna(0.0)
        backtest = engine.run(
            weight_frame,
            panels.close_adj,
            config.strategy,
            initial_capital=initial_capital,
            dollar_volume=panels.dollar_volume,
            raw_prices=panels.close,
        )
        results[kind] = {"model": outcome, "weights": weight_frame, "backtest": backtest}

    price_rows = panels.close.stack(future_stack=True).rename("close").reset_index()
    price_rows.columns = ["date", "ticker", "close"]
    cover = coverage_mod.by_date(
        panels.dates, listings=panels.listings, prices=price_rows, config=config.universe
    )

    return {"panels": panels, "folds": folds, "coverage": cover, "results": results}


def _construct(scores: pd.Series, config: Config, sectors: pd.Series, held) -> pd.Series:
    from usquant.portfolio import construct

    if scores.empty:
        return pd.Series(dtype=float)
    return construct.build(scores, config.strategy, sectors=sectors, current_weights=held)


def report(outcome: dict, config: Config) -> str:
    """The write-up, with the caveats first because they qualify everything."""
    lines: list[str] = []

    cover = outcome["coverage"]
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

    lines.append("Out-of-sample performance")
    lines.append(f"  {'model':<10} {'CAGR':>8} {'vol':>8} {'Sharpe':>8} {'maxDD':>8} {'cost':>10}")
    for kind, payload in outcome["results"].items():
        bt = payload["backtest"]
        stats = metrics.performance(bt.equity, bt.initial_capital)
        lines.append(
            f"  {kind:<10} {stats.cagr:>7.1%} {stats.volatility:>8.1%} "
            f"{stats.sharpe:>8.2f} {stats.max_drawdown:>8.1%} {bt.total_cost:>10,.0f}"
        )

    first = next(iter(outcome["results"].values()))["backtest"]
    lines.append("")
    lines.append("Caveats")
    lines.extend(f"  - {c}" for c in first.caveats)
    return "\n".join(lines)
