"""Point-in-time investable universe.

The universe on a date is what was listed and tradable on that date, judged
only on information available then. Delisted companies belong in history on
every date they genuinely traded; excluding them because they no longer exist
is survivorship bias, and it is large. One published comparison of the same
strategy measured 11.7% CAGR against 6.1% once delistings were included.

The second rule of this module concerns which price column screens on.
`closeadj` is adjusted for splits and dividends and rebased to the present, so
a name that has since split 10:1 shows a historical `closeadj` ten times lower
than it ever traded at. Screening "price above $5" on `closeadj` therefore
applies a future adjustment factor to the past, dropping names that were
comfortably above the threshold at the time. Price-level screens use the raw
`close`; returns use `closeadj`.
"""

from __future__ import annotations

import pandas as pd

from usquant.config import UniverseConfig


class UniverseError(ValueError):
    """Raised when universe inputs are malformed."""


def returns(sep: pd.DataFrame) -> pd.DataFrame:
    """Daily total returns, wide (date x ticker).

    Uses `closeadj`, which carries splits and dividends. Using `close` here
    would book every ex-dividend gap as a loss -- the defect that dominated the
    previous project's reported underperformance.
    """
    _require_columns(sep, {"ticker", "date", "closeadj"}, "sep")
    wide = sep.pivot_table(index="date", columns="ticker", values="closeadj")
    return wide.sort_index().pct_change()


def price_levels(sep: pd.DataFrame) -> pd.DataFrame:
    """Raw traded prices, wide (date x ticker), for level screens only."""
    _require_columns(sep, {"ticker", "date", "close"}, "sep")
    return sep.pivot_table(index="date", columns="ticker", values="close").sort_index()


def dollar_volume(sep: pd.DataFrame) -> pd.DataFrame:
    """Daily traded value, wide (date x ticker).

    Raw close times volume: this is the actual cash that changed hands, so the
    unadjusted price is the correct one regardless of later corporate actions.
    """
    _require_columns(sep, {"ticker", "date", "close", "volume"}, "sep")
    frame = sep.assign(dv=sep["close"] * sep["volume"])
    return frame.pivot_table(index="date", columns="ticker", values="dv").sort_index()


def listed_on(
    tickers: pd.DataFrame,
    as_of_date: pd.Timestamp | str,
    config: UniverseConfig,
) -> pd.Index:
    """Tickers listed and of an eligible type on `as_of_date`.

    Eligibility is judged from the listing window, not from whether the name
    still exists today. `isdelisted` is deliberately not consulted: a company
    delisted in 2023 was perfectly tradable in 2019 and must appear in the 2019
    universe.
    """
    _require_columns(
        tickers,
        {"ticker", "category", "exchange", "firstpricedate", "lastpricedate"},
        "tickers",
    )
    stamp = pd.Timestamp(as_of_date)

    eligible = tickers.loc[
        tickers["category"].isin(config.categories)
        & tickers["exchange"].isin(config.exchanges)
        & (tickers["firstpricedate"] <= stamp)
        & (tickers["lastpricedate"] >= stamp)
    ]

    # Do not open a position days before a known delisting. This uses only the
    # delisting date relative to today, and applies solely to names whose
    # listing is actually ending -- it is not a survivorship filter.
    if config.exclude_if_delisting_within_days > 0:
        cutoff = stamp + pd.Timedelta(days=config.exclude_if_delisting_within_days)
        eligible = eligible.loc[eligible["lastpricedate"] > cutoff]

    return pd.Index(eligible["ticker"].unique(), name="ticker")


def investable_on(
    as_of_date: pd.Timestamp | str,
    *,
    tickers: pd.DataFrame,
    sep: pd.DataFrame,
    daily: pd.DataFrame | None,
    config: UniverseConfig,
) -> pd.Index:
    """The investable universe on `as_of_date`.

    Every screen reads only data dated on or before `as_of_date`.

    Args:
        as_of_date: Decision date.
        tickers: SHARADAR/TICKERS.
        sep: SHARADAR/SEP, at least covering the trailing window.
        daily: SHARADAR/DAILY for market cap. If None, the market cap screen is
            skipped -- callers doing that must know they are relaxing a filter.
        config: Thresholds.

    Returns:
        Tickers passing every screen, sorted.
    """
    stamp = pd.Timestamp(as_of_date)
    candidates = listed_on(tickers, stamp, config)
    if candidates.empty:
        return candidates

    history = sep.loc[sep["date"] <= stamp]
    if history.empty:
        return pd.Index([], name="ticker")

    candidates = candidates.intersection(pd.Index(history["ticker"].unique()))

    # Sufficient history for trailing factors to be defined.
    if config.min_history_days > 0:
        counts = history.groupby("ticker")["date"].count()
        candidates = candidates.intersection(
            counts.loc[counts >= config.min_history_days].index
        )

    # Price level, on the RAW close. See the module docstring.
    if config.min_price > 0:
        levels = price_levels(history)
        if not levels.empty:
            latest = levels.ffill().iloc[-1]
            candidates = candidates.intersection(
                latest.loc[latest >= config.min_price].index
            )

    # Liquidity: median traded value over the trailing window. Median rather
    # than mean so a single news-driven volume spike does not qualify a name
    # that is otherwise untradable.
    if config.min_dollar_volume > 0:
        dv = dollar_volume(history).tail(config.dollar_volume_window_days)
        if not dv.empty:
            median_dv = dv.median()
            candidates = candidates.intersection(
                median_dv.loc[median_dv >= config.min_dollar_volume].index
            )

    # Size.
    if config.min_market_cap > 0 and daily is not None and not daily.empty:
        _require_columns(daily, {"ticker", "date", "marketcap"}, "daily")
        recent = daily.loc[daily["date"] <= stamp]
        if not recent.empty:
            latest_cap = (
                recent.sort_values("date")
                .drop_duplicates(subset=["ticker"], keep="last")
                .set_index("ticker")["marketcap"]
            )
            candidates = candidates.intersection(
                latest_cap.loc[latest_cap >= config.min_market_cap].index
            )

    return pd.Index(sorted(candidates), name="ticker")


def build_history(
    dates: list[pd.Timestamp] | pd.DatetimeIndex,
    *,
    tickers: pd.DataFrame,
    sep: pd.DataFrame,
    daily: pd.DataFrame | None,
    config: UniverseConfig,
) -> pd.DataFrame:
    """Universe membership across dates, long format (date, ticker)."""
    rows = []
    for date in dates:
        stamp = pd.Timestamp(date)
        for ticker in investable_on(
            stamp, tickers=tickers, sep=sep, daily=daily, config=config
        ):
            rows.append({"date": stamp, "ticker": ticker})
    if not rows:
        return pd.DataFrame(columns=["date", "ticker"])
    return pd.DataFrame(rows)


def _require_columns(frame: pd.DataFrame, needed: set[str], name: str) -> None:
    missing = needed - set(frame.columns)
    if missing:
        raise UniverseError(f"{name} is missing columns {sorted(missing)}")
