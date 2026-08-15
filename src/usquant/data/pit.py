"""Point-in-time access to fundamentals.

A quarterly report carries two dates. `reportperiod` is the fiscal period end,
say 31 March. `datekey` is the SEC filing date, typically mid-May. Only the
second is when the numbers became knowable.

Joining fundamentals on `reportperiod` hands the model roughly six weeks of
information it could not have had, in a way that inflates backtests and
disappears entirely in live trading. The previous Taiwan project made exactly
this mistake.

Two rules, both enforced here:

1. Filter to `dimension == 'ARQ'` -- as reported, never retroactively restated.
   The MRQ dimensions carry later corrections and are contaminated with
   hindsight.
2. Filter to `datekey <= as_of`, then take the most recent surviving row per
   ticker.
"""

from __future__ import annotations

import pandas as pd

# As-reported quarterly. The other dimensions (MRQ, MRY, MRT) incorporate
# restatements and must not be used to build historical features.
AS_REPORTED_QUARTERLY = "ARQ"


class PointInTimeError(ValueError):
    """Raised when a point-in-time query is asked for something unsafe."""


def as_of(
    fundamentals: pd.DataFrame,
    as_of_date: pd.Timestamp | str,
    *,
    dimension: str = AS_REPORTED_QUARTERLY,
    tickers: list[str] | None = None,
) -> pd.DataFrame:
    """Return the latest fundamentals knowable on `as_of_date`, one row per ticker.

    Args:
        fundamentals: A SHARADAR/SF1 frame.
        as_of_date: The decision date. Rows filed after this are excluded.
        dimension: Reporting basis. Defaults to ARQ and rejects restated
            dimensions outright rather than trusting the caller.
        tickers: Optional restriction.

    Returns:
        One row per ticker, indexed by ticker, carrying the most recently filed
        report available on `as_of_date`. Tickers with nothing filed yet are
        absent rather than present with nulls -- an absent fundamental and a
        null fundamental mean different things downstream.
    """
    if dimension.startswith("MR"):
        raise PointInTimeError(
            f"dimension {dimension!r} is a most-recent-restated basis and carries figures that "
            f"were not knowable at the time. Use {AS_REPORTED_QUARTERLY!r} for anything "
            f"historical."
        )

    stamp = pd.Timestamp(as_of_date)

    frame = fundamentals
    if frame.empty:
        return frame.set_index("ticker") if "ticker" in frame.columns else frame

    frame = frame.loc[frame["dimension"] == dimension]
    if tickers is not None:
        frame = frame.loc[frame["ticker"].isin(tickers)]

    # The rule. Everything else in this module is bookkeeping around it.
    frame = frame.loc[frame["datekey"] <= stamp]

    if frame.empty:
        return frame.set_index("ticker")

    # Most recent filing per ticker. Ties on datekey break by reportperiod, so
    # a same-day filing of two quarters yields the later period.
    frame = frame.sort_values(["ticker", "datekey", "reportperiod"])
    return frame.drop_duplicates(subset=["ticker"], keep="last").set_index("ticker")


def as_of_many(
    fundamentals: pd.DataFrame,
    dates: list[pd.Timestamp] | pd.DatetimeIndex,
    *,
    dimension: str = AS_REPORTED_QUARTERLY,
    tickers: list[str] | None = None,
) -> pd.DataFrame:
    """Stack `as_of` across several decision dates.

    Returns a frame indexed by (as_of_date, ticker). Built by looping rather
    than by a merge_asof so the single-date rule above stays the only place the
    filter is expressed -- one implementation, one thing to get right.
    """
    frames = []
    for date in dates:
        snapshot = as_of(fundamentals, date, dimension=dimension, tickers=tickers)
        if snapshot.empty:
            continue
        snapshot = snapshot.copy()
        snapshot["as_of_date"] = pd.Timestamp(date)
        frames.append(snapshot.reset_index())

    if not frames:
        return pd.DataFrame(columns=["as_of_date", "ticker", *fundamentals.columns]).set_index(
            ["as_of_date", "ticker"]
        )

    out = pd.concat(frames, ignore_index=True)
    return out.set_index(["as_of_date", "ticker"]).sort_index()


def reporting_lag_days(fundamentals: pd.DataFrame) -> pd.Series:
    """Days between period end and filing, per row.

    A diagnostic. Values near zero across a real dataset mean `datekey` is not
    what this module assumes it is, and every point-in-time guarantee here is
    void. Worth asserting on once real data lands.
    """
    return (fundamentals["datekey"] - fundamentals["reportperiod"]).dt.days
