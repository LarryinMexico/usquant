"""Point-in-time access to fundamentals.

A quarterly report carries two dates. `period_end` is the fiscal period end,
say 31 March. `filed` is when it reached the regulator, typically mid-May.
Only the second is when the numbers became knowable.

Joining fundamentals on `period_end` hands the model roughly six weeks of
information it could not have had, in a way that inflates backtests and
disappears entirely in live trading. The previous Taiwan project made exactly
this mistake.

The rule is one line: keep rows with `filed <= as_of`, then take the most
recently filed row per company. Restatements need no special handling, because
a restatement is simply a later filing covering the same period -- a separate
row with its own filing date. A query as of a date before the restatement
returns the original figures, which is what a decision made then would have
used.

Identity is by CIK where available, not ticker. Tickers get reused and
reassigned; a CIK is permanent, so a company that changed symbol remains one
entity across its history.
"""

from __future__ import annotations

import pandas as pd


class PointInTimeError(ValueError):
    """Raised when a point-in-time query is asked for something unsafe."""


def as_of(
    fundamentals: pd.DataFrame,
    as_of_date: pd.Timestamp | str,
    *,
    tickers: list[str] | None = None,
    forms: tuple[str, ...] = ("10-K", "10-Q"),
) -> pd.DataFrame:
    """Return the latest fundamentals knowable on `as_of_date`, one row per ticker.

    Args:
        fundamentals: A canonical FUNDAMENTALS frame.
        as_of_date: The decision date. Rows filed after this are excluded.
        tickers: Optional restriction.
        forms: Filing types to consider. Periodic reports by default.
            Amendments (10-K/A, 10-Q/A) are matched automatically, since they
            are later filings covering the same period.

    Returns:
        One row per ticker, indexed by ticker, carrying the most recently filed
        report available on `as_of_date`. Companies with nothing filed yet are
        absent rather than present with nulls -- absent and null mean different
        things to a factor pipeline.
    """
    stamp = pd.Timestamp(as_of_date)

    if fundamentals.empty:
        return (
            fundamentals.set_index("ticker") if "ticker" in fundamentals.columns else fundamentals
        )

    _require(fundamentals, {"ticker", "filed", "period_end", "form"})

    frame = fundamentals
    if forms:
        # An amendment carries the base form plus a suffix, so match on the base.
        base_form = frame["form"].str.upper().str.replace("/A", "", regex=False)
        frame = frame.loc[base_form.isin([f.upper() for f in forms])]
    if tickers is not None:
        frame = frame.loc[frame["ticker"].isin(tickers)]

    # The rule. Everything else in this module is bookkeeping around it.
    frame = frame.loc[frame["filed"] <= stamp]

    if frame.empty:
        return frame.set_index("ticker")

    # Most recent filing per company. Ties on `filed` break by period, so a
    # same-day filing of two quarters yields the later one.
    frame = frame.sort_values(["ticker", "filed", "period_end"])
    return frame.drop_duplicates(subset=["ticker"], keep="last").set_index("ticker")


def as_of_many(
    fundamentals: pd.DataFrame,
    dates: list[pd.Timestamp] | pd.DatetimeIndex,
    *,
    tickers: list[str] | None = None,
    forms: tuple[str, ...] = ("10-K", "10-Q"),
) -> pd.DataFrame:
    """Stack `as_of` across several decision dates.

    Returns a frame indexed by (as_of_date, ticker). Built by looping rather
    than by a merge_asof so the single-date rule above stays the only place the
    filter is expressed -- one implementation, one thing to get right.
    """
    frames = []
    for date in dates:
        snapshot = as_of(fundamentals, date, tickers=tickers, forms=forms)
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

    A diagnostic, and the assumption this module rests on. Values near zero
    across a real dataset would mean `filed` is not the filing date, and every
    guarantee here would be void. The quality gate checks exactly that.
    """
    return (fundamentals["filed"] - fundamentals["period_end"]).dt.days


def _require(frame: pd.DataFrame, needed: set[str]) -> None:
    missing = needed - set(frame.columns)
    if missing:
        raise PointInTimeError(f"fundamentals frame is missing columns {sorted(missing)}")
