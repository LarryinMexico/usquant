"""What the model is asked to predict.

A cross-sectional stock selector should not be asked to forecast the market.
Predicting raw forward return means most of the signal available is the market
direction, which no stock-level factor knows and which the strategy does not
trade anyway -- it holds a long book at all times. Subtracting a
cross-sectional baseline strips that out and leaves the question actually being
asked: which of these names will beat the others.

The label for a name at date `t` covers the window `(t, t + horizon]`. It is
not knowable at `t`. That is the entire reason `usquant.model.splits` exists,
and the reason the last `horizon` months of any sample carry no label at all
rather than a partial one.
"""

from __future__ import annotations

import pandas as pd

from usquant.config import LabelConfig
from usquant.features.registry import as_of_sample


class LabelError(ValueError):
    """Raised when labels cannot be built from the inputs given."""


def forward_returns(
    close_adj: pd.DataFrame,
    dates: pd.DatetimeIndex,
    horizon_months: int,
) -> pd.DataFrame:
    """Total return from each rebalance date to `horizon_months` later.

    Computed from the adjusted close, so dividends count. Using the raw close
    would book every ex-dividend gap as a loss -- the defect that dominated the
    previous project's reported performance.

    The final `horizon_months` dates have no observable future and come back
    missing. Filling them would be inventing the answer the model is being
    graded on.
    """
    if horizon_months < 1:
        raise LabelError(f"horizon_months must be positive, got {horizon_months}")

    start = as_of_sample(close_adj, dates)
    ahead = pd.DatetimeIndex([d + pd.DateOffset(months=horizon_months) for d in dates])

    last_session = close_adj.index.max()
    end = as_of_sample(close_adj, ahead)
    # A horizon reaching past the data does not have a return yet; sampling
    # would otherwise quietly reuse the last available price and report zero.
    end.loc[ahead > last_session] = float("nan")
    end.index = dates

    return end / start - 1


def cross_sectional_excess(
    returns: pd.DataFrame,
    baseline: str,
    *,
    sectors: pd.Series | None = None,
    min_names: int = 5,
) -> pd.DataFrame:
    """Subtract a per-date baseline from each name's return.

    Args:
        returns: Wide, dates by tickers.
        baseline: `market_median` or `sector_median`.
        sectors: Required for `sector_median`.
        min_names: A group smaller than this has no meaningful median, so its
            members are left unlabelled rather than measured against one or two
            peers.

    The median rather than the mean, deliberately. A single name doubling in a
    month drags a mean enough to relabel every other name in the group as an
    underperformer.
    """
    if returns.empty:
        return returns

    if baseline == "market_median":
        counts = returns.notna().sum(axis=1)
        centre = returns.median(axis=1)
        return returns.sub(centre, axis=0).where(counts >= min_names, other=float("nan"))

    if baseline != "sector_median":
        raise LabelError(f"unknown baseline {baseline!r}")

    if sectors is None:
        raise LabelError("baseline 'sector_median' needs a sector mapping")

    mapped = sectors.reindex(returns.columns)
    known = mapped.notna() & (mapped.astype(str).str.len() > 0)
    if not known.any():
        raise LabelError("no ticker in the returns frame has a known sector")

    out = pd.DataFrame(float("nan"), index=returns.index, columns=returns.columns)
    covered = returns.loc[:, known.to_numpy()]
    groups = mapped[known]

    medians = covered.T.groupby(groups).transform("median").T
    counts = covered.notna().T.groupby(groups).transform("sum").T

    excess = covered - medians
    out.loc[:, known.to_numpy()] = excess.where(counts >= min_names)
    return out


def build(
    close_adj: pd.DataFrame,
    dates: pd.DatetimeIndex,
    config: LabelConfig,
    *,
    sectors: pd.Series | None = None,
) -> pd.Series:
    """Labels as a long series indexed by (date, ticker).

    The shape the model consumes, and the single entry point so a backtest and
    a diagnostic cannot end up grading against differently constructed targets.
    """
    returns = forward_returns(close_adj, dates, config.horizon_months)
    excess = cross_sectional_excess(returns, config.baseline, sectors=sectors)

    out = excess.stack(future_stack=True)
    out.index.names = ["date", "ticker"]
    out.name = "label"
    return out.dropna().sort_index()


def observable_dates(dates: pd.DatetimeIndex, last_session: pd.Timestamp, horizon_months: int):
    """Dates whose label has actually finished by `last_session`.

    Useful for asserting that an evaluation is not silently scoring itself on
    windows that have not closed.
    """
    cutoff = last_session - pd.DateOffset(months=horizon_months)
    return dates[dates <= cutoff]
