"""Cross-sectional preparation of raw factor values.

Raw factor values are not comparable across dates or across each other. A
book-to-price of 0.4 means something different in 2009 than in 2021, and
momentum measured in return units cannot be averaged against leverage measured
as a ratio. Standardising within each date fixes both: the model sees where a
name sits relative to its peers on that day, not an absolute level whose
meaning drifts.

Every operation here runs **within a single date**. Nothing pools across time,
so nothing can carry information backwards from a later cross-section into an
earlier one.

Two deliberate choices:

- **Winsorise by quantile, not by standard deviations.** Clipping at three
  sigma uses a standard deviation the outliers themselves inflate, so a single
  extreme value widens the band that was supposed to contain it. Quantiles do
  not have that feedback.
- **Leave missing values missing.** Filling a gap with the cross-sectional mean
  invents a fact -- it asserts a company was exactly average on a measure it
  never reported. Gradient-boosted trees handle absence natively and learn from
  the pattern of it. The old project instead dropped any row with a single gap,
  which discarded most newly listed companies and every firm with an incomplete
  filing history.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def winsorise(frame: pd.DataFrame, lower: float = 0.01, upper: float = 0.99) -> pd.DataFrame:
    """Clip each row to its own quantile band.

    Args:
        frame: Wide, dates by tickers.
        lower: Lower quantile, as a fraction.
        upper: Upper quantile.

    A row with too few observations to estimate quantiles is returned
    unchanged rather than collapsed toward its handful of values.
    """
    if frame.empty:
        return frame
    if not 0 <= lower < upper <= 1:
        raise ValueError(f"quantiles must satisfy 0 <= lower < upper <= 1, got {lower}, {upper}")

    low = frame.quantile(lower, axis=1)
    high = frame.quantile(upper, axis=1)
    return frame.clip(lower=low, upper=high, axis=0)


def zscore(frame: pd.DataFrame, *, min_names: int = 10) -> pd.DataFrame:
    """Standardise each row to zero mean and unit spread.

    A date with fewer than `min_names` observations is blanked rather than
    standardised. With a handful of names the mean and spread are mostly noise,
    and the resulting scores would look like real signal to everything
    downstream.
    """
    if frame.empty:
        return frame

    counts = frame.notna().sum(axis=1)
    mean = frame.mean(axis=1)
    spread = frame.std(axis=1)
    # A constant cross-section has no dispersion to standardise by; dividing
    # would produce infinities rather than the zeros it should.
    spread = spread.where(spread > 0)

    standardised = frame.sub(mean, axis=0).div(spread, axis=0)
    return standardised.where(counts >= min_names)


def rank_normalise(frame: pd.DataFrame, *, min_names: int = 10) -> pd.DataFrame:
    """Map each row onto roughly standard-normal scores by rank.

    An alternative to `zscore` that discards magnitude entirely. Worth reaching
    for when a factor's distribution is badly skewed even after winsorising,
    since ranks are unaffected by the shape of the tail.
    """
    if frame.empty:
        return frame

    counts = frame.notna().sum(axis=1)
    ranks = frame.rank(axis=1, pct=True)
    # Pull the extremes off 0 and 1, where the inverse normal is unbounded.
    squeezed = ranks.mul(counts.sub(1) / counts, axis=0).add(0.5 / counts, axis=0)

    from scipy.stats import norm

    out = pd.DataFrame(
        norm.ppf(squeezed.to_numpy(dtype=float)),
        index=frame.index,
        columns=frame.columns,
    )
    return out.where(frame.notna()).where(counts >= min_names)


def neutralise(frame: pd.DataFrame, groups: pd.Series) -> pd.DataFrame:
    """Subtract each group's own mean, within each date.

    Applied by sector, this stops a factor from being a disguised sector bet.
    Book-to-price without it largely ranks banks above software companies every
    single month, which is a sector view dressed as a value signal.

    Names with no group are left as they are rather than pooled into one, which
    would invent a group that does not exist.
    """
    if frame.empty or groups.empty:
        return frame

    mapped = groups.reindex(frame.columns)
    known = mapped.notna() & (mapped.astype(str).str.len() > 0)
    if not known.any():
        return frame

    out = frame.copy()
    covered = frame.loc[:, known.to_numpy()]
    group_means = covered.T.groupby(mapped[known]).transform("mean").T
    out.loc[:, known.to_numpy()] = covered - group_means
    return out


def prepare(
    frame: pd.DataFrame,
    *,
    groups: pd.Series | None = None,
    lower: float = 0.01,
    upper: float = 0.99,
    min_names: int = 10,
) -> pd.DataFrame:
    """Winsorise, optionally neutralise, then standardise.

    The order matters. Winsorising first stops one extreme value from dragging
    a group mean, and standardising last means the output is comparable across
    factors whatever was done before it.
    """
    out = winsorise(frame, lower, upper)
    if groups is not None:
        out = neutralise(out, groups)
    return zscore(out, min_names=min_names)


def prepare_panel(
    factors: dict[str, pd.DataFrame],
    *,
    groups: pd.Series | None = None,
    **kwargs,
) -> pd.DataFrame:
    """Prepare every factor and stack them into the model's input frame.

    Returns a frame indexed by (date, ticker) with one column per factor.
    """
    if not factors:
        return pd.DataFrame()

    prepared = {
        name: prepare(frame, groups=groups, **kwargs).stack(future_stack=True)
        for name, frame in factors.items()
    }
    out = pd.DataFrame(prepared)
    out.index.names = ["date", "ticker"]
    return out.sort_index()


def coverage(frame: pd.DataFrame) -> pd.Series:
    """Fraction of names with a value, per date.

    A factor that covers a third of the universe is not necessarily useless,
    but it is quietly selecting a subset, and that should be a decision rather
    than an accident.
    """
    if frame.empty:
        return pd.Series(dtype=float)
    return frame.notna().sum(axis=1) / max(frame.shape[1], 1)


def information_coefficient(
    factor_values: pd.DataFrame,
    forward_returns: pd.DataFrame,
    *,
    min_names: int = 10,
) -> pd.Series:
    """Rank correlation between a factor and the returns that followed, per date.

    Spearman rather than Pearson: the question is whether the factor ordered
    names correctly, not whether the relationship was linear.

    The caller is responsible for `forward_returns` being genuinely forward.
    This function has no way to check, and computing it against contemporaneous
    returns produces a beautiful number that means nothing.
    """
    common_dates = factor_values.index.intersection(forward_returns.index)
    results = {}
    for date in common_dates:
        x = factor_values.loc[date]
        y = forward_returns.loc[date]
        pair = pd.concat([x, y], axis=1).dropna()
        if len(pair) < min_names:
            continue
        correlation = pair.iloc[:, 0].corr(pair.iloc[:, 1], method="spearman")
        if not np.isnan(correlation):
            results[date] = correlation
    return pd.Series(results, dtype=float).sort_index()


def information_ratio(ic: pd.Series) -> float:
    """Mean information coefficient over its own standard deviation.

    Signed, deliberately. The old project selected factors on the absolute
    value, which treats a factor that reliably points the wrong way as
    equivalent to one that points the right way -- and then relied on a
    hand-applied sign flip, chosen using the whole sample, to fix it.
    """
    if ic.empty or ic.std() == 0 or np.isnan(ic.std()):
        return float("nan")
    return float(ic.mean() / ic.std())
