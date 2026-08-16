"""Position limits.

Three constraints, each a pure function from weights to weights. They are kept
separate from selection and weighting so each can be tested against a case
whose answer is calculable by hand.

The per-name cap is the one that went wrong last time. The old project clipped
once and renormalised, which pushes the freed weight onto other names and can
lift them above the cap in turn -- so the cap silently did not hold. Worse, its
guard for the unsatisfiable case returned equal weights instead of raising, and
the configuration it shipped hit that branch every single run: an 8% cap on a
five-name book. Every document claimed the cap was active. It was dead code.

Both caps here use water-filling, and both freeze what they have already
capped. Without freezing, a later pass tops a capped position back up and the
limit quietly fails to hold -- the same class of bug as the original, just one
iteration further in. Both also refuse an infeasible request rather than
returning something that merely looks plausible: n names cannot all sit below
1/n of the book, and k sectors cannot all sit below 1/k of it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class RiskLimitError(ValueError):
    """Raised when a limit cannot be satisfied."""


def cap_weights(weights: pd.Series, cap: float, *, tolerance: float = 1e-9) -> pd.Series:
    """Hold every weight at or below `cap`, preserving the total.

    Water-filling: clip the offenders to the cap, freeze them there, and share
    what was freed among the names still below it, in proportion to their
    current weight. Repeat, because redistribution can push another name over.
    Each pass freezes at least one name, so it terminates.

    Raises:
        RiskLimitError: If `cap` is too tight for the number of names. With n
            names no allocation can hold every weight below 1/n. This fails
            loudly rather than quietly returning something else; the config
            layer rejects the same condition at load time.
    """
    if weights.empty:
        return weights

    total = float(weights.sum())
    if total <= 0:
        raise RiskLimitError("cannot cap weights that do not sum to a positive number")

    if cap * len(weights) < total - tolerance:
        raise RiskLimitError(
            f"a {cap:.1%} cap is unreachable across {len(weights)} names: the most even "
            f"allocation possible puts {total / len(weights):.1%} in each. Either widen the cap "
            f"or hold more names."
        )

    out = weights.astype(float).copy()
    frozen = pd.Series(False, index=out.index)

    for _ in range(len(out) + 1):
        over = (out > cap + tolerance) & ~frozen
        if not over.any():
            return out

        excess = float((out[over] - cap).sum())
        out[over] = cap
        frozen |= over

        free = ~frozen
        if not free.any():
            # Everything is at the cap. Feasibility was checked above, so this
            # means the total exactly fills every slot; nothing left to place.
            return out

        headroom = out[free]
        if headroom.sum() <= 0:
            out[free] = excess / int(free.sum())
        else:
            out[free] = headroom + excess * headroom / headroom.sum()

    raise RiskLimitError(f"weight capping did not converge below {cap:.1%}")


def cap_sectors(
    weights: pd.Series,
    sectors: pd.Series,
    cap: float,
    *,
    tolerance: float = 1e-9,
) -> pd.Series:
    """Hold each sector's total at or below `cap`, preserving the overall total.

    The same water-filling as `cap_weights`, one level up. A sector brought to
    the cap is frozen, so a later pass cannot quietly refill it.

    Names with no known sector are left alone and never receive redistributed
    weight, rather than being pooled into one synthetic bucket -- that would
    invent a concentration that does not exist.

    Raises:
        RiskLimitError: If the mapped sectors cannot absorb the mapped weight,
            which happens when `cap` times the number of distinct sectors falls
            short of the weight needing a home.

    The old project ran a five-name book with three financials in it -- 60% of
    the portfolio in one sector, with nothing anywhere to notice.
    """
    if weights.empty:
        return weights

    mapped = sectors.reindex(weights.index)
    known = mapped.notna() & (mapped.astype(str).str.len() > 0)
    if not known.any():
        return weights

    out = weights.astype(float).copy()
    mapped_total = float(out[known].sum())
    n_sectors = int(mapped[known].nunique())

    if cap * n_sectors < mapped_total - tolerance:
        raise RiskLimitError(
            f"a {cap:.1%} sector cap cannot hold {mapped_total:.1%} of the book across "
            f"{n_sectors} sectors: the most even split possible puts "
            f"{mapped_total / n_sectors:.1%} in each. Either widen the cap or select across "
            f"more sectors."
        )

    frozen_sectors: set = set()
    for _ in range(n_sectors + 1):
        totals = out[known].groupby(mapped[known]).sum()
        over = totals.loc[(totals > cap + tolerance) & ~totals.index.isin(frozen_sectors)]
        if over.empty:
            return out

        excess = 0.0
        for sector, total in over.items():
            members = out.index[known & (mapped == sector)]
            scale = cap / total
            excess += float(out[members].sum()) * (1 - scale)
            out[members] = out[members] * scale
            frozen_sectors.add(sector)

        # Only names in mapped, unfrozen sectors may absorb the freed weight.
        # Unmapped names are excluded: we cannot verify a limit we cannot see.
        receivers = out.index[known & ~mapped.isin(frozen_sectors)]
        if len(receivers) == 0 or out[receivers].sum() <= 0:
            return out
        out[receivers] = out[receivers] + excess * out[receivers] / out[receivers].sum()

    return out


def limit_turnover(
    target: pd.Series,
    current: pd.Series,
    max_turnover: float,
) -> pd.Series:
    """Move only part of the way to `target` if the full move trades too much.

    Turnover is measured the standard way, half the sum of absolute weight
    changes, so a complete replacement of the book is 1.0.

    When the limit binds, the book moves a fraction of the way along the
    straight line from current to target. Scaling the whole move keeps the
    intended relative positions rather than truncating an arbitrary subset of
    the trades, which is what a naive "stop once the budget is spent" loop
    does -- and that ordering-dependent behaviour is how the old live trader
    silently skipped its highest-ranked buys when cash ran short.
    """
    if target.empty:
        return target

    universe = target.index.union(current.index)
    goal = target.reindex(universe).fillna(0.0)
    start = current.reindex(universe).fillna(0.0)

    required = turnover(goal, start)
    if required <= max_turnover or np.isclose(required, 0.0):
        return goal.loc[goal > 0]

    scale = max_turnover / required
    blended = start + scale * (goal - start)
    return blended.loc[blended > 0]


def turnover(target: pd.Series, current: pd.Series) -> float:
    """Half the sum of absolute weight changes; a full replacement is 1.0."""
    universe = target.index.union(current.index)
    goal = target.reindex(universe).fillna(0.0)
    start = current.reindex(universe).fillna(0.0)
    return float((goal - start).abs().sum() / 2)
