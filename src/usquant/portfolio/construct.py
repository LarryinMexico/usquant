"""Signals to weights. The only place this happens.

Design principle 2, and the reason the previous project is being rebuilt rather
than repaired. There, the backtest, the live trader, and the report generator
each turned scores into positions independently. They drifted: five holdings
against five against thirty, three different fee assumptions, a stop-loss in
one and not the others, a monthly regime filter in one and a daily one in
another. The backtest validated a strategy nobody was trading, and every
document described a fourth thing.

`build` is the single entry point. The backtest calls it, the executor calls
it, and reports describe its output. If weight logic appears anywhere else,
that is the same defect returning.

The pipeline, in order:

    select      top N by score, with inertia for names already held
    weight      softmax over scores, temperature from config
    cap         per name, then per sector
    turnover    scale the move back if it trades too much
    deploy      scale to the invested fraction, leaving a cash buffer

Every step is deterministic. Ties break by ticker, never by set iteration
order -- the old selection function pulled from a Python set, so which names it
kept could change between runs on identical input.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from usquant.config import StrategyConfig
from usquant.portfolio import risk


class ConstructionError(ValueError):
    """Raised when weights cannot be built from the inputs given."""


def rank_order(scores: pd.Series) -> pd.Index:
    """Tickers best-first, with ties broken by ticker so runs are repeatable.

    The old selection pulled from a Python set, so which of two equally scored
    names survived could differ between runs on identical input.
    """
    # Built from arrays rather than from the index. Promoting the index to a
    # column collides when it is already named `ticker`, which it always is in
    # production and never was in the fixtures.
    frame = pd.DataFrame({"score": scores.to_numpy(), "ticker": scores.index.to_numpy()})
    frame = frame.sort_values(["score", "ticker"], ascending=[False, True])
    return pd.Index(frame["ticker"], name="ticker")


def select(
    scores: pd.Series,
    n_holdings: int,
    *,
    held: set[str] | None = None,
    inertia_keep_rank: int = 0,
    sectors: pd.Series | None = None,
    max_per_sector: int | None = None,
) -> pd.Index:
    """Choose which names to hold.

    A name already held is kept if it still ranks within `inertia_keep_rank`,
    even when it has fallen out of the top `n_holdings`. Rebalancing a
    cross-sectional signal every month churns names that barely moved in rank,
    and the round trip costs more than the rank difference is worth.

    `max_per_sector` caps how many names one sector may contribute. This has
    to happen during selection, not after: a cross-sectional signal frequently
    likes a whole sector at once, and if the top forty names are all banks then
    no reweighting can satisfy a sector limit afterwards. Enforcing it here
    means the limit shapes the book instead of rejecting it.
    """
    if scores.empty:
        return pd.Index([], name="ticker")

    order = rank_order(scores)
    sector_of = sectors.reindex(order).to_dict() if sectors is not None else {}

    def sector_key(ticker: str):
        value = sector_of.get(ticker)
        # Unmapped names are not pooled: each counts against nothing, because
        # a limit we cannot verify should not be invented.
        return value if isinstance(value, str) and value else None

    chosen: list[str] = []
    counts: dict[str, int] = {}

    def take(ticker: str) -> bool:
        key = sector_key(ticker)
        if max_per_sector is not None and key is not None:
            if counts.get(key, 0) >= max_per_sector:
                return False
            counts[key] = counts.get(key, 0) + 1
        chosen.append(ticker)
        return True

    # Names already held come first, so inertia wins a contested sector slot
    # over a newcomer -- keeping a name is free, buying one is not.
    if held and inertia_keep_rank > 0:
        for position, ticker in enumerate(order, start=1):
            if len(chosen) >= n_holdings:
                break
            if ticker in held and position <= inertia_keep_rank:
                take(ticker)

    for ticker in order:
        if len(chosen) >= n_holdings:
            break
        if ticker in chosen:
            continue
        take(ticker)

    # Return in rank order, so output does not depend on what was held before.
    keep = set(chosen)
    return pd.Index([t for t in order if t in keep], name="ticker")


def softmax_weights(scores: pd.Series, temperature: float) -> pd.Series:
    """Weights proportional to exp(score / temperature).

    A higher temperature flattens toward equal weight. Equal weight is the
    honest default: a ranker's scores order names but are not calibrated
    returns, so leaning on their magnitudes claims precision the model has not
    demonstrated.
    """
    if scores.empty:
        return scores
    if temperature <= 0:
        raise ConstructionError(f"temperature must be positive, got {temperature}")

    # Subtract the max before exponentiating; scores can be large enough that
    # exp overflows to inf, which turns every weight into nan.
    shifted = (scores - scores.max()) / temperature
    exponentiated = np.exp(shifted)
    total = exponentiated.sum()
    if total <= 0 or not np.isfinite(total):
        raise ConstructionError("softmax produced no usable weights; check the scores")
    return exponentiated / total


def build(
    scores: pd.Series,
    config: StrategyConfig,
    *,
    sectors: pd.Series | None = None,
    current_weights: pd.Series | None = None,
) -> pd.Series:
    """Turn predicted scores into target portfolio weights.

    Args:
        scores: Predicted score per ticker for one rebalance date. Higher is
            better. NaN scores are dropped rather than treated as zero.
        config: The strategy configuration. All parameters come from here so
            the backtest and the executor cannot be given different ones.
        sectors: Ticker to sector, for the concentration limit. Without it the
            sector cap cannot be applied and is skipped -- deliberately loudly
            in the docstring rather than silently in the code.
        current_weights: What is held now, used for inertia and the turnover
            limit. Omit on the first rebalance.

    Returns:
        Weights summing to `portfolio.invest_ratio`, indexed by ticker, with
        zero-weight names dropped. An empty result means no name qualified,
        which is a legitimate outcome, not an error.

    The book can hold **fewer** than `n_holdings` names as well, if the
    weighting is concentrated enough that tail positions land under
    `min_position_weight`. With standardised scores and the default
    temperature the weighting is near equal and this does not arise, but a low
    temperature and a high floor together will quietly shrink the book. The
    configuration check only rules out a floor above an equal-weight position;
    it cannot anticipate how concentrated the softmax will turn out to be.

    Note that the book can hold **more** than `n_holdings` names. That
    parameter sizes the target selection; when the turnover limit binds, the
    move to that target is only partly completed, so positions being exited sit
    alongside positions being entered until the next rebalance finishes the
    job. Forcing a hard count afterwards would mean selling faster than the
    turnover budget allows, which defeats the constraint it is there to
    respect.
    """
    clean = scores.dropna()
    if clean.empty:
        return pd.Series(dtype=float, name="weight")

    held = set(current_weights.index[current_weights > 0]) if current_weights is not None else None

    # Translate the sector weight cap into a count of names, so selection can
    # honour it. With weights near equal, a sector holding k of n names carries
    # about k/n of the book; keeping k below n times the cap keeps the weight
    # limit reachable. At least one name per sector, or a tight cap on a small
    # book would select nothing.
    max_per_sector = None
    if sectors is not None:
        max_per_sector = max(
            1, int(config.portfolio.n_holdings * config.risk.max_weight_per_sector)
        )

    chosen = select(
        clean,
        config.portfolio.n_holdings,
        held=held,
        inertia_keep_rank=config.portfolio.inertia_keep_rank,
        sectors=sectors,
        max_per_sector=max_per_sector,
    )
    if len(chosen) == 0:
        return pd.Series(dtype=float, name="weight")

    weights = softmax_weights(clean.loc[chosen], config.portfolio.weight_temperature)
    weights = risk.cap_weights(weights, config.risk.max_weight_per_name)

    if sectors is not None:
        weights = risk.cap_sectors(weights, sectors, config.risk.max_weight_per_sector)
        # Sector capping can leave a name above the per-name limit again.
        weights = risk.cap_weights(weights, config.risk.max_weight_per_name)

    if current_weights is not None:
        weights = risk.limit_turnover(
            weights,
            current_weights / config.portfolio.invest_ratio,
            config.risk.max_turnover_per_rebalance,
        )

    weights = weights.loc[weights > 0]
    if weights.empty:
        return pd.Series(dtype=float, name="weight")

    # Normalise before deploying, so the turnover blend above cannot leave the
    # book quietly under- or over-invested.
    weights = weights / weights.sum() * config.portfolio.invest_ratio

    # Drop remnants left behind by a partly completed move. The turnover blend
    # shrinks an exiting position geometrically and never reaches zero, so
    # without a floor the book accumulates names it is perpetually most of the
    # way out of: on a real run it reached twenty-three holdings against a
    # target of ten, three under half a per cent and one at literally zero.
    # Each still costs a spread whenever it is finally traded.
    #
    # Removing them adds slightly to turnover, bounded by the weight removed,
    # which is far smaller than the limit it could breach.
    floor = config.portfolio.min_position_weight * config.portfolio.invest_ratio
    material = weights.loc[weights >= floor]
    if material.empty:
        return pd.Series(dtype=float, name="weight")
    weights = material / material.sum() * config.portfolio.invest_ratio

    weights.name = "weight"
    weights.index.name = "ticker"
    return weights.sort_index()
