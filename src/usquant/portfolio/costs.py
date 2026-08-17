"""What it costs to trade.

A module, not constants scattered through the code. The old project defined a
fee rate in three places, they disagreed, and one of them was wrong by a factor
of three; the backtest, the live trader, and the report each charged a
different amount for the same trade.

US equity costs have four parts, and only one of them is a commission:

- **Commission.** Zero at a retail API broker. Kept as a parameter anyway,
  because assuming it away makes the model wrong for anyone who pays one.
- **Regulatory fees.** The SEC Section 31 fee and the FINRA Trading Activity
  Fee, both **charged on sells only**. This asymmetry matters: a model that
  splits total round-trip cost evenly across both legs will misprice any
  strategy whose buys and sells are not balanced, and will misattribute the
  cost of holding versus trading.
- **Spread.** Half the quoted bid-ask, paid on each side. With no quote data
  this is assumed per liquidity tier rather than measured -- the largest soft
  number in the model, and the first thing Phase 5 should stress.
- **Impact.** Moving the price by trading against available liquidity. Scaled
  by the order's share of median daily volume.

Everything returns a breakdown rather than a single number, so a later
sensitivity analysis can say which component a conclusion depends on.

Rates change. The SEC fee in particular is reset periodically and has moved by
more than an order of magnitude across its history; the value in config is a
recent one, not a constant of nature. Verify it against the current SEC fee
advisory before trusting a cost figure to the basis point.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from usquant.config import CostConfig

# Tiers from most to least liquid. `small` is the residual and has no
# threshold of its own.
TIER_ORDER = ("mega", "large", "mid", "small")


@dataclass(frozen=True, slots=True)
class CostBreakdown:
    """Costs of one rebalance, in currency units.

    Kept apart rather than summed so an analysis can attribute a result to a
    component and stress that component alone.
    """

    commission: float
    regulatory: float
    spread: float
    impact: float

    @property
    def total(self) -> float:
        return self.commission + self.regulatory + self.spread + self.impact

    def as_bps(self, notional: float) -> float:
        """Total cost in basis points of the notional traded."""
        return 0.0 if notional <= 0 else 1e4 * self.total / notional

    def __str__(self) -> str:
        return (
            f"commission {self.commission:,.2f}  regulatory {self.regulatory:,.2f}  "
            f"spread {self.spread:,.2f}  impact {self.impact:,.2f}  "
            f"total {self.total:,.2f}"
        )


def assign_tiers(dollar_volume: pd.Series, config: CostConfig) -> pd.Series:
    """Map each name to a liquidity tier from its median daily dollar volume.

    Names with unknown volume fall to `small`. That is the conservative
    default: assuming a name is liquid when we do not know is how a backtest
    quietly awards itself fills it could not have got.
    """
    thresholds = config.liquidity_tier_dollar_volume
    volume = pd.to_numeric(dollar_volume, errors="coerce")

    tier = pd.Series("small", index=volume.index, dtype="object")
    tier[volume >= thresholds["mid"]] = "mid"
    tier[volume >= thresholds["large"]] = "large"
    tier[volume >= thresholds["mega"]] = "mega"
    return tier


def half_spread_bps(dollar_volume: pd.Series, config: CostConfig) -> pd.Series:
    """Assumed half-spread per name, in basis points."""
    tiers = assign_tiers(dollar_volume, config)
    return tiers.map(config.half_spread_bps).astype(float)


def estimate(
    trade_value: pd.Series,
    config: CostConfig,
    *,
    prices: pd.Series | None = None,
    dollar_volume: pd.Series | None = None,
) -> CostBreakdown:
    """Cost of a set of trades.

    Args:
        trade_value: Signed currency amount per ticker. Positive buys, negative
            sells. Zero entries are ignored.
        config: Cost parameters.
        prices: Price per share, needed only for the per-share fees. Without
            it the FINRA fee cannot be computed and is omitted rather than
            guessed, which understates cost -- so it is worth supplying.
        dollar_volume: Median daily dollar volume per name, for the spread tier
            and the impact estimate. Without it every name is treated as the
            least liquid tier and impact is skipped.

    Returns:
        A breakdown in the same currency units as `trade_value`.
    """
    trades = trade_value[trade_value != 0].dropna()
    if trades.empty:
        return CostBreakdown(0.0, 0.0, 0.0, 0.0)

    sells = -trades[trades < 0]  # positive magnitudes
    shares = _shares(trades, prices)

    commission = (
        float(shares.abs().sum() * config.commission_per_share) if shares is not None else 0.0
    )

    # Section 31 applies to the value of sales only.
    sec_fee = float(sells.sum() * config.sec_fee_rate)

    # The Trading Activity Fee is per share sold, capped per trade. The cap
    # binds above roughly fifty thousand shares, which a book this size will
    # reach in cheap names, so applying it per name rather than in aggregate
    # matters.
    taf = 0.0
    if shares is not None:
        sold_shares = shares[shares < 0].abs()
        if not sold_shares.empty:
            per_name = (sold_shares * config.finra_taf_per_share).clip(upper=config.finra_taf_cap)
            taf = float(per_name.sum())

    spread = _spread_cost(trades, config, dollar_volume)
    impact = _impact_cost(trades, config, dollar_volume)

    return CostBreakdown(
        commission=commission,
        regulatory=sec_fee + taf,
        spread=spread,
        impact=impact,
    )


def rebalance_cost(
    target_weights: pd.Series,
    current_weights: pd.Series,
    nav: float,
    config: CostConfig,
    *,
    prices: pd.Series | None = None,
    dollar_volume: pd.Series | None = None,
) -> CostBreakdown:
    """Cost of moving a book of size `nav` from one set of weights to another.

    The entry point the backtest and the executor both use, so a trade is never
    priced two different ways.
    """
    if nav <= 0:
        raise ValueError(f"nav must be positive, got {nav}")

    universe = target_weights.index.union(current_weights.index)
    goal = target_weights.reindex(universe).fillna(0.0)
    start = current_weights.reindex(universe).fillna(0.0)

    return estimate(
        (goal - start) * nav,
        config,
        prices=prices,
        dollar_volume=dollar_volume,
    )


def _shares(trades: pd.Series, prices: pd.Series | None) -> pd.Series | None:
    if prices is None:
        return None
    aligned = pd.to_numeric(prices.reindex(trades.index), errors="coerce")
    usable = aligned > 0
    if not usable.any():
        return None
    return (trades[usable] / aligned[usable]).astype(float)


def _spread_cost(trades: pd.Series, config: CostConfig, dollar_volume: pd.Series | None) -> float:
    """Half the spread, paid on both buys and sells alike."""
    if dollar_volume is None:
        # Unknown liquidity is treated as the widest tier, not the narrowest.
        bps = pd.Series(config.half_spread_bps["small"], index=trades.index, dtype=float)
    else:
        # reindex leaves NaN for names absent from the volume series, and
        # assign_tiers already sends NaN to `small`, so no further fallback is
        # needed here.
        bps = half_spread_bps(dollar_volume.reindex(trades.index), config)

    return float((trades.abs() * bps / 1e4).sum())


def _impact_cost(trades: pd.Series, config: CostConfig, dollar_volume: pd.Series | None) -> float:
    """Price movement caused by the order's own participation.

    Impact is charged on the average fill, not the last share, so the cost is
    half the price move the full order causes. Charging the full move would
    assume every share filled at the worst price.
    """
    if dollar_volume is None or config.impact_bps_per_pct_adv <= 0:
        return 0.0

    volume = pd.to_numeric(dollar_volume.reindex(trades.index), errors="coerce")
    usable = volume > 0
    if not usable.any():
        return 0.0

    participation_pct = 100.0 * trades[usable].abs() / volume[usable]
    move_bps = participation_pct * config.impact_bps_per_pct_adv
    return float((trades[usable].abs() * move_bps / 1e4 / 2).sum())


def annualised_drag(
    turnover_per_rebalance: float,
    rebalances_per_year: int,
    round_trip_bps: float,
) -> float:
    """Yearly return give-up from trading, as a fraction.

    A sanity figure to hold next to any backtest: a strategy turning over 60%
    of a book monthly at 20 bps round trip surrenders about 1.4% a year before
    it has predicted anything. If the edge being claimed is smaller than this
    number, the edge is the cost model's error bar.
    """
    return turnover_per_rebalance * rebalances_per_year * round_trip_bps / 1e4


def summarise(breakdown: CostBreakdown, notional: float) -> str:
    """One block of text stating the cost and where it went."""
    if notional <= 0:
        return "No trading."

    parts = [
        ("commission", breakdown.commission),
        ("regulatory", breakdown.regulatory),
        ("spread", breakdown.spread),
        ("impact", breakdown.impact),
    ]
    lines = [f"Trading cost on {notional:,.0f} notional: {breakdown.as_bps(notional):.1f} bps"]
    for name, value in parts:
        share = 0.0 if breakdown.total <= 0 else value / breakdown.total
        lines.append(f"  {name:<11} {value:>12,.2f}  {share:>5.0%}")
    lines.append(f"  {'total':<11} {breakdown.total:>12,.2f}")
    return "\n".join(lines)
