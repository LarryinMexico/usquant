"""Tests for the transaction cost model.

Numbers here are chosen so the expected answer can be worked out by hand and
checked against the arithmetic in the assertion, rather than recorded from
whatever the code happened to produce.
"""

from __future__ import annotations

import dataclasses

import pandas as pd
import pytest

from usquant import config as cfg
from usquant.portfolio import costs
from usquant.portfolio.costs import CostBreakdown


@pytest.fixture
def cost_config():
    return cfg.load().strategy.costs


def series(**kwargs) -> pd.Series:
    return pd.Series(kwargs, dtype=float)


# ─── The asymmetry ────────────────────────────────────────────────────────────


def test_selling_costs_more_than_buying(cost_config):
    """Regulatory fees fall on sells alone. A model that splits round-trip cost
    evenly across both legs misprices any strategy whose buys and sells are
    unbalanced, and misattributes trading cost to holding."""
    prices = series(A=100.0)
    volume = series(A=1_000_000_000.0)

    buy = costs.estimate(series(A=10_000.0), cost_config, prices=prices, dollar_volume=volume)
    sell = costs.estimate(series(A=-10_000.0), cost_config, prices=prices, dollar_volume=volume)

    assert sell.total > buy.total
    assert buy.regulatory == pytest.approx(0.0)
    assert sell.regulatory > 0


def test_sec_fee_is_charged_on_sale_proceeds(cost_config):
    """$10,000 sold at the Section 31 rate. Worked by hand, not recorded."""
    sold = 10_000.0
    result = costs.estimate(series(A=-sold), cost_config, prices=series(A=100.0))

    # 100 shares sold, comfortably under the per-trade cap.
    expected_taf = 100 * cost_config.finra_taf_per_share
    expected_sec = sold * cost_config.sec_fee_rate

    assert result.regulatory == pytest.approx(expected_sec + expected_taf)


def test_finra_fee_cap_binds_on_a_large_share_count(cost_config):
    """The cap bites above roughly fifty thousand shares, which a cheap name
    reaches easily. Applying it per name rather than in aggregate matters."""
    # A million shares at $1.
    result = costs.estimate(series(A=-1_000_000.0), cost_config, prices=series(A=1.0))

    uncapped = 1_000_000 * cost_config.finra_taf_per_share
    sec = 1_000_000.0 * cost_config.sec_fee_rate

    assert uncapped > cost_config.finra_taf_cap, "test case does not reach the cap"
    assert result.regulatory == pytest.approx(sec + cost_config.finra_taf_cap)


def test_per_share_fees_are_skipped_without_prices(cost_config):
    """Share counts are unknowable from currency amounts alone. Omitting the
    fee understates cost, which the docstring says plainly rather than the
    code guessing a price."""
    result = costs.estimate(series(A=-10_000.0), cost_config)
    assert result.regulatory == pytest.approx(10_000.0 * cost_config.sec_fee_rate)


# ─── Spread ───────────────────────────────────────────────────────────────────


def test_tier_assignment_follows_dollar_volume(cost_config):
    thresholds = cost_config.liquidity_tier_dollar_volume
    volume = series(
        MEGA=thresholds["mega"] * 2,
        LARGE=thresholds["large"] * 2,
        MID=thresholds["mid"] * 2,
        SMALL=thresholds["mid"] / 2,
    )
    tiers = costs.assign_tiers(volume, cost_config)

    assert tiers["MEGA"] == "mega"
    assert tiers["LARGE"] == "large"
    assert tiers["MID"] == "mid"
    assert tiers["SMALL"] == "small"


def test_tier_boundary_is_inclusive(cost_config):
    exact = series(A=cost_config.liquidity_tier_dollar_volume["mega"])
    assert costs.assign_tiers(exact, cost_config)["A"] == "mega"


def test_unknown_liquidity_is_treated_as_the_widest_spread(cost_config):
    """Assuming a name is liquid when we do not know is how a backtest awards
    itself fills it could not have got."""
    tiers = costs.assign_tiers(series(A=float("nan")), cost_config)
    assert tiers["A"] == "small"


def test_illiquid_names_cost_more_to_trade(cost_config):
    liquid = costs.estimate(
        series(A=10_000.0),
        cost_config,
        dollar_volume=series(A=cost_config.liquidity_tier_dollar_volume["mega"] * 2),
    )
    illiquid = costs.estimate(
        series(A=10_000.0),
        cost_config,
        dollar_volume=series(A=1_000.0),
    )
    assert illiquid.spread > liquid.spread


def test_spread_is_charged_on_both_sides(cost_config):
    """Half the quoted spread is paid buying and again selling."""
    volume = series(A=1_000_000_000.0)
    buy = costs.estimate(series(A=10_000.0), cost_config, dollar_volume=volume)
    sell = costs.estimate(series(A=-10_000.0), cost_config, dollar_volume=volume)
    assert buy.spread == pytest.approx(sell.spread)
    assert buy.spread > 0


def test_spread_matches_the_configured_basis_points(cost_config):
    volume = series(A=cost_config.liquidity_tier_dollar_volume["mega"] * 2)
    result = costs.estimate(series(A=10_000.0), cost_config, dollar_volume=volume)
    assert result.spread == pytest.approx(10_000.0 * cost_config.half_spread_bps["mega"] / 1e4)


# ─── Impact ───────────────────────────────────────────────────────────────────


def test_impact_grows_with_participation(cost_config):
    """Consuming a larger share of the day's volume costs more per dollar."""
    small = costs.estimate(series(A=10_000.0), cost_config, dollar_volume=series(A=100_000_000.0))
    large = costs.estimate(
        series(A=10_000_000.0), cost_config, dollar_volume=series(A=100_000_000.0)
    )

    small_bps = small.impact / 10_000.0
    large_bps = large.impact / 10_000_000.0
    assert large_bps > small_bps


def test_impact_is_charged_on_the_average_fill_not_the_worst(cost_config):
    """The order walks the book, so the average share fills at half the total
    price move. Charging the full move assumes every share filled last."""
    notional = 1_000_000.0
    volume = 100_000_000.0  # 1% participation
    result = costs.estimate(series(A=notional), cost_config, dollar_volume=series(A=volume))

    full_move_bps = 1.0 * cost_config.impact_bps_per_pct_adv
    assert result.impact == pytest.approx(notional * full_move_bps / 1e4 / 2)


def test_impact_is_skipped_without_volume(cost_config):
    assert costs.estimate(series(A=10_000.0), cost_config).impact == pytest.approx(0.0)


# ─── Aggregation ──────────────────────────────────────────────────────────────


def test_breakdown_total_is_the_sum_of_its_parts():
    breakdown = CostBreakdown(commission=1.0, regulatory=2.0, spread=3.0, impact=4.0)
    assert breakdown.total == pytest.approx(10.0)
    assert breakdown.as_bps(100_000.0) == pytest.approx(1.0)


def test_no_trades_costs_nothing(cost_config):
    assert costs.estimate(series(A=0.0, B=0.0), cost_config).total == pytest.approx(0.0)
    assert costs.estimate(pd.Series(dtype=float), cost_config).total == pytest.approx(0.0)


def test_rebalance_cost_prices_the_weight_change(cost_config):
    """Moving half a book from one name to another trades that half twice --
    once out, once in."""
    current = series(A=0.5, B=0.5)
    target = series(A=0.0, B=1.0)
    nav = 100_000.0

    result = costs.rebalance_cost(target, current, nav, cost_config)
    direct = costs.estimate(series(A=-50_000.0, B=50_000.0), cost_config)

    assert result.total == pytest.approx(direct.total)


def test_holding_unchanged_weights_is_free(cost_config):
    held = series(A=0.5, B=0.5)
    assert costs.rebalance_cost(held, held, 100_000.0, cost_config).total == pytest.approx(0.0)


def test_rebalance_cost_rejects_a_non_positive_nav(cost_config):
    with pytest.raises(ValueError, match="nav"):
        costs.rebalance_cost(series(A=1.0), series(A=0.0), 0.0, cost_config)


# ─── Sanity figures ───────────────────────────────────────────────────────────


def test_a_liquid_us_rebalance_is_cheap(cost_config):
    """The whole reason this project moved market. A full turnover of a liquid
    US book runs a few basis points; the Taiwan equivalent was 58.5 bps a round
    trip, which ate the edge before the model said anything."""
    tickers = [f"T{i:02d}" for i in range(40)]
    trades = pd.Series({t: (6_250.0 if i % 2 else -6_250.0) for i, t in enumerate(tickers)})
    prices = pd.Series({t: 50.0 for t in tickers})
    volume = pd.Series({t: 200_000_000.0 for t in tickers})

    result = costs.estimate(trades, cost_config, prices=prices, dollar_volume=volume)
    bps = result.as_bps(float(trades.abs().sum()))

    assert 0 < bps < 10, f"expected single-digit bps for liquid US names, got {bps:.1f}"


def test_spread_dominates_the_cost_of_a_liquid_trade(cost_config):
    """With zero commission and small regulatory fees, the spread assumption is
    where nearly all the cost lives -- which is why Phase 5 must stress it."""
    result = costs.estimate(
        series(A=100_000.0),
        cost_config,
        prices=series(A=50.0),
        dollar_volume=series(A=200_000_000.0),
    )
    assert result.spread / result.total > 0.8


def test_annualised_drag_is_material_at_realistic_turnover():
    """A figure to hold next to any backtest. If the claimed edge is smaller
    than this, the edge is the cost model's error bar."""
    drag = costs.annualised_drag(
        turnover_per_rebalance=0.60, rebalances_per_year=12, round_trip_bps=20.0
    )
    assert drag == pytest.approx(0.0144)


def test_summary_reports_the_attribution(cost_config):
    result = costs.estimate(
        series(A=10_000.0), cost_config, prices=series(A=50.0), dollar_volume=series(A=1e9)
    )
    text = costs.summarise(result, 10_000.0)

    assert "bps" in text
    assert "spread" in text
    assert "total" in text


# ─── Configuration guards ─────────────────────────────────────────────────────


def test_config_rejects_spreads_that_narrow_as_liquidity_falls(cost_config):
    """An inverted spread ladder would make illiquid names look cheap to trade,
    and nothing at the point of use would notice."""
    inverted = dict(cost_config.half_spread_bps)
    inverted["small"] = 0.5
    with pytest.raises(cfg.ConfigError, match="must not decrease"):
        dataclasses.replace(cost_config, half_spread_bps=inverted)


def test_config_rejects_unordered_tier_thresholds(cost_config):
    thresholds = dict(cost_config.liquidity_tier_dollar_volume)
    thresholds["mid"] = thresholds["mega"] * 10
    with pytest.raises(cfg.ConfigError, match="decrease strictly"):
        dataclasses.replace(cost_config, liquidity_tier_dollar_volume=thresholds)


def test_config_rejects_a_negative_fee(cost_config):
    with pytest.raises(cfg.ConfigError, match="non-negative"):
        dataclasses.replace(cost_config, sec_fee_rate=-0.001)


def test_a_name_absent_from_the_volume_series_gets_the_widest_spread(cost_config):
    """Not the same path as a NaN volume: this name is missing from the series
    entirely. Both must land on the conservative tier."""
    result = costs.estimate(
        series(A=10_000.0, B=10_000.0),
        cost_config,
        dollar_volume=series(A=1_000_000_000.0),  # B absent
    )
    liquid_only = costs.estimate(
        series(A=10_000.0), cost_config, dollar_volume=series(A=1_000_000_000.0)
    )
    b_spread = result.spread - liquid_only.spread

    assert b_spread == pytest.approx(10_000.0 * cost_config.half_spread_bps["small"] / 1e4)
