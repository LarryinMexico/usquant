"""Tests for the backtest engine and its metrics.

Scenarios are small enough that the right answer can be worked out on paper.
That matters more here than anywhere else in the project: an engine that is
subtly generous produces a plausible equity curve, and there is nothing in the
output to say it was wrong.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from usquant import config as cfg
from usquant.backtest import engine, metrics
from usquant.backtest.engine import BacktestError

SESSIONS = pd.bdate_range("2024-01-01", periods=60)


def strategy(**changes):
    base = cfg.load().strategy
    sections = {
        name: dataclasses.replace(getattr(base, name), **values) for name, values in changes.items()
    }
    return dataclasses.replace(base, **sections)


def free_config():
    """Zero every cost, so a scenario's arithmetic is exactly checkable."""
    base = cfg.load().strategy
    free = dataclasses.replace(
        base.costs,
        commission_per_share=0.0,
        sec_fee_rate=0.0,
        finra_taf_per_share=0.0,
        finra_taf_cap=0.0,
        half_spread_bps={"mega": 0.0, "large": 0.0, "mid": 0.0, "small": 0.0},
        impact_bps_per_pct_adv=0.0,
    )
    return dataclasses.replace(base, costs=free)


def flat_prices(**series) -> pd.DataFrame:
    return pd.DataFrame({k: pd.Series(v, index=SESSIONS) for k, v in series.items()})


# ─── Arithmetic that can be checked on paper ──────────────────────────────────


def test_buy_and_hold_tracks_the_price():
    """One name, fully invested, price doubles. With costs off the book must
    double, less nothing."""
    prices = flat_prices(A=100.0)
    prices.loc[prices.index[30:], "A"] = 200.0

    weights = pd.DataFrame({"A": [1.0]}, index=[SESSIONS[0]])
    result = engine.run(weights, prices, free_config(), initial_capital=100_000.0)

    assert result.equity.iloc[-1] == pytest.approx(200_000.0)


def test_cash_that_is_not_allocated_does_not_move():
    """Weights summing to half leave half in cash, which does not participate
    in the rally."""
    prices = flat_prices(A=100.0)
    prices.loc[prices.index[30:], "A"] = 200.0

    weights = pd.DataFrame({"A": [0.5]}, index=[SESSIONS[0]])
    result = engine.run(weights, prices, free_config(), initial_capital=100_000.0)

    assert result.equity.iloc[-1] == pytest.approx(150_000.0)


def test_an_empty_target_stays_in_cash():
    prices = flat_prices(A=100.0)
    prices.loc[prices.index[30:], "A"] = 200.0

    weights = pd.DataFrame({"A": [0.0]}, index=[SESSIONS[0]])
    result = engine.run(weights, prices, free_config(), initial_capital=100_000.0)

    assert result.equity.iloc[-1] == pytest.approx(100_000.0)


# ─── The execution lag ────────────────────────────────────────────────────────


def test_execution_lags_the_signal_by_a_session():
    """The rule the old live trader broke. A signal from the close of day t
    buys at the close of t+1, so the overnight move belongs to whoever already
    held the stock -- not to us."""
    prices = flat_prices(A=100.0)
    jump = SESSIONS[10]
    prices.loc[prices.index >= jump, "A"] = 150.0

    # Signal dated the session before the jump.
    weights = pd.DataFrame({"A": [1.0]}, index=[SESSIONS[9]])
    result = engine.run(weights, prices, free_config(), initial_capital=100_000.0)

    assert result.equity.iloc[-1] == pytest.approx(100_000.0), (
        "the book captured a move that happened before it could possibly have traded"
    )


def test_without_the_lag_the_same_scenario_would_look_profitable():
    """Guard the guard: confirm the scenario really does discriminate, so the
    test above is not passing for some unrelated reason."""
    prices = flat_prices(A=100.0)
    prices.loc[prices.index >= SESSIONS[10], "A"] = 150.0

    # Signal one session earlier still, so execution lands on the jump day.
    weights = pd.DataFrame({"A": [1.0]}, index=[SESSIONS[8]])
    result = engine.run(weights, prices, free_config(), initial_capital=100_000.0)

    # Executes at the close of session 9, which is still 100, then rallies.
    assert result.equity.iloc[-1] == pytest.approx(150_000.0)


def test_a_zero_lag_is_rejected():
    """Two layers refuse it. Configuration will not load a zero lag at all, so
    the engine's own guard is reached only by calling it directly -- which is
    what this checks, since defence in depth is worthless if the inner layer
    was never verified."""
    with pytest.raises(cfg.ConfigError, match="not achievable"):
        strategy(rebalance={"execution_lag_days": 0})

    with pytest.raises(BacktestError, match="not achievable"):
        engine._execution_schedule(pd.Index([SESSIONS[0]]), SESSIONS, lag=0)


def test_a_friday_signal_executes_on_the_monday():
    """The lag counts sessions, not calendar days."""
    prices = flat_prices(A=100.0, B=100.0)
    friday = pd.Timestamp("2024-01-05")
    assert friday.dayofweek == 4

    weights = pd.DataFrame({"A": [1.0], "B": [0.0]}, index=[friday])
    result = engine.run(weights, prices, free_config())

    executed = pd.Timestamp(result.trades["date"].iloc[0])
    assert executed == pd.Timestamp("2024-01-08"), f"executed on {executed:%A %Y-%m-%d}"


# ─── Delisting ────────────────────────────────────────────────────────────────


def test_a_delisted_holding_is_closed_not_dropped():
    """A position whose price series simply ends is one that had to be sold.
    Dropping it books no loss at all -- survivorship bias applied one name at a
    time."""
    prices = flat_prices(A=100.0, B=100.0)
    gone = SESSIONS[30]
    prices.loc[prices.index >= gone, "B"] = np.nan
    prices.loc[prices.index >= gone, "A"] = 100.0

    weights = pd.DataFrame({"A": [0.5], "B": [0.5]}, index=[SESSIONS[0]])
    result = engine.run(weights, prices, free_config(), initial_capital=100_000.0)

    assert not result.liquidations.empty
    assert result.liquidations["ticker"].iloc[0] == "B"
    # Closed at its last price, so nothing was lost or gained on it here.
    assert result.equity.iloc[-1] == pytest.approx(100_000.0)


def test_a_delisting_loss_is_carried_when_the_price_falls_first():
    """The realistic path: the name collapses, then stops printing. The decline
    must be in the curve."""
    prices = flat_prices(A=100.0, B=100.0)
    prices.loc[prices.index[20:30], "B"] = 10.0
    prices.loc[prices.index[30:], "B"] = np.nan

    weights = pd.DataFrame({"A": [0.5], "B": [0.5]}, index=[SESSIONS[0]])
    result = engine.run(weights, prices, free_config(), initial_capital=100_000.0)

    # Half the book fell ninety per cent: 50,000 -> 5,000.
    assert result.equity.iloc[-1] == pytest.approx(55_000.0)


def test_a_target_in_a_name_that_is_not_quoting_is_not_bought():
    prices = flat_prices(A=100.0, B=100.0)
    prices.loc[:, "B"] = np.nan

    weights = pd.DataFrame({"A": [0.5], "B": [0.5]}, index=[SESSIONS[0]])
    result = engine.run(weights, prices, free_config(), initial_capital=100_000.0)

    assert (result.holdings["B"] == 0).all()


# ─── Weights drift; the engine must not rebalance for free ────────────────────


def test_weights_drift_between_rebalances():
    """Holding share counts fixed, a name that rallies becomes a larger share
    of the book. An engine that carried weights forward would silently
    rebalance daily at no cost, which flatters volatile books and is invisible
    in the output."""
    prices = flat_prices(A=100.0, B=100.0)
    prices.loc[prices.index[10:], "A"] = 300.0

    weights = pd.DataFrame({"A": [0.5], "B": [0.5]}, index=[SESSIONS[0]])
    result = engine.run(weights, prices, free_config(), initial_capital=100_000.0)

    final = result.holdings.iloc[-1]
    assert final["A"] == pytest.approx(0.75)
    assert final["B"] == pytest.approx(0.25)


# ─── Costs ────────────────────────────────────────────────────────────────────


def test_costs_reduce_the_book():
    prices = flat_prices(A=100.0)
    weights = pd.DataFrame({"A": [1.0]}, index=[SESSIONS[0]])

    free = engine.run(weights, prices, free_config(), initial_capital=100_000.0)
    charged = engine.run(weights, prices, cfg.load().strategy, initial_capital=100_000.0)

    assert charged.equity.iloc[-1] < free.equity.iloc[-1]
    assert charged.total_cost > 0


def test_costs_are_paid_before_sizing_not_after():
    """Charging costs after sizing lets the book hold more than it can afford,
    which compounds into a free leveraged position over many rebalances."""
    prices = flat_prices(A=100.0)
    weights = pd.DataFrame({"A": [1.0]}, index=[SESSIONS[0]])

    result = engine.run(weights, prices, cfg.load().strategy, initial_capital=100_000.0)
    invested = result.holdings.iloc[-1].sum()

    assert invested <= 1.0 + 1e-9, "the book is holding more than one hundred per cent"


def test_turnover_costs_accumulate_over_rebalances():
    prices = flat_prices(A=100.0, B=100.0)
    dates = [SESSIONS[0], SESSIONS[10], SESSIONS[20], SESSIONS[30]]
    # Alternate the whole book between two names.
    weights = pd.DataFrame({"A": [1.0, 0.0, 1.0, 0.0], "B": [0.0, 1.0, 0.0, 1.0]}, index=dates)

    result = engine.run(weights, prices, cfg.load().strategy, initial_capital=100_000.0)
    assert len(result.costs) == 4
    assert result.equity.iloc[-1] < 100_000.0


# ─── Caveats travel with the result ───────────────────────────────────────────


def test_the_delisting_assumption_is_always_stated():
    """It cannot be fixed on free data, so it must not be forgettable."""
    prices = flat_prices(A=100.0)
    weights = pd.DataFrame({"A": [1.0]}, index=[SESSIONS[0]])
    result = engine.run(weights, prices, free_config())

    assert any("last observed price" in c for c in result.caveats)
    assert "Caveats" in result.summary()


def test_missing_volume_is_declared():
    prices = flat_prices(A=100.0)
    weights = pd.DataFrame({"A": [1.0]}, index=[SESSIONS[0]])
    result = engine.run(weights, prices, free_config())

    assert any("widest spread tier" in c for c in result.caveats)


# ─── Degenerate inputs ────────────────────────────────────────────────────────


def test_no_prices_is_an_error():
    with pytest.raises(BacktestError, match="no price data"):
        engine.run(pd.DataFrame({"A": [1.0]}), pd.DataFrame(), cfg.load().strategy)


def test_weights_that_never_overlap_the_prices_are_an_error():
    prices = flat_prices(A=100.0)
    weights = pd.DataFrame({"A": [1.0]}, index=[pd.Timestamp("2030-01-01")])
    with pytest.raises(BacktestError, match="tradable session"):
        engine.run(weights, prices, cfg.load().strategy)


def test_negative_capital_is_an_error():
    prices = flat_prices(A=100.0)
    weights = pd.DataFrame({"A": [1.0]}, index=[SESSIONS[0]])
    with pytest.raises(BacktestError, match="initial_capital"):
        engine.run(weights, prices, cfg.load().strategy, initial_capital=-1.0)


# ─── Metrics ──────────────────────────────────────────────────────────────────


def test_total_return_and_cagr_agree_over_one_year():
    dates = pd.bdate_range("2023-01-02", "2023-12-29")
    curve = pd.Series(np.linspace(100_000, 110_000, len(dates)), index=dates)

    stats = metrics.performance(curve, 100_000.0)
    assert stats.total_return == pytest.approx(0.10)
    assert stats.cagr == pytest.approx(0.10, abs=0.005)


def test_drawdown_uses_the_daily_curve_not_month_ends():
    """A trough inside a month is a real loss. Sampling monthly can halve a
    reported drawdown, which is how the previous project reported its own."""
    dates = pd.bdate_range("2024-01-01", periods=40)
    values = np.full(len(dates), 100_000.0)
    values[10:15] = 60_000.0  # a mid-month collapse that recovers
    curve = pd.Series(values, index=dates)

    assert metrics.performance(curve).max_drawdown == pytest.approx(-0.40)
    assert curve.resample("ME").last().min() == 100_000.0, "monthly sampling misses it entirely"


def test_a_flat_curve_has_no_sharpe():
    dates = pd.bdate_range("2024-01-01", periods=40)
    flat = pd.Series(100_000.0, index=dates)
    assert np.isnan(metrics.performance(flat).sharpe)


def test_turnover_of_a_full_switch_is_one():
    holdings = pd.DataFrame(
        {"A": [1.0, 0.0], "B": [0.0, 1.0]}, index=pd.bdate_range("2024-01-01", periods=2)
    )
    moved = metrics.turnover(holdings)
    # The first observation has no predecessor and is not a trade.
    assert len(moved) == 1
    assert moved.iloc[0] == pytest.approx(1.0)


def test_turnover_ignores_the_first_observation():
    """Opening a book is not turnover. Counting it inflates the first period
    and, over a short sample, the average."""
    holdings = pd.DataFrame({"A": [1.0, 1.0, 1.0]}, index=pd.bdate_range("2024-01-01", periods=3))
    assert metrics.turnover(holdings).sum() == pytest.approx(0.0)


def test_summary_reports_the_headline_figures():
    dates = pd.bdate_range("2023-01-02", periods=200)
    curve = pd.Series(np.linspace(100_000, 120_000, len(dates)), index=dates)
    text = metrics.summarise(curve, 100_000.0)

    assert "CAGR" in text
    assert "max drawdown" in text
