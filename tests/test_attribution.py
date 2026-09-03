"""Tests for market attribution.

The module exists to answer "is anything left after market exposure", so the
tests are built around planted answers: a curve that is a known multiple of the
benchmark must come back with that beta and no alpha, and a curve with a known
drift added must come back with that drift.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from usquant.research import attribution


def _curve(daily: np.ndarray, start: str = "2020-01-01") -> pd.Series:
    index = pd.bdate_range(start, periods=len(daily) + 1)
    return pd.Series(np.concatenate([[1.0], (1.0 + daily).cumprod()]), index=index)


def _market(n: int = 1200, seed: int = 7, vol: float = 0.011) -> np.ndarray:
    return np.random.default_rng(seed).normal(0.0004, vol, n)


# ─── Beta ─────────────────────────────────────────────────────────────────────


def test_a_pure_multiple_of_the_market_has_that_beta_and_no_alpha():
    market = _market()
    result = attribution.regress(
        pd.Series(market * 1.4), pd.Series(market), name="levered", benchmark_name="market"
    )
    assert result.beta == pytest.approx(1.4, abs=1e-9)
    assert result.alpha_annual == pytest.approx(0.0, abs=1e-9)
    assert result.r_squared == pytest.approx(1.0, abs=1e-9)
    assert not result.decisive


def test_a_curve_uncorrelated_with_the_market_has_beta_near_zero():
    market = _market()
    independent = np.random.default_rng(99).normal(0.0004, 0.011, len(market))
    result = attribution.regress(pd.Series(independent), pd.Series(market))
    assert abs(result.beta) < 0.15
    assert result.r_squared < 0.05


# ─── Alpha ────────────────────────────────────────────────────────────────────


def test_a_planted_drift_is_recovered_as_alpha():
    market = _market(n=2000)
    # Twenty basis points a day on top of the market, which annualises to
    # roughly 50% -- large enough that a correct estimator cannot miss it.
    result = attribution.regress(pd.Series(market + 0.002), pd.Series(market))
    assert result.alpha_annual == pytest.approx(0.002 * attribution.TRADING_DAYS, rel=1e-6)
    assert result.decisive


def test_alpha_that_is_only_noise_is_not_called_decisive():
    market = _market(n=1500)
    noise = np.random.default_rng(5).normal(0.0, 0.008, len(market))
    result = attribution.regress(pd.Series(market * 1.1 + noise), pd.Series(market))
    assert abs(result.t_stat) < 2
    assert not result.decisive


def test_alpha_is_annualised_arithmetically_not_compounded():
    """The reported figure must be the one the t-statistic describes."""
    market = _market(n=800)
    daily_alpha = 0.0005
    result = attribution.regress(pd.Series(market + daily_alpha), pd.Series(market))
    arithmetic = daily_alpha * attribution.TRADING_DAYS
    compounded = (1 + daily_alpha) ** attribution.TRADING_DAYS - 1
    assert result.alpha_annual == pytest.approx(arithmetic, rel=1e-6)
    assert result.alpha_annual != pytest.approx(compounded, rel=1e-3)


# ─── Volatility decomposition ─────────────────────────────────────────────────


def test_systematic_and_idiosyncratic_volatility_split_the_risk():
    market = _market(n=1500)
    idio = np.random.default_rng(11).normal(0.0, 0.006, len(market))
    result = attribution.regress(pd.Series(market * 1.2 + idio), pd.Series(market))
    # Independent components add in quadrature, not linearly.
    combined = np.hypot(result.systematic_vol, result.idiosyncratic_vol)
    total = np.std(market * 1.2 + idio, ddof=1) * np.sqrt(attribution.TRADING_DAYS)
    assert combined == pytest.approx(total, rel=0.02)


def test_a_pure_market_multiple_carries_no_idiosyncratic_volatility():
    market = _market()
    result = attribution.regress(pd.Series(market * 0.8), pd.Series(market))
    assert result.idiosyncratic_vol == pytest.approx(0.0, abs=1e-9)


# ─── Controls ─────────────────────────────────────────────────────────────────


def test_the_self_regression_control_passes_on_a_sound_series():
    result = attribution.controls(pd.Series(_market()))
    assert result.beta == pytest.approx(1.0, abs=1e-9)


def test_the_control_catches_a_benchmark_shifted_by_one_session():
    """The failure the control exists for: an index misaligned by a day."""
    market = pd.Series(_market())
    shifted = market.shift(1).dropna()
    aligned = market.reindex(shifted.index)
    # Regressing the true series on the shifted one is not a self-regression,
    # and must not return beta 1.
    result = attribution.regress(aligned, pd.Series(shifted.to_numpy(), index=shifted.index))
    assert abs(result.beta - 1.0) > attribution.CONTROL_BETA_TOLERANCE


def test_the_control_raises_rather_than_warning():
    with pytest.raises(attribution.ControlError):
        attribution.controls(pd.Series([0.001, 0.002]))


def test_attribute_runs_the_control_before_reporting_anything():
    curve = _curve(_market(n=2))
    with pytest.raises(attribution.ControlError):
        attribution.attribute({"s": curve}, curve.iloc[:3])


# ─── Levered benchmark ────────────────────────────────────────────────────────


def test_the_levered_benchmark_scales_returns_not_the_curve():
    market = _market(n=300)
    curve = _curve(market)
    doubled = attribution.levered(curve, 2.0)
    assert attribution.returns(doubled).to_numpy() == pytest.approx(market * 2.0, rel=1e-9)


def test_leverage_of_one_reproduces_the_benchmark_returns():
    curve = _curve(_market(n=300))
    assert attribution.returns(attribution.levered(curve, 1.0)).to_numpy() == pytest.approx(
        attribution.returns(curve).to_numpy(), rel=1e-9
    )


# ─── Alignment ────────────────────────────────────────────────────────────────


def test_curves_are_aligned_on_shared_dates_only():
    market = _market(n=400)
    benchmark = _curve(market)
    strategy = _curve(market * 1.3).iloc[100:]
    (result,) = attribution.attribute({"s": strategy}, benchmark)
    assert result.n_days == len(attribution.returns(strategy))
    assert result.beta == pytest.approx(1.3, abs=1e-6)


def test_too_few_overlapping_sessions_reports_nothing_rather_than_raising():
    result = attribution.regress(pd.Series([0.01, 0.02]), pd.Series([0.01, 0.02]))
    assert np.isnan(result.beta)
    assert not result.decisive


def test_a_flat_benchmark_yields_no_estimate():
    result = attribution.regress(pd.Series([0.01, -0.01, 0.02]), pd.Series([0.0, 0.0, 0.0]))
    assert np.isnan(result.beta)


# ─── Reporting ────────────────────────────────────────────────────────────────


def test_the_table_states_the_verdict_for_a_zero_alpha_curve():
    market = _market(n=1500)
    noise = np.random.default_rng(3).normal(0.0, 0.008, len(market))
    results = [
        attribution.regress(
            pd.Series(market * 1.2 + noise), pd.Series(market), name="ridge", benchmark_name="SPY"
        )
    ]
    text = attribution.format_table(results)
    assert "indistinguishable from zero" in text
    assert "SPY" in text


def test_the_table_states_the_verdict_for_a_real_alpha():
    market = _market(n=2000)
    results = [
        attribution.regress(
            pd.Series(market + 0.002), pd.Series(market), name="ridge", benchmark_name="SPY"
        )
    ]
    assert "not explained by SPY alone" in attribution.format_table(results)


def test_an_empty_attribution_says_so():
    assert "No curves" in attribution.format_table([])


# ─── The window ───────────────────────────────────────────────────────────────


def test_cash_before_the_first_trade_dilutes_beta_toward_zero():
    """Why callers must restrict to the traded window.

    The engine simulates the whole panel and the years before the first
    rebalance are the book sitting in cash. Those sessions regress as beta zero
    and pull the estimate down, by an amount that depends only on how much
    history the backtest was asked to load -- so an unrestricted attribution
    would report a different market exposure for the same strategy depending on
    `--start`.
    """
    market = _market(n=1000)
    traded = market * 1.3
    with_cash = np.concatenate([np.zeros(1000), traded])
    market_full = np.concatenate([market, market])

    honest = attribution.regress(pd.Series(traded), pd.Series(market))
    diluted = attribution.regress(pd.Series(with_cash), pd.Series(market_full))

    assert honest.beta == pytest.approx(1.3, abs=1e-6)
    assert diluted.beta == pytest.approx(0.65, abs=0.05)
    assert diluted.beta < honest.beta / 1.5
