"""Tests for the configuration layer.

These import the real module. The previous project's tests re-implemented the
logic they claimed to test, so the implementation and the test drifted apart
and the suite stayed green while the shipped code was broken. Every test here
exercises ``usquant.config`` itself.
"""

from __future__ import annotations

import dataclasses

import pytest
import yaml

from usquant import config as cfg

# ─── Real config files load and validate ──────────────────────────────────────


def test_repository_config_loads():
    """The committed config must be valid. This is the guard against someone
    editing the YAML into an inconsistent state."""
    loaded = cfg.load()
    assert loaded.strategy.portfolio.n_holdings > 0
    assert loaded.universe.min_price > 0


def test_config_is_immutable():
    """Frozen config means the backtest and the executor cannot be handed
    different values at runtime."""
    loaded = cfg.load()
    with pytest.raises(dataclasses.FrozenInstanceError):
        loaded.strategy.portfolio.n_holdings = 5  # type: ignore[misc]


def test_execution_lag_is_at_least_one_session():
    """Signals are computed from the close; same-session fills are impossible.
    The old live trader executed at the close it had just observed."""
    assert cfg.load().strategy.rebalance.execution_lag_days >= 1


# ─── Validation rejects the specific mistakes the old project shipped ─────────


def _strategy_dict(**overrides) -> dict:
    """A minimal valid strategy config, with overrides applied per section."""
    base = {
        "rebalance": {"frequency": "monthly", "execution_lag_days": 1},
        "portfolio": {
            "n_holdings": 40,
            "weight_temperature": 5.0,
            "inertia_keep_rank": 60,
            "invest_ratio": 0.98,
            "min_position_weight": 0.005,
        },
        "risk": {
            "max_weight_per_name": 0.05,
            "max_weight_per_sector": 0.30,
            "max_turnover_per_rebalance": 0.60,
        },
        "costs": {
            "commission_per_share": 0.0,
            "sec_fee_rate": 0.0000278,
            "finra_taf_per_share": 0.000166,
            "finra_taf_cap": 8.30,
            "half_spread_bps": {"mega": 1.0, "large": 2.0, "mid": 5.0, "small": 15.0},
            "liquidity_tier_dollar_volume": {
                "mega": 500_000_000,
                "large": 50_000_000,
                "mid": 5_000_000,
            },
            "impact_bps_per_pct_adv": 10.0,
        },
        "model": {
            "train_months": 60,
            "purge_months": 1,
            "embargo_months": 1,
            "test_months": 3,
            "validation_fraction": 0.2,
            "n_factors": 12,
        },
        "labels": {"horizon_months": 1, "baseline": "sector_median"},
        "reporting": {"benchmarks": ["SPY", "RSP", "IWB"]},
    }
    for section, values in overrides.items():
        base[section] = {**base[section], **values}
    return base


def _load_from(tmp_path, data: dict):
    path = tmp_path / "strategy.yaml"
    path.write_text(yaml.safe_dump(data))
    return cfg.load_strategy(path)


def test_baseline_fixture_is_valid(tmp_path):
    """Guard the fixture itself: if this fails, the negative tests below prove
    nothing because they might be failing for the wrong reason."""
    assert _load_from(tmp_path, _strategy_dict()).portfolio.n_holdings == 40


def test_rejects_unreachable_per_name_weight_cap(tmp_path):
    """The old project set an 8% cap on a 5-name book. 5 x 8% = 40% < 100%, so
    the cap was mathematically unsatisfiable; the code silently returned equal
    weights instead, and every document claimed the cap was active."""
    data = _strategy_dict(portfolio={"n_holdings": 5, "inertia_keep_rank": 10})
    with pytest.raises(cfg.ConfigError, match="unreachable"):
        _load_from(tmp_path, data)


def test_rejects_zero_purge(tmp_path):
    """Without a purge gap the last training label looks forward into the test
    window."""
    with pytest.raises(cfg.ConfigError, match="purge"):
        _load_from(tmp_path, _strategy_dict(model={"purge_months": 0}))


def test_rejects_label_horizon_exceeding_purge(tmp_path):
    """A 3-month label with a 1-month purge leaks two months of the test window
    into training. This is subtle and worth failing loudly on."""
    data = _strategy_dict(labels={"horizon_months": 3}, model={"purge_months": 1})
    with pytest.raises(cfg.ConfigError, match="purge"):
        _load_from(tmp_path, data)


def test_rejects_same_session_execution(tmp_path):
    with pytest.raises(cfg.ConfigError, match="same-session"):
        _load_from(tmp_path, _strategy_dict(rebalance={"execution_lag_days": 0}))


def test_rejects_inertia_rank_below_holdings(tmp_path):
    """An inertia rank tighter than the book size evicts held names instantly,
    which is the opposite of what the parameter is for."""
    data = _strategy_dict(portfolio={"n_holdings": 40, "inertia_keep_rank": 20})
    with pytest.raises(cfg.ConfigError, match="inertia_keep_rank"):
        _load_from(tmp_path, data)


def test_rejects_missing_section(tmp_path):
    data = _strategy_dict()
    del data["risk"]
    with pytest.raises(cfg.ConfigError, match="missing required key"):
        _load_from(tmp_path, data)


def test_rejects_missing_cost_tier(tmp_path):
    data = _strategy_dict()
    del data["costs"]["half_spread_bps"]["small"]
    with pytest.raises(cfg.ConfigError, match="half_spread_bps"):
        _load_from(tmp_path, data)


def test_rejects_invalid_label_baseline(tmp_path):
    with pytest.raises(cfg.ConfigError, match="baseline"):
        _load_from(tmp_path, _strategy_dict(labels={"baseline": "spy"}))


def test_missing_file_is_a_config_error(tmp_path):
    with pytest.raises(cfg.ConfigError, match="not found"):
        cfg.load_strategy(tmp_path / "does_not_exist.yaml")


# ─── Benchmarks ───────────────────────────────────────────────────────────────


def test_rejects_empty_benchmarks(tmp_path):
    """A result compared against nothing is not a result. The previous project
    reported a CAGR with no benchmark on the same page for months."""
    with pytest.raises(cfg.ConfigError, match="benchmarks"):
        _load_from(tmp_path, _strategy_dict(reporting={"benchmarks": []}))


def test_rejects_duplicate_benchmarks(tmp_path):
    with pytest.raises(cfg.ConfigError, match="duplicates"):
        _load_from(tmp_path, _strategy_dict(reporting={"benchmarks": ["SPY", "SPY"]}))


def test_benchmarks_load_as_a_tuple(tmp_path):
    """Immutable, so a report cannot quietly append a flattering comparison."""
    loaded = _load_from(tmp_path, _strategy_dict())
    assert loaded.reporting.benchmarks == ("SPY", "RSP", "IWB")
