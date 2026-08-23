"""Typed, validated access to the YAML configuration.

Design principle 1: single source of truth. Every strategy parameter lives in
``config/strategy.yaml`` and every consumer -- backtest, live executor,
reporting -- reads it through this module. Nothing hardcodes a parameter that
belongs in the YAML.

The dataclasses are frozen so a caller cannot mutate config mid-run and have
the backtest and the executor silently disagree.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

# Repository root, resolved from this file's location: src/usquant/config.py
PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "config"


class ConfigError(ValueError):
    """Raised when configuration is missing, malformed, or internally inconsistent."""


# ─── Strategy ─────────────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class RebalanceConfig:
    frequency: str
    execution_lag_days: int

    def __post_init__(self) -> None:
        if self.frequency not in {"monthly", "weekly"}:
            raise ConfigError(
                f"rebalance.frequency must be monthly or weekly, got {self.frequency!r}"
            )
        if self.execution_lag_days < 1:
            raise ConfigError(
                "rebalance.execution_lag_days must be at least 1: signals are computed from the "
                "close, so same-session execution is not achievable in live trading"
            )


@dataclass(frozen=True, slots=True)
class PortfolioConfig:
    n_holdings: int
    weight_temperature: float
    inertia_keep_rank: int
    invest_ratio: float
    min_position_weight: float

    def __post_init__(self) -> None:
        if self.n_holdings < 1:
            raise ConfigError("portfolio.n_holdings must be positive")
        if self.weight_temperature <= 0:
            raise ConfigError("portfolio.weight_temperature must be positive")
        if self.inertia_keep_rank < self.n_holdings:
            raise ConfigError(
                f"portfolio.inertia_keep_rank ({self.inertia_keep_rank}) must be at least "
                f"n_holdings ({self.n_holdings}), otherwise held names are evicted immediately"
            )
        if not 0 < self.invest_ratio <= 1:
            raise ConfigError("portfolio.invest_ratio must be in (0, 1]")
        if not 0 <= self.min_position_weight < 1 / self.n_holdings:
            raise ConfigError(
                f"portfolio.min_position_weight ({self.min_position_weight}) must sit below the "
                f"equal-weight position of {1 / self.n_holdings:.4f}, or every intended holding "
                f"is dropped as immaterial"
            )


@dataclass(frozen=True, slots=True)
class RiskConfig:
    max_weight_per_name: float
    max_weight_per_sector: float
    max_turnover_per_rebalance: float

    def __post_init__(self) -> None:
        for name in ("max_weight_per_name", "max_weight_per_sector", "max_turnover_per_rebalance"):
            value = getattr(self, name)
            if not 0 < value <= 1:
                raise ConfigError(f"risk.{name} must be in (0, 1], got {value}")
        if self.max_weight_per_name > self.max_weight_per_sector:
            raise ConfigError("risk.max_weight_per_name cannot exceed max_weight_per_sector")


@dataclass(frozen=True, slots=True)
class CostConfig:
    commission_per_share: float
    sec_fee_rate: float
    finra_taf_per_share: float
    finra_taf_cap: float
    half_spread_bps: dict[str, float]
    liquidity_tier_dollar_volume: dict[str, float]
    impact_bps_per_pct_adv: float

    def __post_init__(self) -> None:
        required_tiers = {"mega", "large", "mid", "small"}
        missing = required_tiers - set(self.half_spread_bps)
        if missing:
            raise ConfigError(f"costs.half_spread_bps missing tiers: {sorted(missing)}")
        if any(v < 0 for v in self.half_spread_bps.values()):
            raise ConfigError("costs.half_spread_bps values must be non-negative")

        # `small` is the residual tier, so only the other three take a threshold.
        threshold_tiers = {"mega", "large", "mid"}
        missing = threshold_tiers - set(self.liquidity_tier_dollar_volume)
        if missing:
            raise ConfigError(
                f"costs.liquidity_tier_dollar_volume missing tiers: {sorted(missing)}"
            )
        thresholds = self.liquidity_tier_dollar_volume
        if not thresholds["mega"] > thresholds["large"] > thresholds["mid"] > 0:
            raise ConfigError(
                "costs.liquidity_tier_dollar_volume must decrease strictly from mega to mid; "
                f"got {thresholds}"
            )
        # A wider spread for a more liquid name would invert the model without
        # any error surfacing at the point of use.
        spreads = self.half_spread_bps
        if not spreads["mega"] <= spreads["large"] <= spreads["mid"] <= spreads["small"]:
            raise ConfigError(
                f"costs.half_spread_bps must not decrease as liquidity falls; got {spreads}"
            )

        for name in (
            "sec_fee_rate",
            "finra_taf_per_share",
            "finra_taf_cap",
            "commission_per_share",
            "impact_bps_per_pct_adv",
        ):
            if getattr(self, name) < 0:
                raise ConfigError(f"costs.{name} must be non-negative")


@dataclass(frozen=True, slots=True)
class ModelConfig:
    train_months: int
    purge_months: int
    embargo_months: int
    test_months: int
    validation_fraction: float
    n_factors: int

    def __post_init__(self) -> None:
        if self.train_months < 12:
            raise ConfigError("model.train_months below 12 leaves too few cross-sections to fit")
        if self.purge_months < 1:
            raise ConfigError(
                "model.purge_months must be at least 1: the last training label looks forward "
                "into the test window, which leaks"
            )
        if not 0 < self.validation_fraction < 1:
            raise ConfigError("model.validation_fraction must be in (0, 1)")
        if self.n_factors < 1:
            raise ConfigError("model.n_factors must be positive")


@dataclass(frozen=True, slots=True)
class LabelConfig:
    horizon_months: int
    baseline: str

    def __post_init__(self) -> None:
        if self.baseline not in {"market_median", "sector_median"}:
            raise ConfigError(
                f"labels.baseline must be market_median or sector_median, got {self.baseline!r}"
            )
        if self.horizon_months < 1:
            raise ConfigError("labels.horizon_months must be positive")


@dataclass(frozen=True, slots=True)
class ReportingConfig:
    """What every result is measured against.

    Benchmarks live here rather than in the reporting code because the choice
    of comparison decides whether a strategy looks good. Left to a call site,
    it drifts -- and a backtest quietly rebenchmarked against a weaker index is
    the same class of error as the three divergent strategies the previous
    project shipped.

    These are ordinary tickers. `usquant sync` mirrors them alongside the rest
    so the comparison is drawn from the same price table, on the same
    dividend-adjusted convention, as the strategy itself. The previous
    project's benchmark and equity curve used different conventions and a large
    part of its apparent underperformance was that mismatch.
    """

    benchmarks: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.benchmarks:
            raise ConfigError("reporting.benchmarks must not be empty")
        for ticker in self.benchmarks:
            if not ticker or not ticker.strip():
                raise ConfigError("reporting.benchmarks contains a blank ticker")
        if len(set(self.benchmarks)) != len(self.benchmarks):
            raise ConfigError(f"reporting.benchmarks has duplicates: {self.benchmarks}")


@dataclass(frozen=True, slots=True)
class StrategyConfig:
    rebalance: RebalanceConfig
    portfolio: PortfolioConfig
    risk: RiskConfig
    costs: CostConfig
    model: ModelConfig
    labels: LabelConfig
    reporting: ReportingConfig

    def __post_init__(self) -> None:
        # A concentrated book cannot satisfy a tight per-name cap: with N names
        # the smallest achievable maximum weight is 1/N.
        min_achievable = 1.0 / self.portfolio.n_holdings
        if self.risk.max_weight_per_name < min_achievable:
            raise ConfigError(
                f"risk.max_weight_per_name ({self.risk.max_weight_per_name:.4f}) is unreachable "
                f"with portfolio.n_holdings={self.portfolio.n_holdings}: the cap would require at "
                f"least {int(1 / self.risk.max_weight_per_name) + 1} names. The previous project "
                f"shipped exactly this contradiction and silently disabled the cap instead."
            )
        # The label horizon must not exceed the purge gap, or training labels
        # overlap the test window.
        if self.labels.horizon_months > self.model.purge_months:
            raise ConfigError(
                f"labels.horizon_months ({self.labels.horizon_months}) exceeds "
                f"model.purge_months ({self.model.purge_months}): training labels would extend "
                f"into the test window"
            )


# ─── Universe ─────────────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class UniverseConfig:
    categories: tuple[str, ...]
    exchanges: tuple[str, ...]
    min_price: float
    min_market_cap: float
    min_dollar_volume: float
    dollar_volume_window_days: int
    min_history_days: int
    exclude_if_delisting_within_days: int

    def __post_init__(self) -> None:
        if not self.categories:
            raise ConfigError("universe.categories must not be empty")
        if not self.exchanges:
            raise ConfigError("universe.exchanges must not be empty")
        for name in ("min_price", "min_market_cap", "min_dollar_volume"):
            if getattr(self, name) < 0:
                raise ConfigError(f"universe.{name} must be non-negative")
        if self.dollar_volume_window_days < 1:
            raise ConfigError("universe.dollar_volume_window_days must be positive")


# ─── Loading ──────────────────────────────────────────────────────────────────


@dataclass(frozen=True, slots=True)
class Config:
    strategy: StrategyConfig
    universe: UniverseConfig
    paths: Paths = field(default_factory=lambda: Paths())


@dataclass(frozen=True, slots=True)
class Paths:
    """Filesystem layout. Data and artifacts are gitignored and reproducible."""

    root: Path = PROJECT_ROOT

    @property
    def data(self) -> Path:
        return self.root / "data"

    @property
    def raw(self) -> Path:
        """Parquet mirror of the canonical tables."""
        return self.data / "raw"

    @property
    def db(self) -> Path:
        """DuckDB catalogue over the parquet mirror."""
        return self.data / "usquant.duckdb"

    @property
    def artifacts(self) -> Path:
        """Models, predictions, weights, reports."""
        return self.root / "artifacts"


def _require(mapping: dict[str, Any], key: str, where: str) -> Any:
    if key not in mapping:
        raise ConfigError(f"missing required key {where}.{key}")
    return mapping[key]


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigError(f"config file not found: {path}")
    with path.open() as fh:
        loaded = yaml.safe_load(fh)
    if not isinstance(loaded, dict):
        raise ConfigError(f"config file {path} must contain a mapping at the top level")
    return loaded


def load_strategy(path: Path | None = None) -> StrategyConfig:
    raw = _read_yaml(path or CONFIG_DIR / "strategy.yaml")
    return StrategyConfig(
        rebalance=RebalanceConfig(**_require(raw, "rebalance", "strategy")),
        portfolio=PortfolioConfig(**_require(raw, "portfolio", "strategy")),
        risk=RiskConfig(**_require(raw, "risk", "strategy")),
        costs=CostConfig(**_require(raw, "costs", "strategy")),
        model=ModelConfig(**_require(raw, "model", "strategy")),
        labels=LabelConfig(**_require(raw, "labels", "strategy")),
        reporting=ReportingConfig(
            benchmarks=tuple(_require(raw, "reporting", "strategy")["benchmarks"])
        ),
    )


def load_universe(path: Path | None = None) -> UniverseConfig:
    raw = _read_yaml(path or CONFIG_DIR / "universe.yaml")
    section = _require(raw, "universe", "universe")
    return UniverseConfig(
        categories=tuple(section["categories"]),
        exchanges=tuple(section["exchanges"]),
        min_price=float(section["min_price"]),
        min_market_cap=float(section["min_market_cap"]),
        min_dollar_volume=float(section["min_dollar_volume"]),
        dollar_volume_window_days=int(section["dollar_volume_window_days"]),
        min_history_days=int(section["min_history_days"]),
        exclude_if_delisting_within_days=int(section["exclude_if_delisting_within_days"]),
    )


def load(strategy_path: Path | None = None, universe_path: Path | None = None) -> Config:
    """Load and validate the full configuration."""
    return Config(
        strategy=load_strategy(strategy_path),
        universe=load_universe(universe_path),
    )
