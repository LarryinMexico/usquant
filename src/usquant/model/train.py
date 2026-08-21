"""Fitting the model, fold by fold.

Two estimators, and the comparison between them is not optional. A gradient
boosting machine that cannot beat ridge regression on the same features is not
finding structure; it is fitting noise with more parameters, and shipping it
would mean carrying the complexity for nothing. The linear baseline runs every
time so that comparison is always available rather than something to get around
to.

Every fold does its own factor selection, on its own training rows. Nothing in
this module ever sees a test window before predicting on it: the split
boundaries come from `usquant.model.splits`, which purges the label horizon
between fit, validation and test, and the selection reads only the fit rows.

Predictions are cross-sectional scores, not return forecasts. They order names
within a date and are not calibrated to anything -- which is why portfolio
construction weights them near equally rather than in proportion.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import numpy as np
import pandas as pd

from usquant.config import StrategyConfig
from usquant.model import selection
from usquant.model.splits import Fold

ModelKind = Literal["lightgbm", "ridge"]


class TrainingError(RuntimeError):
    """Raised when a model cannot be fitted from the data given."""


class Estimator(Protocol):
    def fit(self, X: pd.DataFrame, y: pd.Series, **kwargs: Any) -> Any: ...
    def predict(self, X: pd.DataFrame) -> np.ndarray: ...


@dataclass(frozen=True, slots=True)
class FoldResult:
    """What one fold produced, including enough to audit the decision."""

    index: int
    fold: Fold
    factors: list[str]
    predictions: pd.Series
    n_fit: int
    n_val: int
    kind: ModelKind

    def __str__(self) -> str:
        return (
            f"fold {self.index:>2}  {self.fold}  "
            f"{self.n_fit:>6,} fit / {self.n_val:>5,} val  "
            f"{len(self.factors)} factors"
        )


@dataclass
class WalkForwardResult:
    predictions: pd.Series
    folds: list[FoldResult] = field(default_factory=list)
    kind: ModelKind = "lightgbm"

    @property
    def selections(self) -> dict[pd.Timestamp, list[str]]:
        return {f.fold.test_start: f.factors for f in self.folds}

    def factor_stability(self) -> pd.DataFrame:
        return selection.stability(self.selections)


# ─── Estimators ───────────────────────────────────────────────────────────────


def _lightgbm(config: StrategyConfig):
    try:
        import lightgbm as lgb
    except ImportError as exc:  # pragma: no cover - declared dependency
        raise TrainingError("lightgbm is not installed; run `uv sync --all-extras`") from exc

    # Shallow and heavily regularised on purpose. The signal in a monthly
    # cross-section is faint, the sample is wide but short, and a deep tree
    # will happily memorise a few hundred cross-sections.
    return lgb.LGBMRegressor(
        n_estimators=500,
        learning_rate=0.02,
        max_depth=3,
        num_leaves=8,
        min_child_samples=50,
        subsample=0.7,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_alpha=0.5,
        reg_lambda=5.0,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )


def _ridge():
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    # Features arrive standardised per date, but a fold pools many dates, so
    # scale again over the pooled sample before penalising coefficients.
    return Pipeline(
        [
            ("scale", StandardScaler()),
            ("model", Ridge(alpha=1.0, random_state=42)),
        ]
    )


def build_estimator(kind: ModelKind, config: StrategyConfig):
    if kind == "lightgbm":
        return _lightgbm(config)
    if kind == "ridge":
        return _ridge()
    raise TrainingError(f"unknown model kind {kind!r}; use 'lightgbm' or 'ridge'")


# ─── Fitting ──────────────────────────────────────────────────────────────────


def fit_fold(
    features: pd.DataFrame,
    labels: pd.Series,
    fold: Fold,
    config: StrategyConfig,
    *,
    index: int = 0,
    kind: ModelKind = "lightgbm",
    min_rows: int = 200,
) -> FoldResult | None:
    """Train on one fold and predict its test window.

    Returns None when the fold has too little data to fit, which is a normal
    condition at the start of a sample rather than an error.
    """
    dates = features.index.get_level_values(0)

    fit_rows = _slice(features, labels, dates, fold.fit_start, fold.fit_end)
    val_rows = _slice(features, labels, dates, fold.val_start, fold.val_end)
    test_mask = (dates >= fold.test_start) & (dates < fold.test_end)

    if len(fit_rows[0]) < min_rows or not test_mask.any():
        return None

    X_fit, y_fit = fit_rows
    X_val, y_val = val_rows

    # Selection sees the fit rows only. Not validation, which tunes stopping,
    # and certainly not test.
    chosen = selection.select(X_fit, y_fit, config.model.n_factors)
    if not chosen:
        return None

    estimator = build_estimator(kind, config)
    _fit(estimator, kind, X_fit[chosen], y_fit, X_val[chosen] if len(X_val) else None, y_val)

    X_test = features.loc[test_mask, chosen]
    if X_test.empty:
        return None

    raw = estimator.predict(_impute_for(kind, X_test))
    predictions = pd.Series(raw, index=X_test.index, name="score")

    return FoldResult(
        index=index,
        fold=fold,
        factors=chosen,
        predictions=predictions,
        n_fit=len(X_fit),
        n_val=len(X_val),
        kind=kind,
    )


def _slice(features, labels, dates, start, end):
    mask = (dates >= start) & (dates < end)
    X = features.loc[mask]
    y = labels.reindex(X.index)
    keep = y.notna()
    return X.loc[keep], y.loc[keep]


def _impute_for(kind: ModelKind, X: pd.DataFrame) -> pd.DataFrame:
    """LightGBM reads missing values natively; ridge cannot.

    Filling with zero is defensible only because features are standardised per
    date, so zero is that date's cross-sectional average. It is still an
    invented observation, which is part of why the linear model is a baseline
    rather than a candidate.
    """
    return X if kind == "lightgbm" else X.fillna(0.0)


def _fit(estimator, kind: ModelKind, X_fit, y_fit, X_val, y_val) -> None:
    if kind == "lightgbm" and X_val is not None and len(X_val) > 50:
        import lightgbm as lgb

        estimator.fit(
            X_fit,
            y_fit,
            eval_X=X_val,
            eval_y=y_val,
            eval_metric="l2",
            callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)],
        )
        return
    estimator.fit(_impute_for(kind, X_fit), y_fit)


def walk_forward(
    features: pd.DataFrame,
    labels: pd.Series,
    folds: list[Fold],
    config: StrategyConfig,
    *,
    kind: ModelKind = "lightgbm",
) -> WalkForwardResult:
    """Fit every fold and stitch the out-of-sample predictions together.

    Test windows tile without overlapping, so the result is one continuous
    out-of-sample series -- every score in it was produced by a model that had
    not seen the date it is scoring.
    """
    results: list[FoldResult] = []
    for i, fold in enumerate(folds):
        outcome = fit_fold(features, labels, fold, config, index=i, kind=kind)
        if outcome is not None:
            results.append(outcome)

    if not results:
        return WalkForwardResult(predictions=pd.Series(dtype=float), folds=[], kind=kind)

    stitched = pd.concat([r.predictions for r in results]).sort_index()
    return WalkForwardResult(predictions=stitched, folds=results, kind=kind)


# ─── Comparison ───────────────────────────────────────────────────────────────


def compare_to_baseline(
    features: pd.DataFrame,
    labels: pd.Series,
    folds: list[Fold],
    config: StrategyConfig,
) -> pd.DataFrame:
    """Run both estimators over the same folds and score them the same way.

    The number that decides whether the machine learning earns its place. If
    the boosted model's out-of-sample information ratio does not clearly exceed
    ridge on identical features and identical folds, the honest conclusion is
    that the extra machinery is fitting noise.
    """
    from usquant.features.pipeline import information_coefficient, information_ratio

    rows = []
    for kind in ("ridge", "lightgbm"):
        result = walk_forward(features, labels, folds, config, kind=kind)
        if result.predictions.empty:
            rows.append({"model": kind, "ic_mean": np.nan, "ic_ir": np.nan, "n_dates": 0})
            continue

        scores = result.predictions.unstack(level=-1)
        realised = labels.reindex(result.predictions.index).unstack(level=-1)
        ic = information_coefficient(scores, realised)
        rows.append(
            {
                "model": kind,
                "ic_mean": float(ic.mean()) if len(ic) else np.nan,
                "ic_ir": information_ratio(ic),
                "n_dates": len(ic),
            }
        )

    return pd.DataFrame(rows)
