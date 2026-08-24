"""How much does this backtest move when nothing real changes?

Every comparison this project will ever make -- a new factor, a new model, a
different horizon, paid data -- is a difference between two backtest numbers.
That difference is only meaningful if it is larger than the number moves on its
own. Nobody had measured how much it moves on its own.

The prompt for this was concrete. Adding three insider factors, each with an
information coefficient indistinguishable from zero, changed the strategy's
CAGR by a full percentage point. Nothing about the strategy improved: with
`n_factors` chosen from a larger pool, fold-internal selection simply picked a
different twelve in some folds. A backtest that moves a point on candidates
which predict nothing cannot resolve an improvement of half a point, and
reporting one would be reporting noise.

So: run the same strategy repeatedly, perturbed only in ways that carry no
information, and look at the spread. Two perturbations, because they probe
different things:

- **Noise factors joining the selection pool.** Reproduces the mechanism
  observed above. Measures how much of the result rests on which factors
  happen to win a fold's ranking.
- **Nothing at all**, the unperturbed run, as the anchor.

What comes out is a minimum detectable effect: the size an improvement has to
exceed before it is worth a second look. It is a floor, not a ceiling -- other
noise sources (the sample itself, the choice of window) are not perturbed here
and can only widen it.

The baseline in this module answers the neighbouring question. `train.py`
already refuses to believe a boosted model that cannot beat ridge. The rung
below ridge is not fitting anything at all: select the same factors in the same
fold-internal way, then average their z-scores. If the fitted model cannot beat
that, the fitting earns nothing, and the honest description of the strategy is
a factor tilt with extra steps.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from usquant.backtest import engine, metrics
from usquant.config import Config
from usquant.model import selection, train

NOISE_PREFIX = "__noise_"


@dataclass(frozen=True, slots=True)
class RunStats:
    """What one backtest produced, reduced to the numbers a comparison uses."""

    label: str
    cagr: float
    volatility: float
    sharpe: float
    max_drawdown: float

    @classmethod
    def of(cls, label: str, equity: pd.Series) -> RunStats:
        stats = metrics.performance(equity, equity.iloc[0] if len(equity) else None)
        return cls(
            label=label,
            cagr=stats.cagr,
            volatility=stats.volatility,
            sharpe=stats.sharpe,
            max_drawdown=stats.max_drawdown,
        )


def add_noise_factors(X: pd.DataFrame, k: int, seed: int) -> pd.DataFrame:
    """Append `k` columns of pure noise, drawn once from a seeded generator.

    Standard normal, which is the scale the real factors arrive on after
    cross-sectional standardisation. A noise column that is obviously
    mis-scaled would be rejected by fold selection for the wrong reason, and
    the point is for it to compete on equal terms.
    """
    if k < 1:
        return X
    rng = np.random.default_rng(seed)
    noise = pd.DataFrame(
        rng.standard_normal((len(X), k)),
        index=X.index,
        columns=[f"{NOISE_PREFIX}{i}" for i in range(k)],
    )
    return pd.concat([X, noise], axis=1)


def equal_weight_scores(
    X: pd.DataFrame,
    y: pd.Series,
    folds: list,
    config: Config,
) -> pd.Series:
    """Score names by averaging the z-scores of the fold's selected factors.

    The baseline that fits nothing. Factor selection is identical to the
    model's -- `model.selection.select` on the fold's training window, never
    outside it -- so the only difference from ridge is that the coefficients
    are all equal instead of estimated. Any gap between them is what the
    fitting bought.

    Sign is applied here, and only here, from the training window's own IC.
    That is not the sign-flipping mistake recorded in CLAUDE.md: that one chose
    directions using the whole sample including the test period. This reads the
    training fold and nothing else, which is the same information the model
    gets when it learns a coefficient's sign.
    """
    strategy = config.strategy
    dates = X.index.get_level_values(0)
    pieces: list[pd.Series] = []

    for fold in folds:
        # `train._slice` rather than a reimplementation: the baseline has to
        # see exactly the rows the model saw -- same half-open boundaries, same
        # dropping of rows with no label -- or the comparison measures the
        # slicing difference instead of the fitting.
        X_fit, y_fit = train._slice(X, y, dates, fold.fit_start, fold.fit_end)
        test_mask = (dates >= fold.test_start) & (dates < fold.test_end)
        if X_fit.empty or not test_mask.any():
            continue

        # Selection reads the fit rows only. Not validation, not test.
        chosen = selection.select(X_fit, y_fit, strategy.model.n_factors)
        if not chosen:
            continue

        scored = {s.name: s for s in selection.score_factors(X_fit[chosen], y_fit)}
        signs = {
            name: (1.0 if (scored[name].ic_mean or 0.0) >= 0 else -1.0)
            for name in chosen
            if name in scored and not np.isnan(scored[name].ic_mean)
        }
        if not signs:
            continue

        block = X.loc[test_mask, list(signs)].mul(pd.Series(signs), axis=1)
        pieces.append(block.mean(axis=1, skipna=True))

    if not pieces:
        return pd.Series(dtype=float)
    return pd.concat(pieces).sort_index()


def backtest_scores(
    scores: pd.Series,
    *,
    panels,
    members: dict,
    config: Config,
    initial_capital: float,
) -> pd.Series | None:
    """Turn a score series into an equity curve, through the shared path.

    Uses `pipeline.weights_from_scores` and `backtest.engine.run`, so a
    baseline and a model are compared on identical portfolio rules. Returns the
    equity curve trimmed to the traded window, since the panel begins years
    before the first rebalance and annualising the dead time deflates every
    figure -- see RESEARCH_LOG section 3.
    """
    from usquant import pipeline

    if scores.empty:
        return None

    weights = pipeline.weights_from_scores(
        scores.unstack(level=-1), members, config, panels.sectors
    )
    if weights.empty:
        return None

    result = engine.run(
        weights,
        panels.close_adj,
        config.strategy,
        initial_capital=initial_capital,
        dollar_volume=panels.dollar_volume,
        raw_prices=panels.close,
    )
    traded = result.equity.loc[result.equity.index >= weights.index.min()]
    return traded if len(traded) > 1 else None


def replicate(
    X: pd.DataFrame,
    y: pd.Series,
    folds: list,
    config: Config,
    *,
    panels,
    members: dict,
    label: str,
    kind: str = "ridge",
    initial_capital: float = 100_000.0,
) -> RunStats | None:
    """One end-to-end run: train, allocate, simulate, reduce to statistics."""
    outcome = train.walk_forward(X, y, folds, config.strategy, kind=kind)
    if outcome.predictions.empty:
        return None
    equity = backtest_scores(
        outcome.predictions,
        panels=panels,
        members=members,
        config=config,
        initial_capital=initial_capital,
    )
    return None if equity is None else RunStats.of(label, equity)


@dataclass
class NoiseFloor:
    """The spread of a strategy that did not change."""

    runs: list[RunStats]

    @property
    def frame(self) -> pd.DataFrame:
        return pd.DataFrame([asdict(r) for r in self.runs])

    def spread(self, column: str = "cagr") -> dict:
        values = self.frame[column].dropna()
        if len(values) < 2:
            return {}
        return {
            "mean": float(values.mean()),
            "sd": float(values.std(ddof=1)),
            "min": float(values.min()),
            "max": float(values.max()),
            "range": float(values.max() - values.min()),
            # Two standard deviations, the conventional "worth a second look"
            # bar. An improvement smaller than this is inside the range the
            # backtest produces from candidates that predict nothing.
            "minimum_detectable": float(2 * values.std(ddof=1)),
        }

    def summarise(self) -> str:
        lines = ["Noise floor: identical strategy, information-free perturbations"]
        for column, unit in (("cagr", "%"), ("sharpe", ""), ("volatility", "%")):
            s = self.spread(column)
            if not s:
                continue
            scale = 100 if unit == "%" else 1
            lines.append(
                f"  {column:<11} mean {s['mean'] * scale:6.2f}{unit}  "
                f"sd {s['sd'] * scale:5.2f}  "
                f"range {s['min'] * scale:6.2f} to {s['max'] * scale:6.2f}  "
                f"minimum detectable {s['minimum_detectable'] * scale:5.2f}{unit}"
            )
        lines.append("")
        lines.append(
            "  Nothing about the strategy differs between these runs. A change "
            "smaller than\n  the minimum detectable figure is not evidence of "
            "anything."
        )
        return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class PairedComparison:
    """Two methods run under identical perturbations, compared pair by pair.

    Comparing one run of A against one run of B is the wrong test when both
    move on their own: the difference of two noisy estimates is noisier than
    either, by a factor of root two, so a gap that clears one method's spread
    can still be nothing. Worse, it throws away the fact that both runs saw the
    same perturbation -- and that shared component is exactly what a paired
    comparison can cancel.

    So each perturbation is run through both methods and the difference is
    taken within the pair. What is tested is whether the mean of those
    differences is distinguishable from zero, not whether two single numbers
    happen to differ.
    """

    label_a: str
    label_b: str
    differences: list[float]

    @property
    def mean(self) -> float:
        return float(np.mean(self.differences)) if self.differences else float("nan")

    @property
    def standard_error(self) -> float:
        n = len(self.differences)
        if n < 2:
            return float("nan")
        return float(np.std(self.differences, ddof=1) / np.sqrt(n))

    @property
    def t_stat(self) -> float:
        se = self.standard_error
        return float("nan") if not se else self.mean / se

    @property
    def decisive(self) -> bool:
        """Two standard errors, the same bar every other claim here has to clear."""
        t = self.t_stat
        return bool(abs(t) > 2) if not np.isnan(t) else False

    def summarise(self, unit: str = "%") -> str:
        scale = 100 if unit == "%" else 1
        verdict = (
            f"{self.label_a} is ahead by more than the pairing can explain"
            if self.decisive
            else f"indistinguishable -- {self.label_a} earns nothing measurable"
        )
        return "\n".join(
            [
                f"{self.label_a} minus {self.label_b}, paired across {len(self.differences)} "
                f"perturbations:",
                f"  mean difference   {self.mean * scale:+6.2f}{unit}",
                f"  standard error    {self.standard_error * scale:6.2f}{unit}",
                f"  t                 {self.t_stat:6.2f}   (needs |t| > 2)",
                f"  verdict           {verdict}",
            ]
        )
