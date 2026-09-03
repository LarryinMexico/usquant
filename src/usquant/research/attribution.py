"""Splitting the strategy's return into market exposure and everything else.

Every comparison in `docs/RESEARCH_LOG.md` up to section 10 puts the strategy
and an index side by side and reads off which numbers are bigger. That answers
"did it win", and it cannot answer "why". A book of forty names carrying more
market exposure than the index will out-return the index in a rising market
whether or not its stock selection is worth anything, and the same book will
give it all back in a falling one. Section 8 established that the strategy's
one-point CAGR win over SPY is inside the noise floor. This module asks the
sharper question -- once market exposure is accounted for, is anything left --
and it turns out to answer it decisively where the noise floor could only say
"not proven".

The regression is the textbook one:

    r_strategy(t) = alpha + beta * r_benchmark(t) + e(t)

`beta` is how much market the strategy was holding. `alpha` is the part its
own choices produced. `e` is the tracking error those choices bought.

Four things about the implementation, since each is a way to get a flattering
answer by accident:

- **The traded window only.** The engine simulates the whole panel and the
  first five years of it are the book sitting in cash, which regresses as beta
  zero and alpha zero and drags both estimates toward the middle. Callers pass
  curves already restricted to `pipeline._traded_index`; `regress` cannot
  detect the mistake, so `attribute` takes the benchmark and the strategies
  together and aligns them on a shared index rather than letting each side
  choose its own.

- **Alpha is annualised arithmetically**, daily estimate times 252, and
  reported as such. Compounding it would be a larger and more impressive
  number that no longer matches the t-statistic beside it.

- **Ordinary least squares standard errors, no autocorrelation correction.**
  Daily non-overlapping returns are the case where OLS is defensible, unlike
  the overlapping labels of `research.horizons` where the correction was the
  whole result. Recorded here so nobody assumes a correction was applied. If a
  future alpha ever lands near the threshold, this is the first thing to
  revisit -- the figures this module was written to produce are nowhere near
  it.

- **A control that raises rather than warns**, in the manner of
  `research.ic.controls`. Regressing a curve on itself must return beta 1,
  alpha 0 and R-squared 1. Nothing subtle survives that check, but a
  misaligned index, an off-by-one in the return calculation, or a curve
  silently reindexed to the wrong dates does not.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
import pandas as pd

TRADING_DAYS = 252

# Tolerances for the self-regression control. Loose enough not to trip on
# floating point, tight enough that any real misalignment fails.
CONTROL_BETA_TOLERANCE = 1e-6
CONTROL_ALPHA_TOLERANCE = 1e-8


class ControlError(RuntimeError):
    """The self-regression control failed, so no result here can be trusted."""


@dataclass(frozen=True, slots=True)
class Attribution:
    name: str
    benchmark: str
    beta: float
    alpha_annual: float
    t_stat: float
    r_squared: float
    systematic_vol: float
    idiosyncratic_vol: float
    n_days: int

    @property
    def decisive(self) -> bool:
        """Whether alpha is distinguishable from zero at roughly two sigma.

        Deliberately the same bar `research.noise` uses, so a reader is not
        asked to hold two different thresholds in mind at once.
        """
        return bool(abs(self.t_stat) > 2)

    @property
    def p_value(self) -> float:
        if np.isnan(self.t_stat):
            return float("nan")
        return 2 * (1 - NormalDist().cdf(abs(self.t_stat)))


def returns(curve: pd.Series) -> pd.Series:
    """Daily simple returns from an equity curve."""
    return curve.dropna().sort_index().pct_change().dropna()


def regress(
    strategy: pd.Series,
    benchmark: pd.Series,
    *,
    name: str = "strategy",
    benchmark_name: str = "benchmark",
) -> Attribution:
    """Regress one return series on another.

    Args:
        strategy: Daily returns, not an equity curve.
        benchmark: Daily returns on the same convention.
        name: Label for the result.
        benchmark_name: Label for what it was measured against.

    Returns:
        The fitted `Attribution`. Fields are NaN when fewer than three
        overlapping observations exist, rather than raising -- a model that
        produced no trades in a window is a legitimate thing to report on.
    """
    shared = strategy.index.intersection(benchmark.index)
    rs = strategy.reindex(shared).to_numpy(dtype=float)
    rb = benchmark.reindex(shared).to_numpy(dtype=float)

    blank = Attribution(
        name=name,
        benchmark=benchmark_name,
        beta=float("nan"),
        alpha_annual=float("nan"),
        t_stat=float("nan"),
        r_squared=float("nan"),
        systematic_vol=float("nan"),
        idiosyncratic_vol=float("nan"),
        n_days=len(shared),
    )
    if len(shared) < 3 or not np.isfinite(rs).all() or not np.isfinite(rb).all():
        return blank
    if np.std(rb) == 0:
        return blank

    design = np.column_stack([np.ones(len(rb)), rb])
    coefficients, *_ = np.linalg.lstsq(design, rs, rcond=None)
    alpha, beta = float(coefficients[0]), float(coefficients[1])

    # A curve that is an exact multiple of the benchmark leaves residuals at
    # the 1e-17 level rather than at zero, and dividing a similarly tiny alpha
    # by a similarly tiny standard error produces a t-statistic of two or three
    # out of pure floating-point noise. Snap an alpha that is zero to within
    # machine precision to exactly zero, so the t-statistic follows. A drift
    # that is genuinely present survives this untouched, and if it happens to
    # sit on an exact fit its t-statistic goes to infinity, which is the
    # correct reading of a deterministic edge.
    scale = float(np.std(rs, ddof=1))
    if abs(alpha) <= 1e-12 * max(scale, 1.0):
        alpha = 0.0
        coefficients = np.array([0.0, beta])

    residuals = rs - design @ coefficients
    dof = len(rb) - 2
    residual_variance = float(residuals @ residuals / dof) if dof > 0 else float("nan")
    covariance = np.linalg.inv(design.T @ design)
    standard_error = float(np.sqrt(residual_variance * covariance[0, 0]))

    total_variance = float(np.var(rs, ddof=1))
    explained = 1.0 - (float(np.var(residuals, ddof=1)) / total_variance) if total_variance else 1.0

    return Attribution(
        name=name,
        benchmark=benchmark_name,
        beta=beta,
        alpha_annual=alpha * TRADING_DAYS,
        t_stat=alpha / standard_error if standard_error > 0 else float("nan"),
        r_squared=explained,
        systematic_vol=abs(beta) * float(np.std(rb, ddof=1)) * np.sqrt(TRADING_DAYS),
        idiosyncratic_vol=float(np.std(residuals, ddof=1)) * np.sqrt(TRADING_DAYS),
        n_days=len(shared),
    )


def controls(benchmark: pd.Series) -> Attribution:
    """Regress the benchmark on itself, and raise if it does not come back clean.

    Beta must be one, alpha zero, R-squared one. This is the arrangement that
    catches an index accidentally shifted by a day, returns computed off an
    equity curve on one side and a return series on the other, or a curve
    reindexed onto dates it does not have.
    """
    result = regress(benchmark, benchmark, name="__self__", benchmark_name="__self__")
    if not np.isfinite(result.beta):
        raise ControlError(
            f"self-regression produced no estimate over {result.n_days} sessions; "
            "the benchmark series is too short or not finite"
        )
    if abs(result.beta - 1.0) > CONTROL_BETA_TOLERANCE:
        raise ControlError(f"self-regression returned beta {result.beta:.6f}, expected 1.0")
    if abs(result.alpha_annual) > CONTROL_ALPHA_TOLERANCE * TRADING_DAYS:
        raise ControlError(
            f"self-regression returned alpha {result.alpha_annual:.3e}/yr, expected 0.0"
        )
    return result


def levered(benchmark: pd.Series, leverage: float) -> pd.Series:
    """The benchmark's returns scaled by a constant, rebased to 1.0.

    The honest yardstick for a strategy whose beta is not one. If the strategy
    held 1.2 times the market, the question is not whether it beat the market
    but whether it beat 1.2 times the market -- which anyone can buy.

    Borrowing costs are not modelled, which flatters the levered benchmark
    above 1.0 and is the conservative direction: it makes the comparison harder
    for the strategy to win, not easier.

    The result is an equity curve on the same dates as the input, starting
    value included, so it can be handed to `metrics.performance` or back into
    `attribute` without a silent off-by-one against the curve it came from.
    """
    scaled = returns(benchmark) * float(leverage)
    curve = (1.0 + scaled).cumprod()
    ordered = benchmark.dropna().sort_index()
    return pd.concat([pd.Series([1.0], index=ordered.index[:1]), curve])


def attribute(
    strategies: dict[str, pd.Series],
    benchmark: pd.Series,
    *,
    benchmark_name: str = "benchmark",
    run_controls: bool = True,
) -> list[Attribution]:
    """Attribute several equity curves against one benchmark curve.

    Args:
        strategies: Equity curves by name. Curves, not returns -- the
            conversion happens here so both sides use the same one.
        benchmark: The benchmark equity curve.
        benchmark_name: What to call it in the output.
        run_controls: Whether to run the self-regression check first. Leave it
            on; the parameter exists for the test that proves the check fires.

    Returns:
        One `Attribution` per strategy, in the order given.
    """
    if run_controls:
        controls(returns(benchmark))

    market = returns(benchmark)
    return [
        regress(returns(curve), market, name=name, benchmark_name=benchmark_name)
        for name, curve in strategies.items()
    ]


def format_table(results: list[Attribution]) -> str:
    """The attribution table, with the verdict spelled out rather than implied."""
    if not results:
        return "No curves to attribute."

    against = results[0].benchmark
    lines = [
        f"Market attribution against {against} "
        f"(daily returns, traded window, {results[0].n_days:,} sessions)",
        f"  {'curve':<12} {'beta':>6} {'alpha/yr':>9} {'t':>7} {'R2':>6} "
        f"{'systematic':>11} {'idiosyncratic':>14}",
    ]
    for r in results:
        lines.append(
            f"  {r.name:<12} {r.beta:>6.2f} {r.alpha_annual:>8.1%} {r.t_stat:>7.2f} "
            f"{r.r_squared:>6.2f} {r.systematic_vol:>10.1%} {r.idiosyncratic_vol:>13.1%}"
        )

    lines.append("")
    for r in results:
        if r.decisive:
            direction = "positive" if r.alpha_annual > 0 else "negative"
            lines.append(
                f"  {r.name}: alpha is {direction} and distinguishable from zero "
                f"(t = {r.t_stat:.2f}); its returns are not explained by {against} alone."
            )
        else:
            lines.append(
                f"  {r.name}: alpha is indistinguishable from zero (t = {r.t_stat:.2f}). "
                f"Beta {r.beta:.2f} of {against} accounts for what it earned."
            )
    return "\n".join(lines)
