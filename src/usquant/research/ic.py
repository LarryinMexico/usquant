"""Information coefficients, and the tests that decide whether to believe them.

This is the harness that established the project's central negative result,
rebuilt as code rather than left in a notebook. Three pieces, in the order they
have to be read:

1. **Controls.** An oracle factor -- the label itself -- must score an IC of
   1.0, and pure noise must score about zero. Both are computed on every run
   and both raise if they miss. A factor panel that is mis-standardised, or a
   label that is misaligned by one date, produces plausible-looking ICs for
   every factor at once; nothing downstream can tell that apart from a
   discovery. The controls can, and they cost a second.

2. **The IC table**, with a Bonferroni threshold printed beside it. Testing
   seventeen factors at t > 2 means expecting roughly one to clear by chance,
   so a single significant factor in a library that size is the null
   hypothesis, not a finding. Reporting the corrected threshold next to the
   uncorrected t-statistics is the difference between a table that informs and
   one that flatters.

   What the controls do not cover, since a green light is easy to over-read:
   the oracle is the label fed back in, so it moves with the label. Shift every
   label forward by a month and the oracle still scores 1.0. The controls prove
   the alignment machinery and the IC computation work; that the label means
   what it should is established by `usquant.labels` and by the no-lookahead
   sweep over the registry, not here.

3. **The split-half test**, which is what actually settles it. Full-sample IC
   measures how well a factor described a period. Whether the sign persists
   into an unseen half measures whether it will describe the next one. A
   library where fewer factors keep their sign than coin flips would produce
   has no signal, whatever its ICs look like.

All three read the whole sample by design. That is legitimate here and only
here: this package answers "is there anything to find", never "what should the
model be given". Fold-internal selection lives in `usquant.model.selection` and
must stay there.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
import pandas as pd

from usquant.model.selection import score_factors

# The oracle is the label itself, so a correct pipeline returns a rank
# correlation of exactly 1. Anything below this means factors and labels are
# not lined up and every other number on the page is meaningless.
ORACLE_MIN_IC = 0.99

# Independent noise should score zero. It will not score exactly zero on a
# finite sample; over a hundred-odd cross-sections of a few hundred names the
# standard error of the mean IC is around 0.005, so this is a wide margin
# chosen to catch a broken pipeline, not to test a hypothesis.
NOISE_MAX_IC = 0.05

ORACLE = "__oracle__"
NOISE = "__noise__"


class ControlError(AssertionError):
    """Raised when the measurement itself fails its own sanity checks."""


def _table(scores, overlap: int = 1) -> pd.DataFrame:
    """Score objects to a frame, with the t-statistic worked out.

    On `overlap`, which decides whether a longer horizon is a finding or an
    artefact. A twelve-month forward return sampled monthly shares eleven
    months with the next observation, so consecutive ICs are not independent
    draws and the usual standard error is too small by roughly the square root
    of the overlap. Left uncorrected, every horizon beyond one month looks more
    significant than the month before it purely because the observations repeat
    themselves -- a result that would be entirely mechanical and entirely
    convincing.

    The correction is the crude and conservative one: an effective sample size
    of `n / overlap`, which deflates t by `sqrt(overlap)`. A Newey-West estimate
    would be less blunt, but this errs toward disbelief, which is the safe
    direction for a question this project has already answered wrongly once.

    `t_stat` carries the corrected value, so anything judging significance uses
    it by default. `t_raw` is kept beside it, because a correction that cannot
    be inspected is indistinguishable from a fudge.
    """
    rows = []
    for score in scores:
        n = score.n_dates
        # t on the mean of n per-date ICs. Treating each cross-section as one
        # observation is the standard construction and is conservative: it
        # makes no claim that names within a date are independent.
        raw = score.ic_mean / (score.ic_std / np.sqrt(n)) if n > 1 and score.ic_std else np.nan
        rows.append(
            {
                "factor": score.name,
                "ic_mean": score.ic_mean,
                "ic_std": score.ic_std,
                "icir": score.information_ratio,
                "t_stat": raw / np.sqrt(overlap),
                "t_raw": raw,
                "overlap": overlap,
                "n_dates": n,
                "n_effective": n / overlap,
            }
        )
    frame = pd.DataFrame(
        rows,
        columns=[
            "factor",
            "ic_mean",
            "ic_std",
            "icir",
            "t_stat",
            "t_raw",
            "overlap",
            "n_dates",
            "n_effective",
        ],
    )
    return frame.sort_values("t_stat", key=lambda s: s.abs(), ascending=False, na_position="last")


def ic_table(
    features: pd.DataFrame, labels: pd.Series, *, overlap: int = 1, **kwargs
) -> pd.DataFrame:
    """Full-sample IC, ICIR and t for every factor, strongest first.

    Args:
        features: Long frame indexed by (date, ticker), one column per factor.
        labels: Forward returns on the same index.
        overlap: How many sampling periods a single label spans. One for a
            one-month forward return sampled monthly; three for a three-month
            return sampled monthly. See `_table`.
        **kwargs: Passed to `model.selection.score_factors` -- `min_names`,
            `min_dates`.

    Returns:
        One row per factor, sorted by absolute t-statistic.
    """
    return _table(score_factors(features, labels, **kwargs), overlap).reset_index(drop=True)


def bonferroni_t(n_tests: int, alpha: float = 0.05) -> float:
    """Two-sided t threshold correcting for `n_tests` simultaneous tests.

    Normal approximation, which is close enough at the hundred-plus
    cross-sections these estimates are built from and avoids depending on the
    modelling extras for a number that gets printed.
    """
    if n_tests < 1:
        raise ValueError("n_tests must be positive")
    return float(NormalDist().inv_cdf(1.0 - alpha / (2.0 * n_tests)))


@dataclass(frozen=True, slots=True)
class ControlResult:
    """What the oracle and noise factors scored."""

    oracle_ic: float
    noise_ic: float
    n_dates: int

    @property
    def ok(self) -> bool:
        return (
            not np.isnan(self.oracle_ic)
            and self.oracle_ic >= ORACLE_MIN_IC
            and abs(self.noise_ic) <= NOISE_MAX_IC
        )

    def check(self) -> None:
        """Raise unless the plumbing demonstrably works."""
        if np.isnan(self.oracle_ic):
            raise ControlError(
                "the oracle control produced no IC at all: features and labels share no "
                "usable cross-section. Nothing measured on this panel means anything."
            )
        if self.oracle_ic < ORACLE_MIN_IC:
            raise ControlError(
                f"the oracle control scored IC {self.oracle_ic:.4f}, below {ORACLE_MIN_IC}. "
                f"The label was fed back in as a factor and should score 1.0 exactly; that it "
                f"does not means features and labels are misaligned, so every factor IC on "
                f"this panel is measuring the wrong pairing."
            )
        if abs(self.noise_ic) > NOISE_MAX_IC:
            raise ControlError(
                f"the noise control scored IC {self.noise_ic:.4f}, above {NOISE_MAX_IC} in "
                f"magnitude. Independent random numbers should score zero; that they do not "
                f"means the measurement manufactures correlation, and any factor result on "
                f"this panel is that artefact rather than a finding."
            )

    def summary(self) -> str:
        verdict = "ok" if self.ok else "FAILED"
        return (
            f"Controls ({verdict}): oracle IC {self.oracle_ic:.4f} (expect 1.0000), "
            f"noise IC {self.noise_ic:+.4f} (expect ~0), over {self.n_dates} cross-sections"
        )


def controls(features: pd.DataFrame, labels: pd.Series, *, seed: int = 0, **kwargs):
    """Score an oracle factor and a noise factor through the same code path.

    The oracle is the label itself and must return 1.0. The noise is drawn once
    from a seeded generator so a control failure is reproducible rather than
    something that goes away on a rerun.

    `seed` is exposed because a fixed seed can, in principle, reproduce the
    very numbers the caller's panel was built from -- in which case the "noise"
    column is the signal and the control fails. That is the control working,
    not a false alarm, but it is confusing to meet without warning. It cannot
    happen on real market data.

    Returns:
        A `ControlResult`. Call `.check()` to turn a failure into an exception.
    """
    if features.empty or labels.empty:
        return ControlResult(oracle_ic=float("nan"), noise_ic=float("nan"), n_dates=0)

    rng = np.random.default_rng(seed)
    probe = pd.DataFrame(
        {
            ORACLE: labels.reindex(features.index),
            NOISE: rng.standard_normal(len(features)),
        },
        index=features.index,
    )

    scored = {s.name: s for s in score_factors(probe, labels, **kwargs)}
    oracle, noise = scored.get(ORACLE), scored.get(NOISE)
    return ControlResult(
        oracle_ic=oracle.ic_mean if oracle else float("nan"),
        noise_ic=noise.ic_mean if noise else float("nan"),
        n_dates=oracle.n_dates if oracle else 0,
    )


@dataclass(frozen=True, slots=True)
class SplitHalfResult:
    """Whether each factor's direction survived into an unseen half."""

    factors: pd.DataFrame
    cut: pd.Timestamp
    ir_correlation: float

    @property
    def n_total(self) -> int:
        """Factors with a usable information ratio in both halves."""
        return int(self.factors["sign_kept"].notna().sum())

    @property
    def n_kept(self) -> int:
        return int(self.factors["sign_kept"].sum())

    @property
    def expected_if_noise(self) -> float:
        """A factor with no signal keeps its sign half the time."""
        return self.n_total / 2.0

    def summary(self) -> str:
        return "\n".join(
            [
                f"Split-half at {self.cut:%Y-%m}:",
                f"  factors keeping their sign   {self.n_kept} of {self.n_total}",
                f"  expected if all noise        {self.expected_if_noise:.1f}",
                f"  correlation of first-half IR to second-half IR   {self.ir_correlation:+.2f}",
            ]
        )


def split_half(features: pd.DataFrame, labels: pd.Series, **kwargs) -> SplitHalfResult:
    """Measure every factor twice, on either side of the sample's midpoint.

    The question is not whether a factor worked, but whether the half that
    worked tells you anything about the half you have not seen. A library whose
    signs persist no better than coin flips is describing the past.

    The cut is the median rebalance date, so both halves carry the same number
    of cross-sections regardless of how the panel is distributed in time.
    """
    if features.empty or labels.empty:
        return SplitHalfResult(
            factors=pd.DataFrame(columns=["factor", "first_ir", "second_ir", "sign_kept"]),
            cut=pd.NaT,
            ir_correlation=float("nan"),
        )

    dates = features.index.get_level_values(0).unique().sort_values()
    cut = dates[len(dates) // 2]

    first = _table(
        score_factors(features.loc[features.index.get_level_values(0) < cut], labels, **kwargs)
    ).set_index("factor")
    second = _table(
        score_factors(features.loc[features.index.get_level_values(0) >= cut], labels, **kwargs)
    ).set_index("factor")

    frame = pd.DataFrame(
        {
            "first_ir": first["icir"],
            "second_ir": second["icir"],
            "first_ic": first["ic_mean"],
            "second_ic": second["ic_mean"],
        }
    )
    # Persistence is judged on the sign of mean IC, not of the information
    # ratio. The two always agree where both exist, but the ratio divides by
    # the standard deviation of the per-date ICs and is therefore undefined for
    # a factor whose IC barely varies -- which is the strong, consistent case,
    # exactly the one that must not be silently dropped.
    both = frame["first_ic"].notna() & frame["second_ic"].notna()
    # NA rather than False where a half could not be estimated: a factor we
    # could not measure is not a factor that failed, and counting it as one
    # would understate persistence.
    frame["sign_kept"] = pd.Series(
        np.sign(frame["first_ic"]) == np.sign(frame["second_ic"]), index=frame.index
    ).where(both)

    # The IR correlation is a separate, weaker question -- does the strength
    # ranking carry over -- and is computed only where both ratios exist.
    ranked = frame.loc[frame["first_ir"].notna() & frame["second_ir"].notna()]
    correlation = (
        float(ranked["first_ir"].corr(ranked["second_ir"])) if len(ranked) > 2 else float("nan")
    )

    return SplitHalfResult(
        factors=frame.reset_index().rename(columns={"index": "factor"}),
        cut=pd.Timestamp(cut),
        ir_correlation=correlation,
    )


def format_ic_table(table: pd.DataFrame, *, threshold: float | None = None) -> str:
    """The IC table as text, with significance judged against the correction."""
    if table.empty:
        return "  (no factors scored)"

    cut = bonferroni_t(len(table)) if threshold is None else threshold
    lines = [
        f"  {'factor':<26} {'IC mean':>9} {'ICIR':>7} {'t':>7} {'n':>5}  clears Bonferroni",
    ]
    for row in table.itertuples():
        clears = "" if pd.isna(row.t_stat) else ("yes" if abs(row.t_stat) > cut else "no")
        lines.append(
            f"  {row.factor:<26} {row.ic_mean:>9.4f} {row.icir:>7.2f} "
            f"{row.t_stat:>7.1f} {row.n_dates:>5}  {clears:>17}"
        )
    survivors = int((table["t_stat"].abs() > cut).sum())
    lines.append("")
    lines.append(
        f"  Bonferroni threshold for {len(table)} tests: |t| > {cut:.2f}. "
        f"{survivors} factor(s) clear it."
    )
    return "\n".join(lines)
