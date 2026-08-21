"""Choosing which factors a fold trains on.

Selection reads the training window and nothing else. That is the whole point:
the previous project measured factor quality over the entire sample, test
period included, and then used the result to decide what the model would see.
Every backtest number downstream of that decision was contaminated, and no
amount of purging elsewhere could undo it.

On absolute versus signed information ratios, since the distinction caused real
damage before and is easy to get wrong in either direction:

- Ranking candidates by the **magnitude** of the fold's information ratio is
  correct here, because the model learns direction from the same training data.
  A factor that reliably points down is as useful as one that reliably points
  up, provided the model is allowed to discover which.
- What is not correct is applying the sign as a transform. The old project
  ranked on magnitude and then negated factors by hand using full-sample
  information. The ranking was defensible; the flip was a lookahead, and on a
  tree model it did nothing anyway.

So the sign is computed, recorded, and reported for stability analysis -- never
applied.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True, slots=True)
class FactorScore:
    name: str
    ic_mean: float
    ic_std: float
    n_dates: int

    @property
    def information_ratio(self) -> float:
        """Signed. Positive means the factor ranked winners above losers."""
        if self.n_dates < 2 or self.ic_std == 0 or np.isnan(self.ic_std):
            return float("nan")
        return self.ic_mean / self.ic_std

    @property
    def strength(self) -> float:
        """Magnitude, used for ranking. NaN sorts last."""
        ratio = self.information_ratio
        return 0.0 if np.isnan(ratio) else abs(ratio)


def score_factors(
    features: pd.DataFrame,
    labels: pd.Series,
    *,
    min_names: int = 10,
    min_dates: int = 6,
) -> list[FactorScore]:
    """Rank correlation of each factor against the label, date by date.

    Args:
        features: Long frame indexed by (date, ticker), one column per factor.
            Must contain only training rows -- this function has no way to
            check, and passing more is the exact failure it exists to prevent.
        labels: Long series on the same index.
        min_names: Cross-sections thinner than this are skipped; a rank
            correlation over six names is mostly noise.
        min_dates: Fewer usable dates than this and the information ratio is
            not estimated at all.

    Returns:
        One score per factor, unsorted.
    """
    if features.empty or labels.empty:
        return []

    aligned = features.join(labels.rename("__label__"), how="inner").dropna(subset=["__label__"])
    if aligned.empty:
        return []

    scores: list[FactorScore] = []
    for name in features.columns:
        per_date: list[float] = []
        for _, group in aligned.groupby(level=0, sort=False):
            pair = group[[name, "__label__"]].dropna()
            if len(pair) < min_names:
                continue
            correlation = pair[name].corr(pair["__label__"], method="spearman")
            if not np.isnan(correlation):
                per_date.append(float(correlation))

        series = pd.Series(per_date, dtype=float)
        scores.append(
            FactorScore(
                name=name,
                ic_mean=float(series.mean()) if len(series) else float("nan"),
                ic_std=float(series.std()) if len(series) > 1 else float("nan"),
                n_dates=len(series),
            )
        )

    return [s if s.n_dates >= min_dates else _blank(s) for s in scores]


def _blank(score: FactorScore) -> FactorScore:
    return FactorScore(name=score.name, ic_mean=float("nan"), ic_std=float("nan"), n_dates=0)


def select(
    features: pd.DataFrame,
    labels: pd.Series,
    n_factors: int,
    **kwargs,
) -> list[str]:
    """The `n_factors` strongest factors in this training window.

    Ties break by name so a fold's factor set is reproducible. If fewer factors
    carry any usable signal than were asked for, fewer are returned -- padding
    the list with factors known to be noise would be worse than a smaller
    model.
    """
    scored = score_factors(features, labels, **kwargs)
    usable = [s for s in scored if s.strength > 0]
    usable.sort(key=lambda s: (-s.strength, s.name))
    return [s.name for s in usable[:n_factors]]


def stability(selections: dict[pd.Timestamp, list[str]]) -> pd.DataFrame:
    """How often each factor survived selection across folds.

    A factor chosen in every fold is describing something persistent. One
    chosen in a third of them is describing a regime, and a model leaning on it
    will do well until that regime ends. Worth looking at before believing any
    backtest.
    """
    if not selections:
        return pd.DataFrame(columns=["factor", "folds", "share"])

    total = len(selections)
    counts: dict[str, int] = {}
    for chosen in selections.values():
        for name in chosen:
            counts[name] = counts.get(name, 0) + 1

    frame = pd.DataFrame(
        {"factor": list(counts), "folds": [counts[k] for k in counts]}
    ).sort_values(["folds", "factor"], ascending=[False, True])
    frame["share"] = frame["folds"] / total
    return frame.reset_index(drop=True)
