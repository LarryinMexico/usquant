"""Does the factor library predict better over longer horizons?

The one specification axis this project has never varied. Every measurement so
far grades factors against a one-month forward sector-relative return, because
that is what the strategy trades. Whether the same factors say anything about
three, six or twelve months ahead is a separate question and has not been
asked.

It is worth asking for one reason and one reason only: published factor premia
are generally slower than monthly, so a library that is dead at one month is
not automatically dead at twelve. It is worth being suspicious of for a
different reason: longer horizons overlap, and overlapping observations inflate
significance mechanically. Both are handled below -- the first by measuring,
the second by `ic.ic_table`'s overlap correction.

Nothing here changes the strategy. `config/strategy.yaml` continues to define
what is traded, and a horizon only moves there if the evidence says so; this
module builds alternative labels to measure against, which is a diagnostic, not
a parameter change.
"""

from __future__ import annotations

import dataclasses

import pandas as pd

from usquant.config import LabelConfig
from usquant.labels import build as build_labels
from usquant.research import ic as ic_mod


def labels_at(
    close_adj: pd.DataFrame,
    dates: pd.DatetimeIndex,
    base: LabelConfig,
    horizon: int,
    *,
    sectors: pd.Series | None = None,
) -> pd.Series:
    """Labels at an alternative horizon, built by the one label function.

    Goes through `usquant.labels.build` rather than computing returns here, so
    a sweep and a backtest cannot end up grading against differently
    constructed targets -- the failure that let the previous project validate
    something nobody traded.
    """
    return build_labels(
        close_adj,
        dates,
        dataclasses.replace(base, horizon_months=horizon),
        sectors=sectors,
    )


def sweep(
    X: pd.DataFrame,
    close_adj: pd.DataFrame,
    dates: pd.DatetimeIndex,
    base: LabelConfig,
    horizons: list[int],
    *,
    sectors: pd.Series | None = None,
    alpha: float = 0.05,
) -> tuple[pd.DataFrame, dict[int, pd.DataFrame]]:
    """Measure the whole library at each horizon.

    The factor panel does not depend on the horizon -- only the label does --
    so this is cheap: one label rebuild and one IC pass per horizon.

    Returns:
        A summary row per horizon, and the full IC table for each.

    The threshold in the summary corrects for every test the sweep runs, not
    for the twenty in one horizon. Asking the same question of four horizons is
    eighty tests, and pretending otherwise is how a library with no signal
    produces a winner.
    """
    n_tests = len(X.columns) * len(horizons)
    threshold = ic_mod.bonferroni_t(n_tests, alpha) if n_tests else float("nan")

    rows: list[dict] = []
    tables: dict[int, pd.DataFrame] = {}

    for horizon in horizons:
        y = labels_at(close_adj, dates, base, horizon, sectors=sectors)
        aligned = X.loc[X.index.intersection(y.index)]
        if aligned.empty:
            continue

        control = ic_mod.controls(aligned, y)
        table = ic_mod.ic_table(aligned, y, overlap=horizon)
        split = ic_mod.split_half(aligned, y)
        tables[horizon] = table

        strongest = table.iloc[0] if not table.empty else None
        rows.append(
            {
                "horizon_months": horizon,
                "n_dates": int(table["n_dates"].max()) if not table.empty else 0,
                "n_effective": float(table["n_effective"].max()) if not table.empty else 0.0,
                "oracle_ic": control.oracle_ic,
                "strongest_factor": strongest["factor"] if strongest is not None else "",
                "strongest_t": float(strongest["t_stat"])
                if strongest is not None
                else float("nan"),
                "strongest_t_raw": float(strongest["t_raw"])
                if strongest is not None
                else float("nan"),
                "n_clearing": int((table["t_stat"].abs() > threshold).sum()),
                "sign_kept": split.n_kept,
                "sign_total": split.n_total,
                "expected_if_noise": split.expected_if_noise,
                "ir_correlation": split.ir_correlation,
            }
        )

    summary = pd.DataFrame(rows)
    summary.attrs["threshold"] = threshold
    summary.attrs["n_tests"] = n_tests
    return summary, tables


def format_summary(summary: pd.DataFrame) -> str:
    """The sweep as text, with the correction stated beside the verdicts."""
    if summary.empty:
        return "  (no horizon produced a usable panel)"

    threshold = summary.attrs.get("threshold", float("nan"))
    n_tests = summary.attrs.get("n_tests", 0)

    lines = [
        f"  {'horizon':>8} {'dates':>6} {'n_eff':>7} {'strongest factor':<22} "
        f"{'t':>6} {'t_raw':>7} {'clears':>7} {'sign kept':>10} {'expected':>9}",
    ]
    for row in summary.itertuples():
        lines.append(
            f"  {row.horizon_months:>6}m  {row.n_dates:>6} {row.n_effective:>7.1f} "
            f"{row.strongest_factor:<22} {row.strongest_t:>6.2f} {row.strongest_t_raw:>7.2f} "
            f"{row.n_clearing:>7} {row.sign_kept:>6}/{row.sign_total:<3} "
            f"{row.expected_if_noise:>9.1f}"
        )
    lines.append("")
    lines.append(
        f"  Bonferroni threshold for {n_tests} tests (every factor at every horizon): "
        f"|t| > {threshold:.2f}"
    )
    lines.append(
        "  t is corrected for overlapping labels; t_raw is what an uncorrected "
        "reading would\n  have shown, and the gap between them widens with the horizon."
    )
    return "\n".join(lines)
