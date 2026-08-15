"""Purged walk-forward cross-validation.

A sample dated `t` carries a label measuring what happened over `(t, t+h]`.
That label is not knowable at `t`, and if a training sample's label window
reaches into the test window, the model has been shown the answer. The fix is
a gap -- a purge -- between the end of training and the start of testing, at
least as wide as the label horizon.

Three gaps matter, and the previous Taiwan project got the middle one wrong:

    fit  [============]  purge  val [====]  purge+embargo  test [======]

- **fit to val.** The last fit sample's label reaches into the validation
  window. Without a gap, early stopping is tuned against partly-leaked data,
  so the chosen tree count is optimistic. The old project sliced validation
  straight off the end of training with no gap at all.
- **val to test.** The obvious one, and the only one that project had.
- **embargo.** An additional margin on top of the purge. The purge removes
  exact label overlap; the embargo buys room against serial correlation that
  outlives the label horizon -- momentum and volatility persist past one
  month. Set it to zero to disable; it is a real widening of the gap, not a
  decorative parameter.

Everything here is date arithmetic with no data dependency, so it is fully
testable without a single price.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import pandas as pd

from usquant.config import ModelConfig, StrategyConfig


class SplitError(ValueError):
    """Raised when a split configuration cannot produce valid folds."""


class LeakageError(AssertionError):
    """Raised when a fold would show the model data it could not have had.

    This is deliberately an AssertionError: it signals a broken invariant in
    this module, not bad user input.
    """


@dataclass(frozen=True, slots=True)
class Fold:
    """One train/validate/test cycle.

    Boundaries are half-open, `[start, end)`, so adjacent windows never share
    a date.
    """

    fit_start: pd.Timestamp
    fit_end: pd.Timestamp
    val_start: pd.Timestamp
    val_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp

    def select(self, dates: pd.DatetimeIndex, window: str) -> pd.DatetimeIndex:
        """Dates falling in the named window: 'fit', 'val', 'train', or 'test'.

        'train' is fit and val combined, for a final refit once early stopping
        has chosen its hyperparameters.
        """
        bounds = {
            "fit": (self.fit_start, self.fit_end),
            "val": (self.val_start, self.val_end),
            "test": (self.test_start, self.test_end),
        }
        if window == "train":
            in_fit = (dates >= self.fit_start) & (dates < self.fit_end)
            in_val = (dates >= self.val_start) & (dates < self.val_end)
            return dates[in_fit | in_val]
        if window not in bounds:
            raise SplitError(f"unknown window {window!r}; use fit, val, train, or test")
        start, end = bounds[window]
        return dates[(dates >= start) & (dates < end)]

    def __str__(self) -> str:
        return (
            f"fit {self.fit_start:%Y-%m} to {self.fit_end:%Y-%m} | "
            f"val {self.val_start:%Y-%m} to {self.val_end:%Y-%m} | "
            f"test {self.test_start:%Y-%m} to {self.test_end:%Y-%m}"
        )


def walk_forward(
    dates: Sequence[pd.Timestamp] | pd.DatetimeIndex,
    *,
    train_months: int,
    purge_months: int,
    embargo_months: int,
    test_months: int,
    validation_fraction: float,
    label_horizon_months: int,
) -> list[Fold]:
    """Generate folds walking forward through `dates`.

    Args:
        dates: Rebalance dates, in any order; sorted internally.
        train_months: Length of fit plus validation, before gaps.
        purge_months: Gap applied twice -- fit to val, and val to test. Must be
            at least `label_horizon_months` or training labels reach into the
            next window.
        embargo_months: Extra gap between validation and test, on top of the
            purge.
        test_months: Length of each test window, and the step between folds.
        validation_fraction: Share of `train_months` reserved for validation.
        label_horizon_months: How far forward a label looks.

    Returns:
        Folds in chronological order. Empty if `dates` cannot accommodate even
        one fold, which is a legitimate outcome for a short history rather
        than an error.
    """
    if purge_months < label_horizon_months:
        raise SplitError(
            f"purge_months ({purge_months}) is shorter than label_horizon_months "
            f"({label_horizon_months}): a training sample's label would extend past the purge "
            f"and into the next window, which is the leak this module exists to prevent"
        )
    if not 0 < validation_fraction < 1:
        raise SplitError(f"validation_fraction must be in (0, 1), got {validation_fraction}")
    if test_months < 1:
        raise SplitError("test_months must be positive")

    index = pd.DatetimeIndex(sorted(pd.DatetimeIndex(dates).unique()))
    if index.empty:
        return []

    val_months = max(1, round(train_months * validation_fraction))
    fit_months = train_months - val_months
    if fit_months < 1:
        raise SplitError(
            f"validation_fraction {validation_fraction} leaves {fit_months} months to fit on "
            f"out of {train_months}"
        )

    # Boundaries are month starts, and offsets are whole months from a month
    # start, which is exact. Offsetting from a month-END date is not: 31 January
    # plus one month clamps to 28 February, and the day of month degrades
    # further at every step, so a chain of offsets drifts off the calendar and
    # adjacent folds stop lining up. Windows are half-open over month starts, so
    # a 31 January observation falls in [1 January, 1 February) as expected.
    first_month = index[0].to_period("M").start_time
    last_month = index[-1].to_period("M").start_time

    # A test sample needs `label_horizon_months` of data after it for its label
    # to be observable, so folds stop short of the end of history by that much.
    last_usable = last_month - pd.DateOffset(months=label_horizon_months)

    folds: list[Fold] = []
    step = 0
    while True:
        fit_start = first_month + pd.DateOffset(months=step * test_months)
        fit_end = fit_start + pd.DateOffset(months=fit_months)
        val_start = fit_end + pd.DateOffset(months=purge_months)
        val_end = val_start + pd.DateOffset(months=val_months)
        test_start = val_end + pd.DateOffset(months=purge_months + embargo_months)
        test_end = test_start + pd.DateOffset(months=test_months)

        if test_start > last_usable:
            break

        fold = Fold(
            fit_start=fit_start,
            fit_end=fit_end,
            val_start=val_start,
            val_end=val_end,
            test_start=test_start,
            test_end=test_end,
        )

        # Skip folds no data actually populates -- a calendar gap, or a window
        # that falls outside the available history.
        if (
            len(fold.select(index, "fit")) > 0
            and len(fold.select(index, "val")) > 0
            and len(fold.select(index, "test")) > 0
        ):
            folds.append(fold)

        step += 1

    assert_no_leakage(folds, label_horizon_months=label_horizon_months)
    return folds


def from_config(
    dates: Sequence[pd.Timestamp] | pd.DatetimeIndex,
    config: StrategyConfig,
) -> list[Fold]:
    """Generate folds from the project configuration.

    The single entry point production code should use, so the backtest and any
    retraining job cannot be handed different split parameters.
    """
    model: ModelConfig = config.model
    return walk_forward(
        dates,
        train_months=model.train_months,
        purge_months=model.purge_months,
        embargo_months=model.embargo_months,
        test_months=model.test_months,
        validation_fraction=model.validation_fraction,
        label_horizon_months=config.labels.horizon_months,
    )


def assert_no_leakage(folds: Sequence[Fold], *, label_horizon_months: int) -> None:
    """Verify no training label window reaches into a later window.

    Called automatically by `walk_forward`. Exposed so a caller constructing
    folds by hand can check them, and so the property is stated once in code
    rather than restated in every test.

    The check is on the label, not the sample: a sample dated `t` is only safe
    if `t + horizon` lands strictly before the window it must not influence.
    """
    horizon = pd.DateOffset(months=label_horizon_months)

    for i, fold in enumerate(folds):
        # Windows are half-open, so the last fit sample sits just before
        # fit_end and its label ends just before fit_end + horizon. That window
        # is clear of validation exactly when fit_end + horizon <= val_start.
        if fold.fit_end + horizon > fold.val_start:
            raise LeakageError(
                f"fold {i}: a fit sample's {label_horizon_months}-month label reaches "
                f"{fold.fit_end + horizon:%Y-%m-%d}, past the validation start "
                f"{fold.val_start:%Y-%m-%d}. Early stopping would be tuned on leaked data."
            )

        if fold.val_end + horizon > fold.test_start:
            raise LeakageError(
                f"fold {i}: a validation sample's {label_horizon_months}-month label reaches "
                f"{fold.val_end + horizon:%Y-%m-%d}, past the test start "
                f"{fold.test_start:%Y-%m-%d}."
            )

        if not (fold.fit_start < fold.fit_end <= fold.val_start < fold.val_end):
            raise LeakageError(f"fold {i}: fit and validation windows are out of order or overlap")
        if fold.val_end > fold.test_start:
            raise LeakageError(f"fold {i}: validation overlaps test")
        if fold.test_start >= fold.test_end:
            raise LeakageError(f"fold {i}: empty test window")


def describe(folds: Sequence[Fold]) -> str:
    """Human-readable fold listing, for logs and notebooks."""
    if not folds:
        return "No folds."
    lines = [f"{len(folds)} folds:"]
    lines.extend(f"  {i:>2}  {fold}" for i, fold in enumerate(folds))
    return "\n".join(lines)


def iter_windows(folds: Sequence[Fold]) -> Iterator[tuple[int, str, pd.Timestamp, pd.Timestamp]]:
    """Yield `(fold_index, window_name, start, end)` for every window."""
    for i, fold in enumerate(folds):
        yield i, "fit", fold.fit_start, fold.fit_end
        yield i, "val", fold.val_start, fold.val_end
        yield i, "test", fold.test_start, fold.test_end
