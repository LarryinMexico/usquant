"""Tests for purged walk-forward splitting.

The property under test is stated once, in
`test_no_training_label_ever_reaches_a_later_window`, and checked exhaustively
against every fold rather than spot-checked. Everything else covers the shape
of the output and the ways a caller can misconfigure it.
"""

from __future__ import annotations

from itertools import pairwise

import pandas as pd
import pytest

from usquant import config as cfg
from usquant.model import splits
from usquant.model.splits import Fold, LeakageError, SplitError


def monthly(start: str = "2000-01-31", periods: int = 240) -> pd.DatetimeIndex:
    """Month-end rebalance dates. 240 months is 20 years."""
    return pd.date_range(start, periods=periods, freq="ME")


def default_folds(**overrides) -> list[Fold]:
    params = {
        "train_months": 60,
        "purge_months": 1,
        "embargo_months": 1,
        "test_months": 3,
        "validation_fraction": 0.2,
        "label_horizon_months": 1,
    }
    params.update(overrides)
    dates = overrides.pop("dates", monthly())
    return splits.walk_forward(dates, **params)


# ─── The property that matters ────────────────────────────────────────────────


@pytest.mark.parametrize("horizon", [1, 2, 3])
@pytest.mark.parametrize("purge", [1, 2, 3])
def test_no_training_label_ever_reaches_a_later_window(horizon, purge):
    """The core guarantee, across horizon and purge combinations.

    A sample dated t carries a label covering (t, t+horizon]. If that window
    touches the validation or test window, the model has been shown its own
    answer. Checked on every training date in every fold, not sampled.
    """
    if purge < horizon:
        pytest.skip("configuration is rejected outright; covered separately")

    dates = monthly()
    folds = splits.walk_forward(
        dates,
        train_months=60,
        purge_months=purge,
        embargo_months=0,
        test_months=3,
        validation_fraction=0.2,
        label_horizon_months=horizon,
    )
    assert folds, "expected at least one fold from 20 years of monthly dates"

    offset = pd.DateOffset(months=horizon)
    for i, fold in enumerate(folds):
        for date in fold.select(dates, "fit"):
            assert date + offset <= fold.val_start, (
                f"fold {i}: fit sample {date:%Y-%m} has a {horizon}-month label ending "
                f"{date + offset:%Y-%m}, inside the validation window starting "
                f"{fold.val_start:%Y-%m}"
            )
        for date in fold.select(dates, "val"):
            assert date + offset <= fold.test_start, (
                f"fold {i}: validation sample {date:%Y-%m} has a label ending "
                f"{date + offset:%Y-%m}, inside the test window starting "
                f"{fold.test_start:%Y-%m}"
            )


def test_windows_never_overlap():
    dates = monthly()
    for fold in default_folds():
        fit = set(fold.select(dates, "fit"))
        val = set(fold.select(dates, "val"))
        test = set(fold.select(dates, "test"))
        assert not (fit & val)
        assert not (val & test)
        assert not (fit & test)


def test_training_always_precedes_testing():
    for fold in default_folds():
        assert fold.fit_end <= fold.val_start
        assert fold.val_end <= fold.test_start
        assert fold.test_start < fold.test_end


def test_fit_to_val_gap_exists():
    """The gap the old project omitted entirely. Without it, early stopping
    picks its tree count against partly-leaked data."""
    for fold in default_folds(purge_months=1):
        assert fold.val_start > fold.fit_end, (
            "validation begins the instant fitting ends, so the last fit sample's label "
            "covers the start of validation"
        )


def test_embargo_widens_the_val_to_test_gap():
    """The embargo must be a real widening, not a decorative parameter."""
    without = default_folds(embargo_months=0)[0]
    with_embargo = default_folds(embargo_months=3)[0]

    gap_without = (without.test_start - without.val_end).days
    gap_with = (with_embargo.test_start - with_embargo.val_end).days
    assert gap_with > gap_without


# ─── Shape of the output ──────────────────────────────────────────────────────


def test_folds_move_forward_and_do_not_overlap_in_test():
    folds = default_folds()
    for earlier, later in pairwise(folds):
        assert later.test_start >= earlier.test_end
        assert later.fit_start > earlier.fit_start


def test_test_windows_tile_the_period():
    """Consecutive test windows should abut, so no month goes unevaluated."""
    folds = default_folds(test_months=3)
    for earlier, later in pairwise(folds):
        assert later.test_start == earlier.test_end


def test_train_window_is_fit_plus_val():
    dates = monthly()
    fold = default_folds()[0]
    train = set(fold.select(dates, "train"))
    assert train == set(fold.select(dates, "fit")) | set(fold.select(dates, "val"))


def test_validation_fraction_controls_the_split():
    dates = monthly()
    small = default_folds(validation_fraction=0.1)[0]
    large = default_folds(validation_fraction=0.4)[0]

    assert len(large.select(dates, "val")) > len(small.select(dates, "val"))
    assert len(large.select(dates, "fit")) < len(small.select(dates, "fit"))


def test_first_fold_does_not_reach_before_the_available_history():
    """Window boundaries are month starts, so the earliest legitimate fit_start
    is the month containing the first observation -- not the observation date
    itself, which is a month end."""
    dates = monthly()
    first = default_folds()[0]
    assert first.fit_start >= dates[0].to_period("M").start_time
    assert len(first.select(dates, "fit")) > 0


def test_window_boundaries_are_month_starts():
    """Month-start boundaries are what make the offset arithmetic exact. If
    this drifts, adjacent folds stop lining up."""
    for fold in default_folds():
        for boundary in (
            fold.fit_start,
            fold.fit_end,
            fold.val_start,
            fold.val_end,
            fold.test_start,
            fold.test_end,
        ):
            assert boundary.day == 1, f"{boundary} is not a month start"


def test_last_fold_leaves_room_to_observe_its_labels():
    """A test sample needs horizon months of data after it, or its own label
    cannot be measured."""
    dates = monthly()
    last = default_folds(label_horizon_months=1)[-1]
    assert last.test_start + pd.DateOffset(months=1) <= dates[-1]


# ─── Degenerate inputs ────────────────────────────────────────────────────────


def test_short_history_yields_no_folds_rather_than_raising():
    """Two years cannot support a five-year training window. That is a fact
    about the data, not a programming error."""
    assert (
        splits.walk_forward(
            monthly(periods=24),
            train_months=60,
            purge_months=1,
            embargo_months=1,
            test_months=3,
            validation_fraction=0.2,
            label_horizon_months=1,
        )
        == []
    )


def test_empty_dates_yields_no_folds():
    assert (
        splits.walk_forward(
            pd.DatetimeIndex([]),
            train_months=60,
            purge_months=1,
            embargo_months=1,
            test_months=3,
            validation_fraction=0.2,
            label_horizon_months=1,
        )
        == []
    )


def test_unsorted_dates_are_handled():
    ordered = monthly(periods=120)
    shuffled = ordered[::-1]
    assert splits.walk_forward(
        shuffled,
        train_months=36,
        purge_months=1,
        embargo_months=0,
        test_months=3,
        validation_fraction=0.2,
        label_horizon_months=1,
    ) == splits.walk_forward(
        ordered,
        train_months=36,
        purge_months=1,
        embargo_months=0,
        test_months=3,
        validation_fraction=0.2,
        label_horizon_months=1,
    )


# ─── Misconfiguration is rejected ─────────────────────────────────────────────


def test_purge_shorter_than_label_horizon_is_rejected():
    """A three-month label with a one-month purge leaks two months. This is
    the subtle version of the mistake and must fail loudly."""
    with pytest.raises(SplitError, match="shorter than label_horizon"):
        splits.walk_forward(
            monthly(),
            train_months=60,
            purge_months=1,
            embargo_months=0,
            test_months=3,
            validation_fraction=0.2,
            label_horizon_months=3,
        )


def test_validation_fraction_out_of_range_is_rejected():
    with pytest.raises(SplitError, match="validation_fraction"):
        default_folds(validation_fraction=0.0)


def test_validation_fraction_leaving_nothing_to_fit_is_rejected():
    with pytest.raises(SplitError, match="leaves"):
        splits.walk_forward(
            monthly(),
            train_months=2,
            purge_months=1,
            embargo_months=0,
            test_months=3,
            validation_fraction=0.9,
            label_horizon_months=1,
        )


def test_unknown_window_name_is_rejected():
    fold = default_folds()[0]
    with pytest.raises(SplitError, match="unknown window"):
        fold.select(monthly(), "holdout")


# ─── The invariant checker itself ─────────────────────────────────────────────


def test_leakage_checker_catches_a_hand_built_bad_fold():
    """Guard the guard. A fold whose validation starts the month after fitting
    ends leaks a one-month label, and assert_no_leakage must say so."""
    bad = Fold(
        fit_start=pd.Timestamp("2010-01-31"),
        fit_end=pd.Timestamp("2015-01-31"),
        val_start=pd.Timestamp("2015-01-31"),  # no gap
        val_end=pd.Timestamp("2016-01-31"),
        test_start=pd.Timestamp("2016-03-31"),
        test_end=pd.Timestamp("2016-06-30"),
    )
    with pytest.raises(LeakageError, match="Early stopping"):
        splits.assert_no_leakage([bad], label_horizon_months=1)


def test_leakage_checker_accepts_a_properly_purged_fold():
    good = Fold(
        fit_start=pd.Timestamp("2010-01-31"),
        fit_end=pd.Timestamp("2015-01-31"),
        val_start=pd.Timestamp("2015-02-28"),
        val_end=pd.Timestamp("2016-01-31"),
        test_start=pd.Timestamp("2016-02-29"),
        test_end=pd.Timestamp("2016-05-31"),
    )
    splits.assert_no_leakage([good], label_horizon_months=1)


def test_leakage_checker_catches_val_reaching_into_test():
    bad = Fold(
        fit_start=pd.Timestamp("2010-01-31"),
        fit_end=pd.Timestamp("2015-01-31"),
        val_start=pd.Timestamp("2015-02-28"),
        val_end=pd.Timestamp("2016-01-31"),
        test_start=pd.Timestamp("2016-01-31"),  # no gap
        test_end=pd.Timestamp("2016-04-30"),
    )
    with pytest.raises(LeakageError, match="test start"):
        splits.assert_no_leakage([bad], label_horizon_months=1)


# ─── Config integration ───────────────────────────────────────────────────────


def test_from_config_uses_the_repository_configuration():
    """Production code goes through here, so the backtest and any retraining
    job cannot be given different split parameters."""
    folds = splits.from_config(monthly(), cfg.load().strategy)
    assert folds
    splits.assert_no_leakage(folds, label_horizon_months=cfg.load().strategy.labels.horizon_months)


def test_describe_is_readable():
    text = splits.describe(default_folds())
    assert "folds:" in text
    assert splits.describe([]) == "No folds."
