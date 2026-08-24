"""Tests for the noise-floor measurement and the no-fitting baseline.

The measurement exists because a backtest that moves on its own cannot resolve
an improvement smaller than that movement. Its own correctness therefore has to
be checked in two directions: the perturbations must genuinely carry no
information, and the baseline must see exactly the information the model sees,
or the comparison measures the difference in plumbing rather than in method.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from usquant.research import noise

DATES = pd.date_range("2015-01-31", periods=48, freq="ME")
TICKERS = [f"T{i:02d}" for i in range(30)]
INDEX = pd.MultiIndex.from_product([DATES, TICKERS], names=["date", "ticker"])


def panel(seed: int = 7) -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(seed)
    n = len(INDEX)
    signal = rng.standard_normal(n)
    y = pd.Series(0.5 * signal + rng.standard_normal(n), index=INDEX, name="label")
    X = pd.DataFrame(
        {"real": signal, "dead": rng.standard_normal(n), "also_dead": rng.standard_normal(n)},
        index=INDEX,
    )
    return X, y


# ─── The perturbation must carry no information ───────────────────────────────


def test_noise_columns_are_uncorrelated_with_the_label():
    X, y = panel()
    perturbed = noise.add_noise_factors(X, 3, seed=1)
    added = [c for c in perturbed.columns if c.startswith(noise.NOISE_PREFIX)]
    assert len(added) == 3
    for column in added:
        assert abs(perturbed[column].corr(y)) < 0.1, "a 'noise' column that predicts is not noise"


def test_noise_columns_do_not_disturb_the_real_ones():
    X, _ = panel()
    perturbed = noise.add_noise_factors(X, 2, seed=1)
    pd.testing.assert_frame_equal(perturbed[X.columns], X)


def test_each_replicate_draws_different_noise():
    """Twelve replicates of the same draw would report a spread of zero and
    certify any improvement as significant."""
    X, _ = panel()
    a = noise.add_noise_factors(X, 2, seed=1)
    b = noise.add_noise_factors(X, 2, seed=2)
    assert not np.allclose(a[f"{noise.NOISE_PREFIX}0"], b[f"{noise.NOISE_PREFIX}0"])


def test_the_same_seed_reproduces_a_replicate():
    X, _ = panel()
    a = noise.add_noise_factors(X, 2, seed=5)
    b = noise.add_noise_factors(X, 2, seed=5)
    pd.testing.assert_frame_equal(a, b)


def test_asking_for_no_noise_changes_nothing():
    X, _ = panel()
    pd.testing.assert_frame_equal(noise.add_noise_factors(X, 0, seed=1), X)


# ─── The spread ───────────────────────────────────────────────────────────────


def stats(values: list[float]) -> noise.NoiseFloor:
    return noise.NoiseFloor(
        [noise.RunStats(f"r{i}", v, 0.2, v * 4, -0.3) for i, v in enumerate(values)]
    )


def test_minimum_detectable_effect_is_two_standard_deviations():
    floor = stats([0.10, 0.12, 0.14, 0.16])
    spread = floor.spread("cagr")
    assert spread["minimum_detectable"] == pytest.approx(2 * spread["sd"])


def test_a_single_run_reports_no_spread_rather_than_zero():
    """Zero would certify every future difference as real."""
    assert noise.NoiseFloor([noise.RunStats("r0", 0.1, 0.2, 0.5, -0.3)]).spread("cagr") == {}


def test_the_summary_states_that_nothing_differed():
    text = stats([0.10, 0.12, 0.14]).summarise()
    assert "Nothing about the strategy differs" in text
    assert "minimum detectable" in text


# ─── The baseline sees what the model sees ────────────────────────────────────


class Fold:
    def __init__(self, fit, test):
        self.fit_start, self.fit_end = fit
        self.test_start, self.test_end = test
        self.val_start = self.val_end = self.fit_end


def test_the_baseline_scores_only_test_rows():
    """Scoring a training row would leak the fit window into the equity curve."""
    X, y = panel()
    from usquant import config as cfg

    fold = Fold((DATES[0], DATES[30]), (DATES[30], DATES[36]))
    scores = noise.equal_weight_scores(X, y, [fold], cfg.load())

    scored_dates = scores.index.get_level_values(0).unique()
    assert scored_dates.min() >= DATES[30]
    assert scored_dates.max() < DATES[36]


def test_the_baseline_never_reads_the_test_window_to_choose_or_sign_factors():
    """The mutation that matters. Corrupting the test rows must not change a
    single score in the fit-derived selection -- if it does, the baseline is
    choosing or signing factors on the future, which is the exact defect the
    previous project shipped."""
    X, y = panel()
    from usquant import config as cfg

    fold = Fold((DATES[0], DATES[30]), (DATES[30], DATES[36]))
    clean = noise.equal_weight_scores(X, y, [fold], cfg.load())

    # Destroy the labels in the test window only.
    dirty_y = y.copy()
    dates = dirty_y.index.get_level_values(0)
    dirty_y.loc[dates >= DATES[30]] *= -50

    dirty = noise.equal_weight_scores(X, dirty_y, [fold], cfg.load())
    pd.testing.assert_series_equal(clean, dirty)


def test_a_factor_pointing_down_is_signed_not_discarded():
    """A reliably negative factor carries as much information as a positive
    one. Averaging raw z-scores without signing would cancel them out."""
    X, y = panel()
    from usquant import config as cfg

    flipped = X.assign(real=-X["real"])
    fold = Fold((DATES[0], DATES[30]), (DATES[30], DATES[36]))

    a = noise.equal_weight_scores(X, y, [fold], cfg.load())
    b = noise.equal_weight_scores(flipped, y, [fold], cfg.load())
    # Same information, so the rankings must agree.
    assert a.corr(b) > 0.9


def test_no_usable_fold_yields_no_scores_rather_than_an_error():
    X, y = panel()
    from usquant import config as cfg

    fold = Fold((DATES[0], DATES[1]), (DATES[46], DATES[47]))
    assert noise.equal_weight_scores(X, y, [fold], cfg.load()).empty


# ─── Comparing two methods that both move on their own ────────────────────────


def test_a_paired_comparison_needs_a_consistent_difference_not_a_large_one():
    """The reason pairing exists. Both methods move a lot under perturbation,
    but if one is consistently ahead by the same small amount, that is real --
    while a large difference that flips sign is not."""
    consistent = noise.PairedComparison("a", "b", [0.011, 0.009, 0.010, 0.012, 0.008])
    erratic = noise.PairedComparison("a", "b", [0.09, -0.07, 0.08, -0.06, 0.05])

    assert consistent.decisive, "a small but reliable edge must register"
    assert not erratic.decisive, "a big but sign-flipping difference must not"
    assert abs(erratic.mean) > abs(consistent.mean)


def test_the_verdict_says_nothing_measurable_when_it_is_not_decisive():
    text = noise.PairedComparison("ridge", "composite", [0.05, -0.04, 0.03, -0.05]).summarise()
    assert "earns nothing measurable" in text


def test_a_single_pair_cannot_be_decisive():
    """One difference has no spread to judge it against."""
    assert not noise.PairedComparison("a", "b", [0.5]).decisive


def test_pairing_is_stricter_than_comparing_against_one_spread():
    """The bug this replaced: a gap of 3.6 points was called significant
    against a single distribution's 2sd of 3.2, when the difference of two
    noisy runs is wider than either by root two."""
    differences = [0.036, -0.01, 0.05, -0.02, 0.04, 0.00]
    comparison = noise.PairedComparison("ridge", "composite", differences)
    assert abs(comparison.mean) > 0.0
    assert not comparison.decisive, "a mean that small against that spread is not evidence"
