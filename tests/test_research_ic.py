"""Tests for the factor measurement harness.

The harness exists to say whether a factor has predictive content. The risk it
carries is that it says yes when the answer is that the panel is broken: a
label misaligned by one date, or a factor panel standardised against the wrong
axis, produces plausible ICs for everything at once and nothing downstream can
tell that apart from a discovery.

So the tests here are mostly about the controls, and about whether they would
actually catch the failure they exist for. A control that cannot fail is
decoration.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from usquant.research import ic

DATES = pd.date_range("2015-01-31", periods=60, freq="ME")
TICKERS = [f"T{i:02d}" for i in range(50)]
INDEX = pd.MultiIndex.from_product([DATES, TICKERS], names=["date", "ticker"])


def panel(seed: int = 12345) -> tuple[pd.DataFrame, pd.Series]:
    """A panel with one genuinely predictive factor and two dead ones.

    The seed deliberately differs from `ic.controls`' default. Sharing it
    makes the control's noise draw reproduce this function's signal draw
    exactly, and the control then fails -- correctly, since the column is not
    noise. That behaviour is pinned below rather than left to be rediscovered.
    """
    rng = np.random.default_rng(seed)
    n = len(INDEX)
    signal = rng.standard_normal(n)
    noise = rng.standard_normal(n)

    labels = pd.Series(0.6 * signal + 0.8 * rng.standard_normal(n), index=INDEX, name="label")
    features = pd.DataFrame(
        {
            "real": signal,
            "dead": noise,
            "also_dead": rng.standard_normal(n),
        },
        index=INDEX,
    )
    return features, labels


# ─── Controls ─────────────────────────────────────────────────────────────────


def test_the_oracle_scores_exactly_one():
    """The label fed back in as a factor is a perfect predictor of itself. Any
    other answer means features and labels are not lined up."""
    features, labels = panel()
    result = ic.controls(features, labels)
    assert result.oracle_ic == pytest.approx(1.0, abs=1e-9)


def test_noise_scores_about_zero():
    features, labels = panel()
    result = ic.controls(features, labels)
    assert abs(result.noise_ic) < ic.NOISE_MAX_IC


def test_healthy_controls_pass_and_say_so():
    features, labels = panel()
    result = ic.controls(features, labels)
    assert result.ok
    result.check()
    assert "ok" in result.summary()


def test_the_controls_catch_features_and_labels_that_do_not_meet():
    """Guard the guard. If the factor panel and the labels share no rows, the
    join is empty and every factor scores NaN -- which reads as "no signal
    found", the same answer a genuinely dead library gives. The control has to
    distinguish "measured, nothing there" from "never measured"."""
    features, labels = panel()
    stranger = labels.copy()
    stranger.index = pd.MultiIndex.from_arrays(
        [
            labels.index.get_level_values(0),
            labels.index.get_level_values(1) + "_OTHER",
        ],
        names=["date", "ticker"],
    )

    result = ic.controls(features, stranger)
    assert not result.ok
    with pytest.raises(ic.ControlError, match="no IC at all"):
        result.check()


def test_the_oracle_does_not_certify_that_the_label_is_the_right_label():
    """A limitation worth pinning down rather than discovering later.

    The oracle is the label fed back in, so it moves with the label. Shift the
    labels a month forward -- a real and serious defect -- and the oracle still
    scores 1.0, because the factor and the thing it is scored against were
    shifted together. What the control proves is that the alignment machinery
    and the IC computation work, not that the label means what it should.

    Label correctness is established elsewhere: by the forward-return
    construction in `usquant.labels` and by the no-lookahead sweep over the
    factor registry. This test exists so nobody reads a green control as
    covering it.
    """
    features, labels = panel()
    shifted = labels.copy()
    shifted.index = pd.MultiIndex.from_arrays(
        [
            labels.index.get_level_values(0).map(
                dict(zip(DATES, [*DATES[1:], DATES[-1] + pd.offsets.MonthEnd()], strict=True))
            ),
            labels.index.get_level_values(1),
        ],
        names=["date", "ticker"],
    )

    result = ic.controls(features, shifted)
    assert result.ok, "the oracle cannot see a time-shifted label, by construction"


def test_an_empty_panel_reports_no_controls_rather_than_passing():
    """A panel with nothing in it must not read as a clean bill of health."""
    result = ic.controls(pd.DataFrame(), pd.Series(dtype=float))
    assert not result.ok
    with pytest.raises(ic.ControlError, match="no IC at all"):
        result.check()


# ─── The IC table ─────────────────────────────────────────────────────────────


def test_the_predictive_factor_outranks_the_dead_ones():
    features, labels = panel()
    table = ic.ic_table(features, labels)
    assert table.iloc[0]["factor"] == "real"
    assert table.iloc[0]["ic_mean"] > 0.2
    assert abs(table.iloc[-1]["ic_mean"]) < 0.05


def test_the_table_is_sorted_by_absolute_t_so_a_negative_factor_is_not_buried():
    """A factor that reliably points down is as informative as one that points
    up. Sorting on the signed value would sink it to the bottom of the page."""
    features, labels = panel()
    features = features.assign(inverted=-features["real"])
    table = ic.ic_table(features, labels).set_index("factor")
    assert abs(table.loc["inverted", "t_stat"]) == pytest.approx(
        abs(table.loc["real", "t_stat"]), rel=0.01
    )
    assert table.index[0] in {"real", "inverted"}


def test_bonferroni_threshold_rises_with_the_number_of_tests():
    """Testing seventeen factors at t > 2 expects roughly one to clear by
    chance. The correction is what stops that being read as a finding."""
    assert ic.bonferroni_t(1) == pytest.approx(1.96, abs=0.01)
    assert ic.bonferroni_t(17) > 2.8
    assert ic.bonferroni_t(20) > ic.bonferroni_t(17)


def test_the_formatted_table_states_how_many_clear_the_correction():
    features, labels = panel()
    text = ic.format_ic_table(ic.ic_table(features, labels))
    assert "Bonferroni threshold" in text
    assert "clear it" in text


# ─── The split-half test ──────────────────────────────────────────────────────


def test_a_genuinely_predictive_factor_keeps_its_sign():
    features, labels = panel()
    result = ic.split_half(features, labels)
    row = result.factors.set_index("factor").loc["real"]
    assert bool(row["sign_kept"])
    assert row["first_ic"] > 0 and row["second_ic"] > 0


def test_expected_persistence_under_noise_is_half():
    features, labels = panel()
    result = ic.split_half(features, labels)
    assert result.expected_if_noise == result.n_total / 2


def test_a_factor_that_only_worked_in_one_half_is_caught():
    """The case the whole test exists for: strong full-sample IC, no
    persistence. Reading only the IC table, this factor looks like the best one
    on the page."""
    features, labels = panel()
    dates = features.index.get_level_values(0)
    cut = DATES[len(DATES) // 2]
    regime = pd.Series(
        np.where(dates < cut, labels.to_numpy(), -labels.to_numpy()), index=features.index
    )
    features = features.assign(regime=regime)

    table = ic.ic_table(features, labels).set_index("factor")
    assert abs(table.loc["regime", "ic_mean"]) < 0.05  # cancels out over the full sample

    result = ic.split_half(features, labels).factors.set_index("factor")
    assert result.loc["regime", "first_ic"] > 0.9
    assert result.loc["regime", "second_ic"] < -0.9
    assert not bool(result.loc["regime", "sign_kept"])


def test_a_factor_measurable_in_only_one_half_is_not_counted_as_failing():
    """Unmeasurable is not the same as unpersistent. Counting it as a failure
    would understate persistence and make a dead library look deader."""
    features, labels = panel()
    dates = features.index.get_level_values(0)
    cut = DATES[len(DATES) // 2]
    features = features.assign(
        late=pd.Series(np.where(dates >= cut, features["real"], np.nan), index=features.index)
    )

    result = ic.split_half(features, labels)
    row = result.factors.set_index("factor").loc["late"]
    assert pd.isna(row["sign_kept"])
    assert result.n_total == 3  # real, dead, also_dead -- not late


def test_the_summary_reports_kept_against_the_noise_expectation():
    features, labels = panel()
    text = ic.split_half(features, labels).summary()
    assert "keeping their sign" in text
    assert "expected if all noise" in text


def test_an_empty_panel_splits_into_nothing_rather_than_erroring():
    result = ic.split_half(pd.DataFrame(), pd.Series(dtype=float))
    assert result.n_total == 0


def test_the_controls_catch_a_noise_column_that_is_not_noise():
    """Guard the guard, second way. If the control's own random draw happens to
    reproduce the data it is being checked against -- same generator, same seed,
    same first draw -- then the column labelled noise is the signal, and the
    control has to say so rather than certify the panel."""
    features, labels = panel(seed=0)
    result = ic.controls(features, labels, seed=0)
    assert not result.ok
    with pytest.raises(ic.ControlError, match="manufactures correlation"):
        result.check()
