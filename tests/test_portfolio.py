"""Tests for position limits and portfolio construction.

Several of these encode specific defects the previous project shipped, named in
their docstrings. Those are regression tests against a rebuild going wrong the
same way twice, not hypotheticals.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from usquant import config as cfg
from usquant.portfolio import construct, risk
from usquant.portfolio.construct import ConstructionError
from usquant.portfolio.risk import RiskLimitError


def weights(**kwargs) -> pd.Series:
    return pd.Series(kwargs, dtype=float)


def strategy(**changes):
    """The repository config, with overrides on nested sections.

    Every section is replaced in one call. Applying them one at a time builds
    an intermediate config that validation rightly rejects -- shrinking the
    book before widening the per-name cap is exactly the contradiction the
    config layer exists to catch.
    """
    base = cfg.load().strategy
    sections = {
        name: dataclasses.replace(getattr(base, name), **values) for name, values in changes.items()
    }
    return dataclasses.replace(base, **sections)


# ─── Per-name cap ─────────────────────────────────────────────────────────────


def test_cap_holds_after_redistribution():
    """The defect. Clipping once and renormalising pushes the freed weight onto
    other names, which can lift them above the cap in turn. The old project did
    exactly that and its cap silently did not hold."""
    raw = weights(A=0.50, B=0.30, C=0.10, D=0.05, E=0.05)
    capped = risk.cap_weights(raw, 0.25)

    assert (capped <= 0.25 + 1e-9).all(), f"cap breached after redistribution: {capped.to_dict()}"
    assert capped.sum() == pytest.approx(raw.sum())


def test_cap_preserves_the_total():
    raw = weights(A=0.6, B=0.2, C=0.2)
    assert risk.cap_weights(raw, 0.4).sum() == pytest.approx(1.0)


def test_cap_leaves_compliant_weights_untouched():
    raw = weights(A=0.2, B=0.2, C=0.2, D=0.2, E=0.2)
    pd.testing.assert_series_equal(risk.cap_weights(raw, 0.25), raw)


def test_unreachable_cap_raises_rather_than_silently_equal_weighting():
    """An 8% cap on a five-name book cannot hold: the flattest possible split
    is 20% each. The old code returned equal weights here and carried on, while
    every document claimed an 8% limit was in force."""
    raw = weights(A=0.2, B=0.2, C=0.2, D=0.2, E=0.2)
    with pytest.raises(RiskLimitError, match="unreachable"):
        risk.cap_weights(raw, 0.08)


def test_cap_at_exactly_the_even_split_is_allowed():
    """The boundary: five names at a 20% cap is satisfiable, just barely."""
    raw = weights(A=0.6, B=0.1, C=0.1, D=0.1, E=0.1)
    capped = risk.cap_weights(raw, 0.20)
    assert capped.sum() == pytest.approx(1.0)
    assert (capped <= 0.20 + 1e-9).all()


def test_cap_handles_a_cascade():
    """One pass is not enough when redistribution lifts the next name over."""
    raw = weights(A=0.70, B=0.24, C=0.03, D=0.03)
    capped = risk.cap_weights(raw, 0.30)
    assert (capped <= 0.30 + 1e-9).all()
    assert capped.sum() == pytest.approx(1.0)


def test_cap_does_not_refill_a_name_it_already_capped():
    """The failure that survives a naive cascade fix. Cap A, push the excess
    into B; cap B, and the excess flows straight back into A. Both passes look
    like progress and the limit never holds. Names brought to the cap have to
    stay there."""
    raw = weights(A=0.60, B=0.34, C=0.03, D=0.03)

    capped = risk.cap_weights(raw, 0.30)

    assert (capped <= 0.30 + 1e-9).all(), f"a capped name was refilled: {capped.to_dict()}"
    assert capped.sum() == pytest.approx(1.0)


# ─── Sector cap ───────────────────────────────────────────────────────────────


def test_sector_cap_limits_concentration():
    """The old live book held three financials out of five names -- 60% in one
    sector, with nothing anywhere to notice."""
    raw = weights(A=0.2, B=0.2, C=0.2, D=0.2, E=0.2, F=0.0)
    sectors = pd.Series(
        {
            "A": "Financials",
            "B": "Financials",
            "C": "Financials",
            "D": "Tech",
            "E": "Energy",
            "F": "Health",
        }
    )

    capped = risk.cap_sectors(raw, sectors, 0.35)
    financials = capped[["A", "B", "C"]].sum()

    assert financials <= 0.35 + 1e-9, f"financials at {financials:.1%}"
    assert capped.sum() == pytest.approx(1.0)


def test_sector_cap_rejects_an_infeasible_request():
    """Three sectors under a 30% cap can hold at most 90% of the book. Asking
    for the impossible must fail rather than return a near miss that reads as
    if the limit held."""
    raw = weights(A=0.2, B=0.2, C=0.2, D=0.2, E=0.2)
    sectors = pd.Series(
        {"A": "Financials", "B": "Financials", "C": "Financials", "D": "Tech", "E": "Energy"}
    )
    with pytest.raises(RiskLimitError, match="cannot hold"):
        risk.cap_sectors(raw, sectors, 0.30)


def test_sector_cap_does_not_refill_a_capped_sector():
    """The subtle failure: cap Financials, push the excess into Tech, then cap
    Tech and push its excess straight back into Financials. Both passes look
    like progress and neither limit holds at the end."""
    raw = weights(A=0.35, B=0.35, C=0.28, D=0.02)
    sectors = pd.Series({"A": "Fin", "B": "Fin", "C": "Tech", "D": "Health"})

    capped = risk.cap_sectors(raw, sectors, 0.40)
    totals = capped.groupby(sectors.reindex(capped.index)).sum()

    assert (totals <= 0.40 + 1e-9).all(), f"a capped sector was refilled: {totals.to_dict()}"
    assert capped.sum() == pytest.approx(1.0)


def test_sector_cap_leaves_diversified_books_alone():
    raw = weights(A=0.25, B=0.25, C=0.25, D=0.25)
    sectors = pd.Series({"A": "Tech", "B": "Energy", "C": "Health", "D": "Financials"})
    pd.testing.assert_series_equal(risk.cap_sectors(raw, sectors, 0.30), raw)


def test_unknown_sectors_are_not_pooled():
    """Treating every unmapped name as one sector would invent a concentration
    that does not exist."""
    raw = weights(A=0.5, B=0.5)
    sectors = pd.Series({"A": None, "B": None})
    pd.testing.assert_series_equal(risk.cap_sectors(raw, sectors, 0.30), raw)


# ─── Turnover ─────────────────────────────────────────────────────────────────


def test_turnover_of_a_full_replacement_is_one():
    assert risk.turnover(weights(C=0.5, D=0.5), weights(A=0.5, B=0.5)) == pytest.approx(1.0)


def test_turnover_of_no_change_is_zero():
    held = weights(A=0.5, B=0.5)
    assert risk.turnover(held, held) == pytest.approx(0.0)


def test_turnover_limit_scales_the_whole_move():
    """When the budget binds, the book moves partway along the line to target.
    Truncating an arbitrary subset of trades instead makes the result depend on
    iteration order -- which is how the old live trader skipped its
    highest-ranked buys when cash ran short."""
    current = weights(A=0.5, B=0.5)
    target = weights(C=0.5, D=0.5)

    limited = risk.limit_turnover(target, current, 0.25)

    assert risk.turnover(limited, current) == pytest.approx(0.25)
    # Every leg moved, none was dropped.
    assert set(limited.index) == {"A", "B", "C", "D"}


def test_turnover_limit_is_inert_when_the_move_is_small():
    current = weights(A=0.5, B=0.5)
    target = weights(A=0.55, B=0.45)
    limited = risk.limit_turnover(target, current, 0.60)
    assert limited["A"] == pytest.approx(0.55)


# ─── Selection ────────────────────────────────────────────────────────────────


def test_select_takes_the_top_scores():
    scores = pd.Series({"A": 3.0, "B": 1.0, "C": 2.0, "D": 0.5})
    assert set(construct.select(scores, 2)) == {"A", "C"}


def test_selection_does_not_depend_on_input_order():
    """The real property. The old selection iterated a Python set, so which of
    two equally scored names survived depended on insertion order rather than
    on anything about the names. Presenting identical scores in a different
    order must not change the book."""
    forward = pd.Series({"A": 1.0, "B": 1.0, "C": 1.0, "D": 1.0})
    shuffled = pd.Series({"D": 1.0, "B": 1.0, "A": 1.0, "C": 1.0})

    assert list(construct.select(forward, 2)) == list(construct.select(shuffled, 2))


def test_tied_selection_prefers_the_lower_ticker():
    """Any rule will do so long as it is stated and stable; this is the one."""
    scores = pd.Series({"D": 1.0, "B": 1.0, "A": 1.0, "C": 1.0})
    assert list(construct.select(scores, 2)) == ["A", "B"]


def test_inertia_keeps_a_held_name_that_slipped():
    """B fell to fourth but is still comfortably ranked. Selling it to buy the
    third-placed name costs a round trip for almost no rank difference."""
    scores = pd.Series({"A": 5.0, "C": 4.0, "D": 3.0, "B": 2.0, "E": 1.0})
    chosen = construct.select(scores, 2, held={"A", "B"}, inertia_keep_rank=4)
    assert set(chosen) == {"A", "B"}


def test_inertia_drops_a_name_that_fell_too_far():
    scores = pd.Series({"A": 5.0, "C": 4.0, "D": 3.0, "E": 2.0, "B": 1.0})
    chosen = construct.select(scores, 2, held={"A", "B"}, inertia_keep_rank=3)
    assert set(chosen) == {"A", "C"}


def test_inertia_keeps_the_best_when_more_survive_than_there_are_slots():
    scores = pd.Series({"A": 5.0, "B": 4.0, "C": 3.0, "D": 2.0})
    chosen = construct.select(scores, 2, held={"A", "B", "C"}, inertia_keep_rank=4)
    assert set(chosen) == {"A", "B"}


# ─── Softmax ──────────────────────────────────────────────────────────────────


def test_softmax_sums_to_one():
    assert construct.softmax_weights(pd.Series({"A": 3.0, "B": 1.0}), 1.0).sum() == pytest.approx(
        1.0
    )


def test_high_temperature_approaches_equal_weight():
    result = construct.softmax_weights(pd.Series({"A": 10.0, "B": 1.0}), 1000.0)
    assert result["A"] == pytest.approx(0.5, abs=0.01)


def test_low_temperature_concentrates():
    result = construct.softmax_weights(pd.Series({"A": 10.0, "B": 1.0}), 0.5)
    assert result["A"] > 0.99


def test_softmax_survives_large_scores():
    """Exponentiating a large score overflows to inf and turns every weight
    into nan. Shifting by the max first is what prevents it."""
    result = construct.softmax_weights(pd.Series({"A": 5000.0, "B": 4999.0}), 1.0)
    assert result.notna().all()
    assert result.sum() == pytest.approx(1.0)


def test_softmax_rejects_a_non_positive_temperature():
    with pytest.raises(ConstructionError, match="temperature"):
        construct.softmax_weights(pd.Series({"A": 1.0}), 0.0)


# ─── The single entry point ───────────────────────────────────────────────────


def scores_for(n: int) -> pd.Series:
    """Standardised scores, as the model actually emits them.

    Raw magnitudes matter: softmax at the configured temperature is near equal
    weight over a z-score range and sharply concentrated over a range of
    hundreds, which changes whether the materiality floor binds.
    """
    return pd.Series({f"T{i:03d}": float(v) for i, v in enumerate(np.linspace(3, -3, n))})


def test_build_respects_every_configured_limit_at_once():
    config = strategy()
    result = construct.build(scores_for(200), config)

    assert len(result) == config.portfolio.n_holdings
    assert (result <= config.risk.max_weight_per_name * config.portfolio.invest_ratio + 1e-9).all()
    assert result.sum() == pytest.approx(config.portfolio.invest_ratio)


def test_build_leaves_a_cash_buffer():
    """Weights sum to the invested fraction, not to one. The remainder is the
    buffer that lets an order fill without an overdraft."""
    config = strategy(portfolio={"invest_ratio": 0.90})
    assert construct.build(scores_for(100), config).sum() == pytest.approx(0.90)


def test_build_applies_the_sector_cap():
    config = strategy(
        portfolio={"n_holdings": 10, "inertia_keep_rank": 10},
        risk={"max_weight_per_sector": 0.40, "max_weight_per_name": 0.20},
    )
    scores = scores_for(30)
    # The top-scoring third is all one sector, so the cap has to bind.
    names = list(scores.index)
    sectors = pd.Series(
        {
            t: ("Financials" if i < 10 else "Tech" if i < 20 else "Energy")
            for i, t in enumerate(names)
        }
    )

    result = construct.build(scores, config, sectors=sectors)
    financials = result[[t for t in result.index if sectors[t] == "Financials"]].sum()

    assert financials <= 0.40 * config.portfolio.invest_ratio + 1e-9


def test_build_is_deterministic():
    config = strategy()
    scores = scores_for(200)
    first = construct.build(scores, config)
    for _ in range(5):
        pd.testing.assert_series_equal(construct.build(scores, config), first)


def test_build_drops_nan_scores_rather_than_treating_them_as_zero():
    """A missing prediction is not a prediction of zero. Ranking it as such
    would place unscored names in the middle of the book."""
    config = strategy(
        portfolio={"n_holdings": 2, "inertia_keep_rank": 2},
        risk={"max_weight_per_name": 0.60, "max_weight_per_sector": 1.0},
    )
    scores = pd.Series({"A": 1.0, "B": float("nan"), "C": 0.5, "D": 0.1})

    result = construct.build(scores, config)
    assert "B" not in result.index


def test_build_returns_empty_when_nothing_qualifies():
    """No names is a legitimate outcome, not an error."""
    assert construct.build(pd.Series(dtype=float), strategy()).empty


def test_build_honours_the_turnover_limit():
    config = strategy(
        portfolio={"n_holdings": 10, "inertia_keep_rank": 10},
        risk={"max_turnover_per_rebalance": 0.20, "max_weight_per_name": 0.20},
    )
    current = construct.build(scores_for(50), config)

    # A completely reordered signal would otherwise replace the whole book.
    reversed_scores = pd.Series(
        dict(zip(scores_for(50).index, reversed(scores_for(50).to_numpy()), strict=True))
    )
    result = construct.build(reversed_scores, config, current_weights=current)

    moved = risk.turnover(
        result / config.portfolio.invest_ratio, current / config.portfolio.invest_ratio
    )
    assert moved <= 0.20 + 1e-6


def test_build_uses_config_rather_than_arguments_for_limits():
    """Nothing in the signature lets a caller pass its own holding count or
    cap. That is what stops the backtest and the executor drifting apart."""
    import inspect

    parameters = set(inspect.signature(construct.build).parameters)
    assert parameters == {"scores", "config", "sectors", "current_weights"}


def test_selection_spreads_across_sectors_when_the_signal_does_not():
    """A cross-sectional signal often likes a whole sector at once. If the top
    forty names are all banks, no amount of reweighting afterwards can satisfy
    a sector limit -- the limit has to shape which names are picked."""
    scores = pd.Series({f"T{i:02d}": float(30 - i) for i in range(30)})
    # The ten best-scoring names are all one sector.
    sectors = pd.Series(
        {
            t: ("Fin" if i < 10 else "Tech" if i < 20 else "Energy")
            for i, t in enumerate(scores.index)
        }
    )

    chosen = construct.select(scores, 10, sectors=sectors, max_per_sector=4)
    counts = sectors.reindex(chosen).value_counts()

    assert len(chosen) == 10
    assert counts["Fin"] == 4, "the sector limit did not bind on the top-scoring block"


def test_selection_under_fills_rather_than_breaching_the_sector_limit():
    """When the limit cannot be met and the book filled at the same time, the
    book comes up short. Holding fewer names is a visible, measurable outcome;
    quietly exceeding a risk limit is not."""
    scores = pd.Series({f"T{i:02d}": float(10 - i) for i in range(10)})
    sectors = pd.Series({t: ("Fin" if i < 5 else "Tech") for i, t in enumerate(scores.index)})

    chosen = construct.select(scores, 10, sectors=sectors, max_per_sector=3)
    assert len(chosen) == 6


def test_sector_limited_selection_still_prefers_the_best_within_a_sector():
    scores = pd.Series({f"T{i:02d}": float(30 - i) for i in range(30)})
    sectors = pd.Series({t: ("Fin" if i < 10 else "Tech") for i, t in enumerate(scores.index)})

    chosen = set(construct.select(scores, 10, sectors=sectors, max_per_sector=3))
    # Of the financials, the three best-scoring survive.
    assert {"T00", "T01", "T02"} <= chosen
    assert "T03" not in chosen


def test_inertia_wins_a_contested_sector_slot():
    """Keeping a name is free; buying one is not. When a sector slot is
    contested, the incumbent should hold it."""
    scores = pd.Series({f"T{i:02d}": float(10 - i) for i in range(10)})
    sectors = pd.Series({t: "Fin" for t in scores.index})

    chosen = construct.select(
        scores, 2, held={"T05"}, inertia_keep_rank=8, sectors=sectors, max_per_sector=2
    )
    assert "T05" in chosen


def test_selection_works_when_the_score_index_is_named():
    """Production always names the index `ticker`; the fixtures never did, so
    a column-versus-index collision went unnoticed until the first real run."""
    scores = pd.Series({"A": 3.0, "B": 1.0, "C": 2.0})
    scores.index.name = "ticker"

    assert list(construct.select(scores, 2)) == ["A", "C"]
    assert not construct.build(
        scores,
        strategy(
            portfolio={"n_holdings": 2, "inertia_keep_rank": 2},
            risk={"max_weight_per_name": 0.6, "max_weight_per_sector": 1.0},
        ),
    ).empty


def test_immaterial_remnants_are_dropped():
    """The turnover blend shrinks an exiting position geometrically and never
    reaches zero. Without a floor those remnants accumulate: on a real run the
    book reached twenty-three names against a target of ten, three of them
    under half a per cent and one at literally zero. Each still costs a spread
    whenever it is finally traded."""
    config = strategy(
        portfolio={"n_holdings": 5, "inertia_keep_rank": 10, "min_position_weight": 0.05},
        risk={
            "max_weight_per_name": 0.30,
            "max_weight_per_sector": 1.0,
            "max_turnover_per_rebalance": 0.10,
        },
    )
    # A book fully invested in names the new signal does not want at all.
    current = pd.Series({f"OLD{i}": 0.196 for i in range(5)})
    scores = pd.Series({f"NEW{i}": float(10 - i) for i in range(5)})

    result = construct.build(scores, config, current_weights=current)

    floor = config.portfolio.min_position_weight * config.portfolio.invest_ratio
    assert (result >= floor - 1e-9).all(), f"kept a remnant below the floor: {result.to_dict()}"


def test_the_floor_cannot_be_set_above_an_equal_weight_position():
    """A floor at or above 1/n would drop every intended holding."""
    with pytest.raises(cfg.ConfigError, match="equal-weight position"):
        strategy(portfolio={"n_holdings": 10, "min_position_weight": 0.20})


def test_a_concentrated_weighting_plus_a_floor_shrinks_the_book():
    """A real interaction, worth knowing rather than discovering. A low
    temperature pushes weight into the leaders, the tail lands under the
    materiality floor, and the book ends up smaller than configured. The
    configuration check cannot catch this: it only rules out a floor above an
    equal-weight position, and cannot know how concentrated the softmax will
    turn out to be."""
    concentrated = strategy(
        portfolio={"weight_temperature": 0.3, "min_position_weight": 0.005},
    )
    result = construct.build(scores_for(200), concentrated)
    assert len(result) < concentrated.portfolio.n_holdings

    spread = strategy(portfolio={"weight_temperature": 5.0, "min_position_weight": 0.005})
    assert len(construct.build(scores_for(200), spread)) == spread.portfolio.n_holdings
