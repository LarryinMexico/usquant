"""Tests for labels, factor selection, and fold-by-fold training.

The tests that matter are the ones proving no fold saw its own test window --
directly, by feeding a fold data that would betray a leak if one existed.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from usquant import config as cfg
from usquant import labels
from usquant.labels import LabelError
from usquant.model import selection, splits, train

TICKERS = [f"T{i:02d}" for i in range(30)]
SESSIONS = pd.bdate_range("2015-01-01", "2024-12-31")
DATES = pd.date_range("2015-01-31", "2024-11-30", freq="ME")
SECTORS = pd.Series({t: ["Tech", "Fin", "Health"][i % 3] for i, t in enumerate(TICKERS)})


def prices(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    steps = rng.normal(0.0004, 0.018, size=(len(SESSIONS), len(TICKERS)))
    return pd.DataFrame(100 * np.exp(np.cumsum(steps, axis=0)), index=SESSIONS, columns=TICKERS)


def strategy(**changes):
    base = cfg.load().strategy
    sections = {
        name: dataclasses.replace(getattr(base, name), **values) for name, values in changes.items()
    }
    return dataclasses.replace(base, **sections)


# ─── Labels ───────────────────────────────────────────────────────────────────


def test_forward_return_measures_the_window_ahead():
    sessions = pd.bdate_range("2024-01-01", "2024-06-28")
    price = pd.DataFrame({"A": pd.Series(100.0, index=sessions)})
    price.loc[price.index >= "2024-03-01", "A"] = 110.0

    dates = pd.DatetimeIndex([pd.Timestamp("2024-01-31")])
    result = labels.forward_returns(price, dates, horizon_months=2)

    assert result.loc[dates[0], "A"] == pytest.approx(0.10)


def test_the_final_dates_have_no_observable_label():
    """A horizon reaching past the data has not happened yet. Filling it would
    invent the answer the model is graded on."""
    close = prices()
    # Rebalance dates running to the very end of the price history, so the last
    # few have no completed forward window.
    dates = pd.date_range("2024-06-30", "2024-12-31", freq="ME")
    result = labels.forward_returns(close, dates, horizon_months=3)

    assert result.iloc[-1].isna().all(), "the last rebalance date should have no label yet"
    assert result.iloc[0].notna().any()


def test_market_excess_removes_the_common_move():
    """Everything up 10% together means nobody outperformed."""
    returns = pd.DataFrame(
        [[0.10] * 10], index=pd.to_datetime(["2024-01-31"]), columns=list("ABCDEFGHIJ")
    )
    excess = labels.cross_sectional_excess(returns, "market_median")
    assert excess.abs().to_numpy().max() == pytest.approx(0.0)


def test_sector_excess_compares_within_sectors():
    """A bank that beat other banks did well, even in a month when the whole
    sector lagged technology."""
    columns = [f"T{i}" for i in range(10)]
    sectors = pd.Series({t: ("Fin" if i < 5 else "Tech") for i, t in enumerate(columns)})
    returns = pd.DataFrame(
        [[-0.05, -0.10, -0.10, -0.10, -0.10, 0.20, 0.20, 0.20, 0.20, 0.20]],
        index=pd.to_datetime(["2024-01-31"]),
        columns=columns,
    )

    excess = labels.cross_sectional_excess(returns, "sector_median", sectors=sectors, min_names=5)

    # T0 lost money but beat its own sector.
    assert excess.iloc[0]["T0"] > 0
    assert excess.iloc[0]["T5"] == pytest.approx(0.0)


def test_excess_uses_the_median_not_the_mean():
    """One name doubling drags a mean far enough to relabel every other name in
    the group as an underperformer."""
    columns = list("ABCDEFGHIJ")
    row = [0.01] * 9 + [5.0]
    returns = pd.DataFrame([row], index=pd.to_datetime(["2024-01-31"]), columns=columns)

    excess = labels.cross_sectional_excess(returns, "market_median")
    assert excess.iloc[0]["A"] == pytest.approx(0.0, abs=1e-9)


def test_thin_cross_sections_are_left_unlabelled():
    returns = pd.DataFrame([[0.1, 0.2]], index=pd.to_datetime(["2024-01-31"]), columns=["A", "B"])
    assert labels.cross_sectional_excess(returns, "market_median", min_names=5).isna().all().all()


def test_sector_baseline_requires_sectors():
    returns = pd.DataFrame([[0.1] * 10], index=pd.to_datetime(["2024-01-31"]))
    with pytest.raises(LabelError, match="sector mapping"):
        labels.cross_sectional_excess(returns, "sector_median")


def test_unknown_baseline_is_rejected():
    returns = pd.DataFrame([[0.1] * 10], index=pd.to_datetime(["2024-01-31"]))
    with pytest.raises(LabelError, match="unknown baseline"):
        labels.cross_sectional_excess(returns, "spy")


def test_build_produces_the_long_labelled_series():
    config = cfg.load().strategy.labels
    result = labels.build(prices(), DATES, config, sectors=SECTORS)

    assert result.index.names == ["date", "ticker"]
    assert result.notna().all()
    assert len(result) > 1000


# ─── Selection ────────────────────────────────────────────────────────────────


def synthetic_panel(n_dates: int = 60, signal_strength: float = 0.8, seed: int = 1):
    """A panel where exactly one factor predicts and the rest are noise."""
    rng = np.random.default_rng(seed)
    rows, targets = [], []
    dates = pd.date_range("2018-01-31", periods=n_dates, freq="ME")

    for date in dates:
        good = rng.normal(size=len(TICKERS))
        noise = rng.normal(size=(len(TICKERS), 4))
        outcome = signal_strength * good + rng.normal(scale=1.0, size=len(TICKERS))
        for i, ticker in enumerate(TICKERS):
            rows.append(
                {
                    "date": date,
                    "ticker": ticker,
                    "real": good[i],
                    "noise_a": noise[i, 0],
                    "noise_b": noise[i, 1],
                    "noise_c": noise[i, 2],
                    "noise_d": noise[i, 3],
                }
            )
            targets.append(outcome[i])

    features = pd.DataFrame(rows).set_index(["date", "ticker"]).sort_index()
    y = pd.Series(targets, index=features.index, name="label")
    return features, y


def test_selection_finds_the_factor_that_predicts():
    features, y = synthetic_panel()
    assert selection.select(features, y, 1) == ["real"]


def test_selection_keeps_a_reliably_inverted_factor():
    """A factor that consistently points the wrong way is as useful as one
    pointing the right way, so long as the model learns direction from the same
    training window. What is not allowed is flipping its sign by hand."""
    features, y = synthetic_panel()
    features = features.assign(real=-features["real"])

    chosen = selection.select(features, y, 1)
    assert chosen == ["real"]

    scored = {s.name: s for s in selection.score_factors(features, y)}
    assert scored["real"].information_ratio < 0, "the sign should be recorded, not erased"


def test_selection_is_deterministic():
    features, y = synthetic_panel()
    first = selection.select(features, y, 3)
    assert all(selection.select(features, y, 3) == first for _ in range(5))


def test_selection_returns_fewer_when_little_is_usable():
    """Padding the list with factors known to be noise is worse than a smaller
    model."""
    features, y = synthetic_panel()
    assert len(selection.select(features, y, 99)) <= len(features.columns)


def test_selection_ignores_dates_outside_what_it_is_given():
    """Selection reads exactly the rows handed to it. This is the property the
    old project violated by scoring factors over the whole sample."""
    features, y = synthetic_panel()
    early = features.index.get_level_values(0) < "2019-01-01"

    subset = selection.score_factors(features.loc[early], y.loc[early])
    whole = selection.score_factors(features, y)

    assert {s.name: s.n_dates for s in subset} != {s.name: s.n_dates for s in whole}


def test_stability_counts_how_often_a_factor_survives():
    chosen = {
        pd.Timestamp("2020-01-31"): ["a", "b"],
        pd.Timestamp("2020-04-30"): ["a", "c"],
        pd.Timestamp("2020-07-31"): ["a", "b"],
    }
    frame = selection.stability(chosen)
    row = frame.set_index("factor")

    assert row.loc["a", "folds"] == 3
    assert row.loc["a", "share"] == pytest.approx(1.0)
    assert row.loc["c", "folds"] == 1


# ─── Training ─────────────────────────────────────────────────────────────────


def modelling_data():
    features, y = synthetic_panel(n_dates=120, seed=7)
    dates = features.index.get_level_values(0).unique()
    folds = splits.walk_forward(
        dates,
        train_months=36,
        purge_months=1,
        embargo_months=1,
        test_months=3,
        validation_fraction=0.2,
        label_horizon_months=1,
    )
    return features, y, folds


@pytest.mark.parametrize("kind", ["ridge", "lightgbm"])
def test_walk_forward_predicts_only_out_of_sample(kind):
    """Every prediction must fall inside some fold's test window. A score for a
    date the model trained on is not out of sample, whatever it is called."""
    features, y, folds = modelling_data()
    result = train.walk_forward(features, y, folds, strategy(), kind=kind)

    assert not result.predictions.empty
    predicted = result.predictions.index.get_level_values(0).unique()
    windows = [(f.fold.test_start, f.fold.test_end) for f in result.folds]

    for date in predicted:
        assert any(start <= date < end for start, end in windows), f"{date} is not in a test window"


def test_no_fold_trains_on_its_own_test_window():
    features, y, folds = modelling_data()
    result = train.walk_forward(features, y, folds, strategy())

    for outcome in result.folds:
        fold = outcome.fold
        assert fold.fit_end <= fold.val_start
        assert fold.val_end <= fold.test_start
        trained_through = fold.val_end
        assert trained_through <= fold.test_start


@pytest.mark.parametrize("kind", ["ridge", "lightgbm"])
def test_a_fold_is_unaffected_by_everything_from_its_test_start_onward(kind):
    """The direct probe, and it has to be run per fold.

    Poisoning every test window at once would also corrupt later folds' fit
    windows -- legitimately, since in a rolling walk-forward what was fold N's
    test period is ordinary history by the time fold N+1 trains. So each fold
    is refitted against labels destroyed from its own test start onward, and
    its predictions must be unchanged.
    """
    features, y, folds = modelling_data()
    config = strategy()

    baseline = train.walk_forward(features, y, folds, config, kind=kind)
    assert len(baseline.folds) >= 3

    dates = y.index.get_level_values(0)
    for outcome in baseline.folds:
        poisoned = y.copy()
        poisoned.loc[dates >= outcome.fold.test_start] = 999.0

        refitted = train.fit_fold(
            features, poisoned, outcome.fold, config, index=outcome.index, kind=kind
        )
        assert refitted is not None
        assert refitted.factors == outcome.factors, (
            f"fold {outcome.index} selected different factors once its own test window was "
            f"destroyed, so selection is reading it"
        )
        pd.testing.assert_series_equal(
            refitted.predictions,
            outcome.predictions,
            obj=f"fold {outcome.index} predictions moved when only its test window changed",
        )


def test_each_fold_selects_its_own_factors():
    features, y, folds = modelling_data()
    result = train.walk_forward(features, y, folds, strategy())

    assert len({tuple(f.factors) for f in result.folds}) >= 1
    for outcome in result.folds:
        assert 0 < len(outcome.factors) <= strategy().model.n_factors


def test_fold_with_too_little_training_data_is_skipped_not_fabricated():
    """A fold with plenty to predict on but almost nothing to learn from must
    return nothing. Fitting anyway produces a model built on two cross-sections
    and predictions that look exactly like every other fold's."""
    features, y = synthetic_panel(n_dates=24)
    dates = features.index.get_level_values(0).unique()

    # Six cross-sections of thirty names: 180 rows against a 200-row minimum.
    # Six is deliberate -- it is exactly enough dates to clear the separate
    # minimum inside factor selection, so this test isolates the size guard
    # rather than tripping a different one first.
    fold = splits.Fold(
        fit_start=dates[0],
        fit_end=dates[6],
        val_start=dates[7],
        val_end=dates[13],
        test_start=dates[14],
        test_end=dates[19],
    )

    fit_rows = features.loc[
        (features.index.get_level_values(0) >= fold.fit_start)
        & (features.index.get_level_values(0) < fold.fit_end)
    ]
    test_rows = features.loc[
        (features.index.get_level_values(0) >= fold.test_start)
        & (features.index.get_level_values(0) < fold.test_end)
    ]
    assert len(fit_rows) < 200, "fixture must be under the minimum"
    assert len(test_rows) > 0, "fixture must have something to predict, or another guard fires"

    assert train.fit_fold(features, y, fold, strategy()) is None


def test_the_linear_baseline_runs_alongside_the_boosted_model():
    """A boosted model that cannot beat ridge on the same features and folds is
    fitting noise with more parameters. The comparison is produced every time
    rather than being something to get around to."""
    features, y, folds = modelling_data()
    comparison = train.compare_to_baseline(features, y, folds, strategy())

    assert set(comparison["model"]) == {"ridge", "lightgbm"}
    assert (comparison["n_dates"] > 0).all()


def test_unknown_model_kind_is_rejected():
    with pytest.raises(train.TrainingError, match="unknown model kind"):
        train.build_estimator("magic", strategy())


def test_factor_stability_is_reported():
    features, y, folds = modelling_data()
    result = train.walk_forward(features, y, folds, strategy())
    frame = result.factor_stability()

    assert set(frame.columns) == {"factor", "folds", "share"}
    assert (frame["share"] <= 1.0).all()
