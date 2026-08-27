"""Tests for the horizon sweep.

One property matters more than the rest. A twelve-month forward return sampled
monthly shares eleven months with the next observation, so the per-date ICs are
not independent draws and the ordinary standard error is too small. Left
uncorrected, every horizon beyond one month scores higher than the month before
it for reasons that have nothing to do with prediction -- and the result looks
exactly like the finding this sweep is hoping for.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from usquant import config as cfg
from usquant.research import horizons, ic

SESSIONS = pd.bdate_range("2015-01-01", "2024-12-31")
DATES = pd.date_range("2016-01-31", "2024-06-30", freq="ME")
TICKERS = [f"T{i:02d}" for i in range(25)]


def prices() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    steps = rng.normal(0.0004, 0.015, size=(len(SESSIONS), len(TICKERS)))
    return pd.DataFrame(100 * np.exp(np.cumsum(steps, axis=0)), index=SESSIONS, columns=TICKERS)


def sectors() -> pd.Series:
    """The configured baseline is sector-relative, so a mapping is required."""
    return pd.Series({t: f"Sector{i % 3}" for i, t in enumerate(TICKERS)}, name="sector")


def factors() -> pd.DataFrame:
    rng = np.random.default_rng(11)
    index = pd.MultiIndex.from_product([DATES, TICKERS], names=["date", "ticker"])
    return pd.DataFrame(
        {"a": rng.standard_normal(len(index)), "b": rng.standard_normal(len(index))},
        index=index,
    )


# ─── The overlap correction ───────────────────────────────────────────────────


def test_overlap_deflates_the_t_statistic_by_root_overlap():
    """Without this, a longer horizon is more significant by construction."""
    index = pd.MultiIndex.from_product([DATES, TICKERS], names=["date", "ticker"])
    rng = np.random.default_rng(5)
    signal = rng.standard_normal(len(index))
    X = pd.DataFrame({"f": signal}, index=index)
    y = pd.Series(0.4 * signal + rng.standard_normal(len(index)), index=index)

    plain = ic.ic_table(X, y, overlap=1).iloc[0]
    overlapped = ic.ic_table(X, y, overlap=9).iloc[0]

    assert overlapped["t_raw"] == pytest.approx(plain["t_raw"])
    assert overlapped["t_stat"] == pytest.approx(plain["t_stat"] / 3.0, rel=1e-9)
    assert overlapped["n_effective"] == pytest.approx(plain["n_dates"] / 9)


def test_the_uncorrected_value_stays_visible():
    """A correction that cannot be inspected is indistinguishable from a fudge."""
    X = factors()
    y = pd.Series(np.random.default_rng(1).standard_normal(len(X)), index=X.index, name="label")
    table = ic.ic_table(X, y, overlap=6)
    assert {"t_stat", "t_raw", "overlap", "n_effective"} <= set(table.columns)
    assert (table["overlap"] == 6).all()


def test_significance_is_judged_on_the_corrected_value():
    """`format_ic_table` reads `t_stat`, so `t_stat` must be the corrected one
    or every verdict in the sweep is the uncorrected verdict."""
    index = pd.MultiIndex.from_product([DATES, TICKERS], names=["date", "ticker"])
    rng = np.random.default_rng(5)
    signal = rng.standard_normal(len(index))
    X = pd.DataFrame({"f": signal}, index=index)
    y = pd.Series(0.4 * signal + rng.standard_normal(len(index)), index=index)

    corrected = ic.ic_table(X, y, overlap=16)
    assert abs(corrected.iloc[0]["t_stat"]) < abs(corrected.iloc[0]["t_raw"])
    assert "no" in ic.format_ic_table(corrected, threshold=abs(corrected.iloc[0]["t_raw"]) - 0.01)


# ─── Labels at other horizons ─────────────────────────────────────────────────


def test_longer_horizons_lose_the_dates_whose_window_has_not_closed():
    """A label that has not finished is not a label. If these survived, the
    sweep would grade factors against truncated returns."""
    base = cfg.load().strategy.labels
    close = prices()

    short = horizons.labels_at(close, DATES, base, 1, sectors=sectors())
    long_ = horizons.labels_at(close, DATES, base, 12, sectors=sectors())

    assert short.index.get_level_values(0).max() > long_.index.get_level_values(0).max()


def test_labels_go_through_the_one_label_function():
    """Recomputing returns here would let a sweep and a backtest grade against
    differently constructed targets -- the previous project's defining defect."""
    base = cfg.load().strategy.labels
    close = prices()
    from usquant import labels as labels_mod

    direct = labels_mod.build(
        close, DATES, dataclasses.replace(base, horizon_months=3), sectors=sectors()
    )
    through = horizons.labels_at(close, DATES, base, 3, sectors=sectors())
    pd.testing.assert_series_equal(direct, through)


# ─── The sweep ────────────────────────────────────────────────────────────────


def test_the_threshold_corrects_for_every_test_the_sweep_runs():
    """Two factors at four horizons is eight tests, not two."""
    summary, _ = horizons.sweep(
        factories := factors(),
        prices(),
        DATES,
        cfg.load().strategy.labels,
        [1, 3, 6, 12],
        sectors=sectors(),
    )
    assert summary.attrs["n_tests"] == len(factories.columns) * 4
    assert summary.attrs["threshold"] > ic.bonferroni_t(len(factories.columns))


def test_every_requested_horizon_is_reported():
    summary, tables = horizons.sweep(
        factors(), prices(), DATES, cfg.load().strategy.labels, [1, 6], sectors=sectors()
    )
    assert list(summary["horizon_months"]) == [1, 6]
    assert set(tables) == {1, 6}


def test_the_oracle_control_runs_at_every_horizon():
    """A panel broken at one horizon would otherwise read as a real negative."""
    summary, _ = horizons.sweep(
        factors(), prices(), DATES, cfg.load().strategy.labels, [1, 3], sectors=sectors()
    )
    assert (summary["oracle_ic"] > 0.99).all()


def test_noise_factors_clear_nothing_at_any_horizon():
    """The sweep's own null: random factors must not produce a winner, however
    many horizons are tried."""
    summary, _ = horizons.sweep(
        factors(), prices(), DATES, cfg.load().strategy.labels, [1, 3, 6, 12], sectors=sectors()
    )
    assert (summary["n_clearing"] == 0).all()


def test_the_summary_states_the_correction_it_applied():
    summary, _ = horizons.sweep(
        factors(), prices(), DATES, cfg.load().strategy.labels, [1, 3], sectors=sectors()
    )
    text = horizons.format_summary(summary)
    assert "Bonferroni threshold" in text
    assert "overlapping labels" in text
