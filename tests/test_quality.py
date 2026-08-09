"""Tests for the data quality gate.

Each test injects one specific defect and asserts the gate catches it. The
paired "clean data passes" tests matter as much: a gate that fires on
everything gets switched off within a week.
"""

from __future__ import annotations

import pandas as pd
import pytest

from tests import fixtures
from usquant.data import quality, schema
from usquant.data.quality import QualityError, Severity


def clean_prices(ticker: str = "AAA", periods: int = 120) -> pd.DataFrame:
    return fixtures.sep(fixtures.daily_series(ticker, "2020-01-01", periods))


# ─── The gate itself ──────────────────────────────────────────────────────────


def test_clean_data_passes():
    report = quality.check_prices(clean_prices())
    assert report.ok, report.summary()
    report.raise_if_failed()


def test_gate_raises_on_error():
    report = quality.Report()
    report.add(quality.Finding("x", Severity.ERROR, "boom"))
    with pytest.raises(QualityError, match="boom"):
        report.raise_if_failed()


def test_warnings_do_not_halt_the_pipeline():
    """Warnings are for a human to read, not a reason to stop trading."""
    report = quality.Report()
    report.add(quality.Finding("x", Severity.WARNING, "hmm"))
    assert report.ok
    report.raise_if_failed()


def test_report_collects_every_problem():
    """One run should surface all defects, not just the first."""
    broken = clean_prices()
    broken.loc[0, "close"] = -5.0
    broken.loc[1, "closeadj"] = None
    broken.loc[2, "closeadj"] = None
    broken.loc[3, "closeadj"] = None

    report = quality.check_prices(broken)
    checks = {f.check for f in report.findings}
    assert "price_sanity" in checks
    assert len(report.findings) >= 2


# ─── Individual defects ───────────────────────────────────────────────────────


def test_detects_missing_values():
    frame = clean_prices()
    frame.loc[frame.index[:30], "closeadj"] = None  # 25% null

    findings = quality.check_missing_rate(frame, schema.SEP, columns=["closeadj"])
    assert findings and findings[0].severity is Severity.ERROR
    assert "closeadj" in findings[0].message


def test_missing_values_below_threshold_pass():
    frame = clean_prices()
    frame.loc[frame.index[:2], "closeadj"] = None  # under 2%
    assert not quality.check_missing_rate(frame, schema.SEP, columns=["closeadj"])


def test_detects_empty_table():
    findings = quality.check_missing_rate(fixtures.sep([]), schema.SEP)
    assert findings[0].severity is Severity.ERROR
    assert "empty" in findings[0].message


def test_detects_date_gap():
    """A hole in the price history silently corrupts every trailing factor
    computed across it."""
    frame = clean_prices()
    frame = frame.drop(frame.index[40:60]).reset_index(drop=True)  # ~4 weeks removed

    findings = quality.check_date_continuity(frame)
    assert findings
    assert "gap" in findings[0].message


def test_weekends_and_holidays_are_not_gaps():
    assert not quality.check_date_continuity(clean_prices())


def test_delisting_is_not_reported_as_a_gap():
    """A name that stops trading has ended, not developed a hole."""
    frame = fixtures.sep(
        fixtures.daily_series("GONE", "2020-01-01", 60)
        + fixtures.daily_series("LIVE", "2020-01-01", 200)
    )
    assert not quality.check_date_continuity(frame)


def test_detects_nonpositive_price():
    frame = clean_prices()
    frame.loc[5, "close"] = 0.0

    findings = quality.check_price_sanity(frame)
    assert findings[0].severity is Severity.ERROR
    assert "non-positive" in findings[0].message


def test_detects_inverted_high_low():
    frame = clean_prices()
    frame.loc[5, "high"] = 50.0
    frame.loc[5, "low"] = 150.0

    findings = quality.check_price_sanity(frame)
    assert any("low <= close <= high" in f.message for f in findings)


def test_detects_unexplained_extreme_move():
    frame = clean_prices()
    frame.loc[50, "closeadj"] = 180.0  # +80% in a day

    findings = quality.check_extreme_returns(frame)
    assert findings
    assert "unexplained" in findings[0].message


def test_extreme_move_explained_by_a_split_is_not_flagged():
    """If ACTIONS records a split on the day, the move is accounted for."""
    frame = clean_prices()
    move_date = frame.loc[50, "date"]
    frame.loc[50, "closeadj"] = 180.0

    actions = fixtures.actions([{"date": move_date, "action": "split", "ticker": "AAA"}])

    assert not quality.check_extreme_returns(frame, actions)


def test_detects_row_count_drop():
    """A partial fetch overwriting complete data is exactly how a universe
    quietly halves."""
    findings = quality.check_row_count_drop(clean_prices(periods=50), 120, schema.SEP)
    assert findings[0].severity is Severity.ERROR
    assert "shrank" in findings[0].message


def test_growth_is_not_flagged():
    assert not quality.check_row_count_drop(clean_prices(periods=200), 120, schema.SEP)


def test_first_sync_has_no_previous_count():
    assert not quality.check_row_count_drop(clean_prices(), None, schema.SEP)


# ─── Fundamentals ─────────────────────────────────────────────────────────────


def test_fundamentals_clean_data_passes():
    frame = fixtures.sf1(
        [
            {"ticker": "AAA", "reportperiod": "2020-03-31", "datekey": "2020-05-15"},
            {"ticker": "AAA", "reportperiod": "2020-06-30", "datekey": "2020-08-14"},
        ]
    )
    report = quality.check_fundamentals(frame)
    assert report.ok, report.summary()


def test_detects_filing_before_period_end():
    frame = fixtures.sf1([{"ticker": "AAA", "reportperiod": "2020-06-30", "datekey": "2020-05-15"}])
    report = quality.check_fundamentals(frame)
    assert not report.ok
    assert any("impossible" in f.message for f in report.errors)


def test_detects_datekey_that_is_not_a_filing_date():
    """The assumption check that protects every point-in-time guarantee. If
    Sharadar ever ships datekey equal to reportperiod, usquant.data.pit is
    silently useless and this must fail loudly."""
    frame = fixtures.sf1(
        [
            {"ticker": "AAA", "reportperiod": "2020-03-31", "datekey": "2020-03-31"},
            {"ticker": "BBB", "reportperiod": "2020-06-30", "datekey": "2020-06-30"},
        ]
    )
    report = quality.check_fundamentals(frame)
    assert not report.ok
    assert any("point-in-time guarantee is void" in f.message for f in report.errors)
