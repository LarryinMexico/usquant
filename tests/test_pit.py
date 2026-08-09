"""Tests for point-in-time fundamentals.

The central test is `test_filing_is_invisible_before_it_is_filed`. If that one
is deleted or weakened, the lookahead it guards against becomes invisible again
and every backtest number in this project becomes untrustworthy.
"""

from __future__ import annotations

import pandas as pd
import pytest

from tests import fixtures
from usquant.data import pit

# A Q1 report: period ends 31 March, filed 15 May. Six weeks of lag, which is
# ordinary for a US filer and is exactly the window a naive join steals.
Q1 = {
    "ticker": "AAA",
    "reportperiod": "2020-03-31",
    "datekey": "2020-05-15",
    "eps": 1.00,
    "revenue": 1_000.0,
}
Q2 = {
    "ticker": "AAA",
    "reportperiod": "2020-06-30",
    "datekey": "2020-08-14",
    "eps": 1.20,
    "revenue": 1_100.0,
}


def test_filing_is_invisible_before_it_is_filed():
    """The core guarantee. On 30 April the Q1 figures exist in the database but
    had not been published, so they must not be visible."""
    frame = fixtures.sf1([Q1, Q2])

    before_filing = pit.as_of(frame, "2020-04-30")
    assert before_filing.empty, (
        "Q1 was filed on 2020-05-15 but was returned for a 2020-04-30 decision date. "
        "This is the lookahead the whole module exists to prevent."
    )

    after_filing = pit.as_of(frame, "2020-05-31")
    assert after_filing.loc["AAA", "eps"] == pytest.approx(1.00)


def test_filing_is_visible_on_the_filing_date_itself():
    """Boundary: datekey <= as_of, so the filing date counts as knowable."""
    frame = fixtures.sf1([Q1])
    assert not pit.as_of(frame, "2020-05-15").empty


def test_returns_the_latest_filing_not_the_latest_period():
    """Between 15 May and 14 August the newest knowable report is Q1, even
    though Q2's period has already ended."""
    frame = fixtures.sf1([Q1, Q2])

    assert pit.as_of(frame, "2020-07-31").loc["AAA", "eps"] == pytest.approx(1.00)
    assert pit.as_of(frame, "2020-08-14").loc["AAA", "eps"] == pytest.approx(1.20)


def test_restatement_does_not_leak_backwards():
    """Q1 is filed at 1.00 in May, then refiled as 0.80 in November. A decision
    made in July could only have seen 1.00."""
    original = {**Q1, "eps": 1.00, "lastupdated": "2020-05-15"}
    restated = {
        "ticker": "AAA",
        "reportperiod": "2020-03-31",
        "datekey": "2020-11-10",
        "eps": 0.80,
        "lastupdated": "2020-11-10",
    }
    frame = fixtures.sf1([original, restated])

    assert pit.as_of(frame, "2020-07-31").loc["AAA", "eps"] == pytest.approx(1.00)
    assert pit.as_of(frame, "2020-12-01").loc["AAA", "eps"] == pytest.approx(0.80)


def test_restated_dimensions_are_rejected():
    """MRQ carries later corrections. Asking for it historically is a bug, so
    it fails loudly rather than quietly returning contaminated data."""
    frame = fixtures.sf1([{**Q1, "dimension": "MRQ"}])
    with pytest.raises(pit.PointInTimeError, match="not knowable"):
        pit.as_of(frame, "2020-12-31", dimension="MRQ")


def test_other_dimensions_are_excluded():
    """An ARQ query must not pick up ART rows for the same ticker and date."""
    frame = fixtures.sf1(
        [
            {**Q1, "dimension": "ARQ", "eps": 1.00},
            {**Q1, "dimension": "ART", "eps": 4.00},
        ]
    )
    result = pit.as_of(frame, "2020-06-30")
    assert len(result) == 1
    assert result.loc["AAA", "eps"] == pytest.approx(1.00)


def test_ticker_with_no_filings_yet_is_absent_not_null():
    """Absent and null mean different things to a factor pipeline."""
    frame = fixtures.sf1([Q1, {**Q1, "ticker": "BBB", "datekey": "2021-05-15"}])
    result = pit.as_of(frame, "2020-06-30")

    assert "AAA" in result.index
    assert "BBB" not in result.index


def test_ticker_restriction():
    frame = fixtures.sf1([Q1, {**Q1, "ticker": "BBB"}])
    result = pit.as_of(frame, "2020-06-30", tickers=["BBB"])
    assert list(result.index) == ["BBB"]


def test_empty_input_is_handled():
    assert pit.as_of(fixtures.sf1([]), "2020-06-30").empty


def test_as_of_many_stacks_by_date():
    frame = fixtures.sf1([Q1, Q2])
    dates = pd.to_datetime(["2020-04-30", "2020-05-31", "2020-08-31"])

    stacked = pit.as_of_many(frame, dates)

    # April yields nothing; May yields Q1; August yields Q2.
    assert (pd.Timestamp("2020-04-30"), "AAA") not in stacked.index
    assert stacked.loc[(pd.Timestamp("2020-05-31"), "AAA"), "eps"] == pytest.approx(1.00)
    assert stacked.loc[(pd.Timestamp("2020-08-31"), "AAA"), "eps"] == pytest.approx(1.20)


def test_reporting_lag_diagnostic():
    """Guards the assumption itself: if real data ever shows near-zero lag,
    `datekey` is not the filing date and this module's guarantees are void."""
    lag = pit.reporting_lag_days(fixtures.sf1([Q1, Q2]))
    assert lag.min() > 30
