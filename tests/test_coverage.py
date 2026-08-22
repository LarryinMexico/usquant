"""Tests for survivorship coverage measurement.

The point of this module is that a bias we cannot remove is at least visible.
So the tests that matter are the ones proving the measurement notices a gap
when there is one -- particularly the realistic case, where the missing names
are exactly the companies that later went under.
"""

from __future__ import annotations

import dataclasses

import pandas as pd
import pytest

from tests import fixtures
from usquant.config import UniverseConfig
from usquant.data import coverage


@pytest.fixture
def config() -> UniverseConfig:
    return UniverseConfig(
        categories=("Domestic Common Stock",),
        exchanges=("NASDAQ", "NYSE"),
        min_price=0.0,
        min_market_cap=0.0,
        min_dollar_volume=0.0,
        dollar_volume_window_days=60,
        min_history_days=0,
        exclude_if_delisting_within_days=0,
    )


DATES = pd.to_datetime(["2020-03-31", "2020-06-30"])


def test_full_coverage_reports_one(config):
    listings = fixtures.listings([{"ticker": "AAA"}, {"ticker": "BBB"}])
    prices = fixtures.prices(
        fixtures.price_series("AAA", "2020-01-01", 200)
        + fixtures.price_series("BBB", "2020-01-01", 200)
    )

    result = coverage.by_date(DATES, listings=listings, prices=prices, config=config)
    assert (result["ratio"] == 1.0).all()
    assert (result["missing"] == 0).all()


def test_the_realistic_gap_is_detected(config):
    """The case this module exists for. BUST was listed and trading through
    2020 and delisted in 2021; a free price source no longer carries it. The
    listed universe is two names, the priced universe is one, and the
    measurement must say so rather than quietly reporting a clean backtest
    over the survivor."""
    listings = fixtures.listings(
        [
            {"ticker": "LIVE", "first_date": "2015-01-02", "last_date": "2030-01-01"},
            {
                "ticker": "BUST",
                "first_date": "2015-01-02",
                "last_date": "2021-06-30",
                "is_delisted": "Y",
            },
        ]
    )
    # Only the survivor has prices -- exactly what a free source gives you.
    prices = fixtures.prices(fixtures.price_series("LIVE", "2020-01-01", 200))

    result = coverage.by_date(DATES, listings=listings, prices=prices, config=config)

    assert (result["listed"] == 2).all()
    assert (result["priced"] == 1).all()
    assert result["ratio"].iloc[0] == pytest.approx(0.5)


def test_denominator_ignores_whether_the_price_source_knows_the_symbol(config):
    """The listed count must come from the regulator's record. If it were
    derived from the price source, the gap would be zero by construction and
    the whole measurement would be circular."""
    listings = fixtures.listings([{"ticker": f"T{i}"} for i in range(10)])
    prices = fixtures.prices(fixtures.price_series("T0", "2020-01-01", 200))

    result = coverage.by_date(DATES, listings=listings, prices=prices, config=config)
    assert (result["listed"] == 10).all()
    assert (result["priced"] == 1).all()


def test_a_symbol_known_but_without_history_is_not_counted_as_priced(config):
    """Having the ticker in the file is not the same as having a quote on the
    date. A name whose history starts later must not inflate coverage."""
    listings = fixtures.listings([{"ticker": "AAA"}, {"ticker": "LATE"}])
    prices = fixtures.prices(
        fixtures.price_series("AAA", "2020-01-01", 200)
        # Starts after the first measurement date.
        + fixtures.price_series("LATE", "2020-05-01", 100)
    )

    result = coverage.by_date(DATES, listings=listings, prices=prices, config=config)
    assert result.loc[0, "priced"] == 1  # March: only AAA
    assert result.loc[1, "priced"] == 2  # June: both


def test_names_not_yet_listed_are_not_counted_as_missing(config):
    """A company that lists in 2021 is not a coverage gap in 2020."""
    listings = fixtures.listings([{"ticker": "AAA"}, {"ticker": "IPO", "first_date": "2021-01-01"}])
    prices = fixtures.prices(fixtures.price_series("AAA", "2020-01-01", 200))

    result = coverage.by_date(DATES, listings=listings, prices=prices, config=config)
    assert (result["listed"] == 1).all()
    assert (result["missing"] == 0).all()


# ─── Inspecting the gap ───────────────────────────────────────────────────────


def test_missing_names_identifies_the_gap_and_its_kind(config):
    listings = fixtures.listings(
        [
            {"ticker": "LIVE", "last_date": "2030-01-01"},
            {"ticker": "BUST", "last_date": "2021-06-30"},
        ]
    )
    prices = fixtures.prices(fixtures.price_series("LIVE", "2020-01-01", 200))

    gap = coverage.missing_names("2020-03-31", listings=listings, prices=prices, config=config)

    assert list(gap["ticker"]) == ["BUST"]
    # Knowing the missing name was about to delist tells us the bias is the
    # expected kind, and which direction it runs.
    assert bool(gap["delisted_within_2y"].iloc[0])


def test_missing_names_is_empty_when_coverage_is_complete(config):
    listings = fixtures.listings([{"ticker": "AAA"}])
    prices = fixtures.prices(fixtures.price_series("AAA", "2020-01-01", 200))

    assert coverage.missing_names(
        "2020-03-31", listings=listings, prices=prices, config=config
    ).empty


# ─── The summary that travels with every result ───────────────────────────────


def test_summary_states_the_number_and_a_verdict(config):
    listings = fixtures.listings([{"ticker": "AAA"}, {"ticker": "BBB"}])
    prices = fixtures.prices(fixtures.price_series("AAA", "2020-01-01", 200))

    text = coverage.summarise(
        coverage.by_date(DATES, listings=listings, prices=prices, config=config)
    )

    assert "50.0%" in text
    assert "unusable" in text
    assert "Do not size a position" in text


def test_summary_still_warns_when_coverage_is_good():
    """Even acceptable coverage leaves bias, and the summary must say so.
    A caveat that disappears at 95% teaches the reader to stop looking."""
    good = pd.DataFrame(
        [
            {
                "date": pd.Timestamp("2020-03-31"),
                "listed": 100,
                "priced": 98,
                "missing": 2,
                "ratio": 0.98,
            }
        ]
    )
    text = coverage.summarise(good)

    assert "acceptable" in text
    assert "bias remains" in text


def test_thresholds_are_adjustable():
    ratios = pd.DataFrame(
        [
            {
                "date": pd.Timestamp("2020-03-31"),
                "listed": 100,
                "priced": 80,
                "missing": 20,
                "ratio": 0.80,
            }
        ]
    )
    strict = coverage.CoverageThresholds(poor=0.95, unusable=0.85)
    assert "unusable" in coverage.summarise(ratios, strict)

    lenient = dataclasses.replace(strict, poor=0.5, unusable=0.3)
    assert "acceptable" in coverage.summarise(ratios, lenient)


def test_summary_handles_no_data():
    assert "no dates measured" in coverage.summarise(pd.DataFrame())


# ─── The denominator must not be filtered by survivor-only facts ──────────────


def test_denominator_keeps_companies_with_no_resolvable_exchange(config):
    """The bug this replaced. `exchange` is only populated for companies the
    current ticker mapping still resolves -- survivors. Filtering the
    denominator on it removes exactly the names being counted, and coverage
    comes back near perfect however much history is missing. On real data it
    cut the denominator from 6,209 companies to 1,434."""
    listings = fixtures.listings(
        [
            {"ticker": "LIVE", "cik": "0000000001", "exchange": "NASDAQ"},
            # Delisted: no ticker, no exchange, because nothing current knows it.
            {"ticker": "", "cik": "0000000002", "exchange": "UNKNOWN",
             "last_date": "2030-01-01"},
        ]
    )
    denominator = coverage.listed_denominator(listings, pd.Timestamp("2020-03-31"), config)

    assert len(denominator) == 2, "the unresolvable company was dropped from the denominator"
    assert "cik:0000000002" in denominator, "an unresolvable company must count by CIK"


def test_an_unresolvable_company_counts_as_uncovered(config):
    """It was listed and we cannot price it. That is the gap, by definition."""
    listings = fixtures.listings(
        [
            {"ticker": "LIVE", "cik": "0000000001"},
            {"ticker": "", "cik": "0000000002"},
        ]
    )
    prices = fixtures.prices(fixtures.price_series("LIVE", "2020-01-01", 200))

    result = coverage.by_date(DATES, listings=listings, prices=prices, config=config)
    assert (result["listed"] == 2).all()
    assert (result["priced"] == 1).all()
    assert result["ratio"].iloc[0] == pytest.approx(0.5)
