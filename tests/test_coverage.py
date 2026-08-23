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
            {"ticker": "", "cik": "0000000002", "exchange": "UNKNOWN", "last_date": "2030-01-01"},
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


# ─── Scoping the denominator to investable size ───────────────────────────────


def _fundamentals_for_size() -> pd.DataFrame:
    """Two companies: one always large, one that only grows large later."""
    return fixtures.fundamentals(
        [
            {
                "ticker": "BIG",
                "cik": "0000000001",
                "period_end": "2019-12-31",
                "filed": "2020-02-15",
                "assets": 5e9,
            },
            {
                "ticker": "SMALL",
                "cik": "0000000002",
                "period_end": "2019-12-31",
                "filed": "2020-02-15",
                "assets": 1e8,
            },
            {
                "ticker": "SMALL",
                "cik": "0000000002",
                "period_end": "2023-12-31",
                "filed": "2024-02-15",
                "assets": 9e9,
            },
        ]
    )


def test_the_size_floor_excludes_companies_too_small_to_hold(config):
    """The denominator otherwise counts thousands of micro-caps a $2B universe
    could never admit, and reports a bleaker gap than the strategy's own."""
    eligible = coverage.size_eligible(
        _fundamentals_for_size(), pd.Timestamp("2020-06-30"), min_assets=2e9
    )
    assert eligible == {"0000000001"}


def test_the_size_floor_is_point_in_time(config):
    """A company that grew past the floor in 2024 was not large in 2020.
    Judging it on its latest filing would size the whole history by what each
    company eventually became -- the same lookahead the market-cap derivation
    in the pipeline exists to avoid."""
    fundamentals = _fundamentals_for_size()
    early = coverage.size_eligible(fundamentals, pd.Timestamp("2020-06-30"), min_assets=2e9)
    late = coverage.size_eligible(fundamentals, pd.Timestamp("2024-06-30"), min_assets=2e9)
    assert "0000000002" not in early
    assert "0000000002" in late


def test_a_filing_not_yet_submitted_cannot_make_a_company_large(config):
    """The floor reads `filed`, not `period_end`. The 2023 figures existed as
    of 2023-12-31 but were not public until February."""
    fundamentals = _fundamentals_for_size()
    assert "0000000002" not in coverage.size_eligible(
        fundamentals, pd.Timestamp("2024-01-15"), min_assets=2e9
    )


def test_size_uses_assets_because_unpriced_companies_have_no_market_cap(config):
    """The substitution is the point. Market cap needs a price, and companies
    with no price are exactly what this measurement counts -- sizing by market
    cap would drop them all and report near-perfect coverage, which is the
    circularity that once made this measurement read its own conclusion."""
    fundamentals = _fundamentals_for_size()
    eligible = coverage.size_eligible(fundamentals, pd.Timestamp("2020-06-30"), min_assets=2e9)
    assert eligible, "a company with no price must still be sizeable from its filing"


def test_restricting_by_size_raises_measured_coverage(config):
    sized = dataclasses.replace(config, min_market_cap=2e9)
    """Small companies are much less likely to be priced, so scoping the
    denominator to investable size moves the ratio up. Both numbers are real;
    they answer different questions, and which one is reported must not be
    accidental."""
    listings = fixtures.listings(
        [
            {"ticker": "BIG", "cik": "0000000001", "first_date": "2015-01-02"},
            {"ticker": "SMALL", "cik": "0000000002", "first_date": "2015-01-02"},
        ]
    )
    # Only the large company can be priced.
    prices = fixtures.prices([{"ticker": "BIG", "date": "2020-06-30"}])
    dates = [pd.Timestamp("2020-06-30")]

    unrestricted = coverage.by_date(dates, listings=listings, prices=prices, config=sized)
    restricted = coverage.by_date(
        dates,
        listings=listings,
        prices=prices,
        config=sized,
        fundamentals=_fundamentals_for_size(),
    )

    assert unrestricted.iloc[0]["ratio"] == 0.5
    assert restricted.iloc[0]["ratio"] == 1.0


def test_the_size_floor_must_not_be_fed_a_ticker_resolved_frame(config):
    """The circularity, arrived at from a second direction.

    `pipeline.load` drops fundamentals rows whose CIK does not resolve to a
    ticker, which is right for the factor pipeline and is very nearly the
    definition of "delisted". Hand that frame to the size floor and every
    company without a ticker vanishes from the denominator -- so the
    measurement counts only names it can price and reports near-perfect
    coverage no matter how much history is missing.

    Section 1 of the research log records this same failure reached through
    `universe.listed_on`, where it turned a real 75% into a reported 82.8%.
    Here it turned it into 99.2%.
    """
    sized = dataclasses.replace(config, min_market_cap=2e9)
    listings = fixtures.listings(
        [
            {"ticker": "ALIVE", "cik": "0000000001", "first_date": "2015-01-02"},
            # Delisted: still in the register, no ticker the SEC will resolve.
            {"ticker": "", "cik": "0000000002", "first_date": "2015-01-02"},
        ]
    )
    prices = fixtures.prices([{"ticker": "ALIVE", "date": "2020-06-30"}])
    fundamentals = fixtures.fundamentals(
        [
            {
                "ticker": "ALIVE",
                "cik": "0000000001",
                "period_end": "2019-12-31",
                "filed": "2020-02-15",
                "assets": 5e9,
            },
            {
                "ticker": "",
                "cik": "0000000002",
                "period_end": "2019-12-31",
                "filed": "2020-02-15",
                "assets": 5e9,
            },
        ]
    )
    dates = [pd.Timestamp("2020-06-30")]

    honest = coverage.by_date(
        dates, listings=listings, prices=prices, config=sized, fundamentals=fundamentals
    )
    assert honest.iloc[0]["listed"] == 2
    assert honest.iloc[0]["ratio"] == 0.5, "the unpriceable company is the gap being measured"

    # What the bug did: the same call, given only the rows that resolved.
    resolved_only = fundamentals.loc[fundamentals["ticker"].str.len() > 0]
    circular = coverage.by_date(
        dates, listings=listings, prices=prices, config=sized, fundamentals=resolved_only
    )
    assert circular.iloc[0]["ratio"] == 1.0, "this is the wrong answer the guard exists to prevent"
    assert honest.iloc[0]["ratio"] < circular.iloc[0]["ratio"]
