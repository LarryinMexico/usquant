"""Tests for the point-in-time universe.

Two properties matter most and each has a dedicated test:

- A company that later delisted must appear in the universe on the dates it
  actually traded (`test_delisted_name_is_present_while_it_traded`).
- Price screens must read the raw close, not the adjusted one
  (`test_price_screen_uses_raw_close_not_close_adj`).
"""

from __future__ import annotations

import dataclasses

import pandas as pd
import pytest

from tests import fixtures
from usquant.config import UniverseConfig
from usquant.data import universe


@pytest.fixture
def config() -> UniverseConfig:
    """Permissive defaults; individual tests tighten the screen under test."""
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


def tighten(config: UniverseConfig, **changes) -> UniverseConfig:
    return dataclasses.replace(config, **changes)


# ─── Survivorship ─────────────────────────────────────────────────────────────


def test_delisted_name_is_present_while_it_traded(config):
    """The defining test for survivorship bias. BUST delisted in June 2021; on
    a 2020 decision date it was an ordinary listed company and must be
    selectable. Excluding it because it no longer exists is the bias that
    roughly halved CAGR in published comparisons."""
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
    prices = fixtures.prices(
        fixtures.price_series("LIVE", "2020-01-01", 60)
        + fixtures.price_series("BUST", "2020-01-01", 60)
    )

    result = universe.investable_on(
        "2020-02-28", listings=listings, prices=prices, market_cap=None, config=config
    )
    assert "BUST" in result


def test_delisted_name_is_absent_after_it_stopped_trading(config):
    listings = fixtures.listings(
        [{"ticker": "BUST", "first_date": "2015-01-02", "last_date": "2021-06-30"}]
    )
    prices = fixtures.prices(fixtures.price_series("BUST", "2021-01-01", 200))

    assert "BUST" not in universe.investable_on(
        "2021-09-30", listings=listings, prices=prices, market_cap=None, config=config
    )


def test_name_is_absent_before_it_listed(config):
    listings = fixtures.listings([{"ticker": "IPO", "first_date": "2021-03-01"}])
    prices = fixtures.prices(fixtures.price_series("IPO", "2021-03-01", 60))

    assert universe.investable_on(
        "2021-01-31", listings=listings, prices=prices, market_cap=None, config=config
    ).empty


def test_imminent_delisting_is_excluded(config):
    """Not a survivorship filter: it only avoids opening a position days before
    a delisting already scheduled."""
    listings = fixtures.listings(
        [{"ticker": "GONE", "first_date": "2015-01-02", "last_date": "2021-07-02"}]
    )
    prices = fixtures.prices(fixtures.price_series("GONE", "2021-01-01", 130))
    tight = tighten(config, exclude_if_delisting_within_days=5)

    assert "GONE" not in universe.investable_on(
        "2021-06-30", listings=listings, prices=prices, market_cap=None, config=tight
    )
    # Two months earlier the delisting is not imminent, so it stays investable.
    assert "GONE" in universe.investable_on(
        "2021-04-30", listings=listings, prices=prices, market_cap=None, config=tight
    )


# ─── The close_adj / close distinction ─────────────────────────────────────────


def test_price_screen_uses_raw_close_not_close_adj(config):
    """SPLIT traded at $80 throughout 2020, then split 20:1 later, so its
    historical `close_adj` is $4. A $5 screen reading `close_adj` would wrongly
    drop a name that never traded below $5 -- applying a future adjustment
    factor to the past."""
    listings = fixtures.listings([{"ticker": "SPLIT"}])
    prices = fixtures.prices(
        [
            {"ticker": "SPLIT", "date": d, "close": 80.0, "close_adj": 4.0}
            for d in pd.date_range("2020-01-01", periods=60, freq="B")
        ]
    )

    result = universe.investable_on(
        "2020-03-24",
        listings=listings,
        prices=prices,
        market_cap=None,
        config=tighten(config, min_price=5.0),
    )
    assert "SPLIT" in result, (
        "the $5 price screen read close_adj instead of the raw close, dropping a stock that "
        "traded at $80 at the time"
    )


def test_price_screen_still_excludes_genuine_penny_stocks(config):
    """Complement to the test above: the screen must remain effective."""
    listings = fixtures.listings([{"ticker": "PENNY"}])
    prices = fixtures.prices(
        [
            {"ticker": "PENNY", "date": d, "close": 2.0, "close_adj": 2.0}
            for d in pd.date_range("2020-01-01", periods=60, freq="B")
        ]
    )

    assert "PENNY" not in universe.investable_on(
        "2020-03-24",
        listings=listings,
        prices=prices,
        market_cap=None,
        config=tighten(config, min_price=5.0),
    )


def test_returns_use_adjusted_prices():
    """A 2:1 split with no economic change must produce a zero return, not
    -50%. The previous project booked every such gap as a loss."""
    prices = fixtures.prices(
        [
            {"ticker": "AAA", "date": "2020-01-02", "close": 100.0, "close_adj": 50.0},
            # Split occurs: raw price halves, adjusted price does not move.
            {"ticker": "AAA", "date": "2020-01-03", "close": 50.0, "close_adj": 50.0},
        ]
    )
    result = universe.returns(prices)
    assert result["AAA"].iloc[-1] == pytest.approx(0.0)


def test_dollar_volume_uses_raw_price():
    """Traded value is the cash that actually changed hands."""
    prices = fixtures.prices(
        [
            {
                "ticker": "AAA",
                "date": "2020-01-02",
                "close": 80.0,
                "close_adj": 4.0,
                "volume": 1_000.0,
            }
        ]
    )
    assert universe.dollar_volume(prices)["AAA"].iloc[0] == pytest.approx(80_000.0)


# ─── Remaining screens ────────────────────────────────────────────────────────


def test_history_length_screen(config):
    listings = fixtures.listings([{"ticker": "NEW"}, {"ticker": "OLD"}])
    prices = fixtures.prices(
        fixtures.price_series("NEW", "2020-01-01", 10)
        + fixtures.price_series("OLD", "2019-01-01", 300)
    )

    result = universe.investable_on(
        "2020-01-14",
        listings=listings,
        prices=prices,
        market_cap=None,
        config=tighten(config, min_history_days=252),
    )
    assert list(result) == ["OLD"]


def test_dollar_volume_screen_uses_median_not_mean(config):
    """A single spike day must not qualify an otherwise untradable name."""
    listings = fixtures.listings([{"ticker": "THIN"}])
    rows = fixtures.price_series("THIN", "2020-01-01", 60, close=10.0, volume=1_000.0)
    rows[-1] = {**rows[-1], "volume": 100_000_000.0}  # one enormous day
    prices = fixtures.prices(rows)

    assert "THIN" not in universe.investable_on(
        "2020-03-24",
        listings=listings,
        prices=prices,
        market_cap=None,
        config=tighten(config, min_dollar_volume=5_000_000.0),
    )


def test_market_cap_screen(config):
    listings = fixtures.listings([{"ticker": "BIG"}, {"ticker": "SMALL"}])
    prices = fixtures.prices(
        fixtures.price_series("BIG", "2020-01-01", 60)
        + fixtures.price_series("SMALL", "2020-01-01", 60)
    )
    market_cap = fixtures.market_cap(
        [
            {"ticker": "BIG", "date": "2020-03-24", "market_cap": 5_000_000_000.0},
            {"ticker": "SMALL", "date": "2020-03-24", "market_cap": 50_000_000.0},
        ]
    )

    result = universe.investable_on(
        "2020-03-24",
        listings=listings,
        prices=prices,
        market_cap=market_cap,
        config=tighten(config, min_market_cap=300_000_000.0),
    )
    assert list(result) == ["BIG"]


def test_market_cap_screen_ignores_future_values(config):
    """A cap recorded after the decision date must not be consulted."""
    listings = fixtures.listings([{"ticker": "AAA"}])
    prices = fixtures.prices(fixtures.price_series("AAA", "2020-01-01", 60))
    market_cap = fixtures.market_cap(
        [
            {"ticker": "AAA", "date": "2020-02-03", "market_cap": 50_000_000.0},
            # Only knowable later; must not rescue the name on 2020-02-28.
            {"ticker": "AAA", "date": "2020-06-01", "market_cap": 9_000_000_000.0},
        ]
    )

    assert "AAA" not in universe.investable_on(
        "2020-02-28",
        listings=listings,
        prices=prices,
        market_cap=market_cap,
        config=tighten(config, min_market_cap=300_000_000.0),
    )


def test_category_and_exchange_screens(config):
    listings = fixtures.listings(
        [
            {"ticker": "COMMON", "category": "Domestic Common Stock", "exchange": "NASDAQ"},
            {"ticker": "ADR", "category": "ADR Common Stock", "exchange": "NASDAQ"},
            {"ticker": "OTC", "category": "Domestic Common Stock", "exchange": "OTC"},
        ]
    )
    prices = fixtures.prices(
        fixtures.price_series("COMMON", "2020-01-01", 60)
        + fixtures.price_series("ADR", "2020-01-01", 60)
        + fixtures.price_series("OTC", "2020-01-01", 60)
    )

    result = universe.investable_on(
        "2020-03-24", listings=listings, prices=prices, market_cap=None, config=config
    )
    assert list(result) == ["COMMON"]


def test_build_history_tracks_membership_changes(config):
    """Membership should change over time as names list and delist."""
    listings = fixtures.listings(
        [
            {"ticker": "OLD", "first_date": "2019-01-02", "last_date": "2020-06-30"},
            {"ticker": "NEW", "first_date": "2020-07-01", "last_date": "2030-01-01"},
        ]
    )
    prices = fixtures.prices(
        fixtures.price_series("OLD", "2019-01-02", 400)
        + fixtures.price_series("NEW", "2020-07-01", 200)
    )

    history = universe.build_history(
        pd.to_datetime(["2020-03-31", "2020-12-31"]),
        listings=listings,
        prices=prices,
        market_cap=None,
        config=config,
    )

    march = set(history.loc[history["date"] == "2020-03-31", "ticker"])
    december = set(history.loc[history["date"] == "2020-12-31", "ticker"])
    assert march == {"OLD"}
    assert december == {"NEW"}


# ─── Benchmarks ───────────────────────────────────────────────────────────────


def test_a_benchmark_etf_is_never_investable(config):
    """Benchmarks are mirrored into the same prices table as the universe, so
    the comparison is drawn on the same dividend-adjusted convention as the
    strategy. That sharing is safe only because membership is decided by the
    EDGAR-derived listing register, which an ETF never enters.

    Asserted rather than assumed. If it ever stopped holding, the strategy
    would quietly become allowed to hold the index it is measured against, and
    a backtest that tracked its benchmark closely would look like a success.
    """
    dates = pd.bdate_range("2020-01-01", "2020-06-30")
    listings = fixtures.listings([{"ticker": "REAL"}])
    prices = fixtures.prices([{"ticker": t, "date": d} for t in ("REAL", "SPY") for d in dates])
    caps = fixtures.market_cap([{"ticker": t, "date": d} for t in ("REAL", "SPY") for d in dates])

    members = universe.investable_on(
        pd.Timestamp("2020-06-30"),
        listings=listings,
        prices=prices,
        market_cap=caps,
        config=config,
    )

    assert "REAL" in members
    assert "SPY" not in members, "an ETF has no CIK and must never enter the universe"
