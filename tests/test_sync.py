"""Tests for the source-to-store wiring.

This module is what was missing while the research log's numbers were being
produced: the mirror in `data/raw` was built by a script that was never
committed, so nothing here could be re-derived. The wiring itself is short, but
two of its properties are load-bearing and neither is obvious from reading it.

The first is order. Prices are fetched for a symbol list that comes from the
listing register, so syncing prices before listings fetches nothing at all --
and reports success while doing it. That is a silent empty mirror, which is the
same failure shape as the universe that quietly went empty for every recent
date (RESEARCH_LOG section 4).

The second is that symbols the price source refuses to serve are surfaced
rather than dropped. They are companies the regulator says existed and Yahoo
will not admit to, which is the survivorship gap this project measures. A gap
that is not reported is a gap that gets forgotten.
"""

from __future__ import annotations

import dataclasses

import pandas as pd
import pytest

from usquant import config as cfg
from usquant.data import schema, sync
from usquant.data.source import FakeSource, SourceError
from usquant.data.store import Store

LISTED = ["AAA", "BBB", "CCC"]


def listings_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ticker": [*LISTED, ""],
            "cik": [f"{i:010d}" for i in range(4)],
            "name": ["A Inc", "B Inc", "C Inc", "Vanished Inc"],
            "exchange": ["NASDAQ", "NASDAQ", "NYSE", "UNKNOWN"],
            "category": "Domestic Common Stock",
            "sector": "",
            "industry": "2834",
            "first_date": pd.Timestamp("2015-01-02"),
            "last_date": pd.Timestamp("2099-12-31"),
            "is_delisted": ["N", "N", "N", "Y"],
        }
    )


def prices_frame(tickers: list[str]) -> pd.DataFrame:
    sessions = pd.bdate_range("2015-01-02", "2015-01-30")
    return pd.DataFrame(
        {
            "ticker": [t for t in tickers for _ in sessions],
            "date": list(sessions) * len(tickers),
            "open": 10.0,
            "high": 10.0,
            "low": 10.0,
            "close": 10.0,
            "close_adj": 10.0,
            "volume": 1_000_000.0,
            "source": "test",
        }
    )


def config_with(benchmarks: tuple[str, ...]) -> cfg.Config:
    base = cfg.load()
    reporting = dataclasses.replace(base.strategy.reporting, benchmarks=benchmarks)
    return dataclasses.replace(
        base, strategy=dataclasses.replace(base.strategy, reporting=reporting)
    )


# ─── Order ────────────────────────────────────────────────────────────────────


def test_dependency_order_is_imposed_not_accepted():
    """Whatever order the command line gives, listings must precede prices."""
    assert sync.order(["prices", "listings"]) == ["listings", "prices"]
    assert sync.order(["prices", "fundamentals", "listings"]) == [
        "listings",
        "fundamentals",
        "prices",
    ]


def test_unknown_tables_are_rejected():
    with pytest.raises(SourceError, match="unknown tables"):
        sync.order(["listings", "nonsense"])


def test_tables_sync_in_dependency_order(tmp_path):
    store = Store(tmp_path / "raw")
    source = FakeSource({"listings": listings_frame(), "prices": prices_frame(LISTED)})
    sync.run(store, ["prices", "listings"], {"listings": source, "prices": source}, full=True)
    assert [call[0] for call in source.calls] == ["listings", "prices"]


def test_a_table_without_an_adapter_fails_loudly(tmp_path):
    store = Store(tmp_path / "raw")
    with pytest.raises(SourceError, match="no adapter is wired"):
        sync.run(store, ["actions"], {}, full=True)


# ─── The symbol list ──────────────────────────────────────────────────────────


def test_prices_refuse_to_run_without_a_listing_register(tmp_path):
    """The failure this prevents is not an error but an empty success: with no
    register there are no symbols, so the fetch returns nothing and the store
    records a clean sync of zero rows."""
    store = Store(tmp_path / "raw")
    with pytest.raises(SourceError, match="listing register is empty"):
        sync.price_tickers(store, cfg.load())


def test_the_symbol_list_is_the_register_plus_benchmarks(tmp_path):
    store = Store(tmp_path / "raw")
    store.write(schema.LISTINGS, listings_frame())
    tickers = sync.price_tickers(store, config_with(("SPY", "RSP")))
    assert set(LISTED).issubset(tickers)
    assert {"SPY", "RSP"}.issubset(tickers)


def test_a_company_with_no_ticker_contributes_no_symbol(tmp_path):
    """Companies the SEC mapping cannot resolve belong in the register -- they
    are the survivorship gap -- but there is nothing to ask a price source for."""
    store = Store(tmp_path / "raw")
    store.write(schema.LISTINGS, listings_frame())
    assert "" not in sync.price_tickers(store, config_with(("SPY",)))


def test_a_benchmark_already_listed_is_not_requested_twice(tmp_path):
    store = Store(tmp_path / "raw")
    store.write(schema.LISTINGS, listings_frame())
    tickers = sync.price_tickers(store, config_with(("AAA",)))
    assert tickers.count("AAA") == 1


# ─── Reporting the gap ────────────────────────────────────────────────────────


class RefusingSource:
    """A price source that serves some symbols and records the rest, as
    YahooSource does for companies that have delisted."""

    def __init__(self, served: list[str], refused: list[str]) -> None:
        self._served = served
        self.unavailable = refused

    def fetch(self, table, since=None):
        from usquant.data.source import coerce

        return coerce(prices_frame(self._served), table)


def test_symbols_the_price_source_refuses_are_reported(tmp_path):
    store = Store(tmp_path / "raw")
    store.write(schema.LISTINGS, listings_frame())
    source = RefusingSource(served=["AAA"], refused=["BBB", "CCC"])

    outcome = sync.run(store, ["prices"], {"prices": source}, full=True)

    assert outcome.unavailable == ["BBB", "CCC"]
    assert "survivorship gap" in outcome.summary()


def test_a_clean_sync_says_nothing_about_a_gap(tmp_path):
    store = Store(tmp_path / "raw")
    store.write(schema.LISTINGS, listings_frame())
    source = RefusingSource(served=LISTED, refused=[])

    outcome = sync.run(store, ["prices"], {"prices": source}, full=True)

    assert outcome.unavailable == []
    assert "survivorship gap" not in outcome.summary()


# ─── Merging into the store ───────────────────────────────────────────────────


def test_sync_writes_through_the_store_and_stamps_state(tmp_path):
    """The store already handles merge, dedup and versioning; this asserts the
    wiring actually goes through it rather than writing parquet on the side."""
    store = Store(tmp_path / "raw")
    source = FakeSource({"listings": listings_frame(), "prices": prices_frame(LISTED)})

    outcome = sync.run(
        store, ["listings", "prices"], {"listings": source, "prices": source}, full=True
    )

    assert store.exists(schema.PRICES)
    assert store.last_synced(schema.PRICES) == pd.Timestamp("2015-01-30")
    assert [r.table for r in outcome.results] == ["listings", "prices"]
    assert outcome.results[1].rows_total == len(prices_frame(LISTED))


# ─── Backfilling symbols the mirror has never held ────────────────────────────


def test_symbols_absent_from_the_mirror_are_flagged_for_backfill(tmp_path):
    store = Store(tmp_path / "raw")
    store.write(schema.PRICES, prices_frame(["AAA"]))
    assert sync.new_symbols(store, ["AAA", "BBB", "SPY"]) == {"BBB", "SPY"}


def test_an_empty_mirror_makes_every_symbol_a_backfill(tmp_path):
    store = Store(tmp_path / "raw")
    assert sync.new_symbols(store, ["AAA", "BBB"]) == {"AAA", "BBB"}
