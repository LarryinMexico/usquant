"""Tests for the local canonical-table mirror."""

from __future__ import annotations

import pandas as pd
import pytest

from tests import fixtures
from usquant.data import schema
from usquant.data.source import FakeSource, SourceError, coerce
from usquant.data.store import Store


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "raw")


def test_read_unsynced_table_returns_conforming_empty_frame(store):
    frame = store.read(schema.PRICES)
    assert frame.empty
    assert list(frame.columns) == list(schema.PRICES.columns)


def test_full_sync_stores_rows(store):
    source = FakeSource(
        {schema.PRICES.key: fixtures.prices(fixtures.price_series("AAA", "2020-01-01", 10))}
    )
    result = store.sync(source, schema.PRICES)

    assert result.was_full_sync
    assert result.rows_total == 10
    assert len(store.read(schema.PRICES)) == 10


def test_incremental_sync_requests_only_new_rows(store):
    first = fixtures.prices(fixtures.price_series("AAA", "2020-01-01", 5))
    store.sync(FakeSource({schema.PRICES.key: first}), schema.PRICES)

    later = fixtures.prices(fixtures.price_series("AAA", "2020-01-08", 5))
    source = FakeSource({schema.PRICES.key: pd.concat([first, later])})
    result = store.sync(source, schema.PRICES)

    assert not result.was_full_sync
    assert result.since is not None
    # Only the new sessions crossed the wire, but the store holds everything.
    assert result.rows_fetched < 10
    assert result.rows_total == 10


def test_incremental_sync_overlaps_by_a_day(store):
    """Version stamps are date-granular, so a strict boundary could drop rows
    stamped later on the same day as the previous sync."""
    source = FakeSource(
        {schema.PRICES.key: fixtures.prices(fixtures.price_series("AAA", "2020-01-01", 5))}
    )
    store.sync(source, schema.PRICES)
    last = store.last_synced(schema.PRICES)

    store.sync(source, schema.PRICES)
    _, requested_since = source.calls[-1]
    assert requested_since == last - pd.Timedelta(days=1)


def test_reingesting_the_same_filing_does_not_duplicate_it(store):
    """A fetch window overlapping stored data must not double-count. The
    accession number identifies a filing uniquely."""
    filing = fixtures.fundamentals(
        [
            {
                "ticker": "AAA",
                "period_end": "2020-03-31",
                "filed": "2020-05-15",
                "accession": "0001-20-000001",
            }
        ]
    )
    source = FakeSource({schema.FUNDAMENTALS.key: filing})

    store.sync(source, schema.FUNDAMENTALS)
    store.sync(source, schema.FUNDAMENTALS, full=True)

    assert len(store.read(schema.FUNDAMENTALS)) == 1


def test_a_restatement_is_stored_alongside_the_original(store):
    """Both filings must survive. Overwriting the original would make a query
    as of July return figures that were not published until November, which is
    precisely the leak the point-in-time module prevents."""
    original = fixtures.fundamentals(
        [
            {
                "ticker": "AAA",
                "period_end": "2020-03-31",
                "filed": "2020-05-15",
                "accession": "0001-20-000001",
                "net_income": 100.0,
            }
        ]
    )
    restated = fixtures.fundamentals(
        [
            {
                "ticker": "AAA",
                "period_end": "2020-03-31",
                "filed": "2020-11-10",
                "form": "10-Q/A",
                "accession": "0001-20-000002",
                "net_income": 80.0,
            }
        ]
    )

    store.sync(
        FakeSource({schema.FUNDAMENTALS.key: pd.concat([original, restated])}),
        schema.FUNDAMENTALS,
    )

    stored = store.read(schema.FUNDAMENTALS)
    assert len(stored) == 2, "the restatement replaced the original instead of joining it"
    assert set(stored["net_income"]) == {100.0, 80.0}


def test_non_incremental_table_always_fully_refetched(store):
    source = FakeSource({schema.LISTINGS.key: fixtures.listings([{"ticker": "AAA"}])})
    store.sync(source, schema.LISTINGS)
    store.sync(source, schema.LISTINGS)

    assert all(since is None for _, since in source.calls)


def test_missing_upstream_column_is_an_error():
    """A renamed or dropped column must fail at ingest, not silently produce
    absent factor values months later."""
    broken = fixtures.prices(fixtures.price_series("AAA", "2020-01-01", 3)).drop(
        columns=["close_adj"]
    )
    with pytest.raises(SourceError, match="close_adj"):
        coerce(broken, schema.PRICES)


def test_sync_state_survives_reopening(tmp_path):
    root = tmp_path / "raw"
    source = FakeSource(
        {schema.PRICES.key: fixtures.prices(fixtures.price_series("AAA", "2020-01-01", 5))}
    )
    Store(root).sync(source, schema.PRICES)

    reopened = Store(root)
    assert reopened.last_synced(schema.PRICES) is not None
    assert len(reopened.read(schema.PRICES)) == 5


def test_query_exposes_tables_to_sql(store):
    store.write(schema.PRICES, fixtures.prices(fixtures.price_series("AAA", "2020-01-01", 4)))
    store.write(schema.LISTINGS, fixtures.listings([{"ticker": "AAA", "sector": "Energy"}]))

    result = store.query(
        "SELECT l.sector, count(*) AS n FROM prices p JOIN listings l USING (ticker) GROUP BY 1"
    )
    assert result["sector"].iloc[0] == "Energy"
    assert result["n"].iloc[0] == 4
