"""Tests for the local Sharadar mirror."""

from __future__ import annotations

import pandas as pd
import pytest

from tests import fixtures
from usquant.data import schema
from usquant.data.client import FakeSharadarClient, SharadarError, coerce
from usquant.data.store import Store


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "raw")


def test_read_unsynced_table_returns_conforming_empty_frame(store):
    frame = store.read(schema.SEP)
    assert frame.empty
    assert list(frame.columns) == list(schema.SEP.columns)


def test_full_sync_stores_rows(store):
    client = FakeSharadarClient(
        {schema.SEP.name: fixtures.sep(fixtures.daily_series("AAA", "2020-01-01", 10))}
    )
    result = store.sync(client, schema.SEP)

    assert result.was_full_sync
    assert result.rows_total == 10
    assert len(store.read(schema.SEP)) == 10


def test_incremental_sync_requests_only_new_rows(store):
    first = fixtures.sep(fixtures.daily_series("AAA", "2020-01-01", 5))
    client = FakeSharadarClient({schema.SEP.name: first})
    store.sync(client, schema.SEP)

    # A later batch, tagged as updated after the first sync.
    later = fixtures.sep(fixtures.daily_series("AAA", "2020-01-08", 5))
    client = FakeSharadarClient({schema.SEP.name: pd.concat([first, later])})
    result = store.sync(client, schema.SEP)

    assert not result.was_full_sync
    assert result.since is not None
    # Only the new rows crossed the wire, but the store holds everything.
    assert result.rows_fetched < 10
    assert result.rows_total == 10


def test_incremental_sync_overlaps_by_a_day(store):
    """`lastupdated` is date-granular, so a strict boundary would drop rows
    updated later on the same day as the previous sync."""
    client = FakeSharadarClient(
        {schema.SEP.name: fixtures.sep(fixtures.daily_series("AAA", "2020-01-01", 5))}
    )
    store.sync(client, schema.SEP)
    last = store.last_synced(schema.SEP)

    store.sync(client, schema.SEP)
    _, requested_since = client.calls[-1]
    assert requested_since == last - pd.Timedelta(days=1)


def test_restatement_replaces_the_earlier_row(store):
    """Sharadar reissues a row with corrected figures and a newer
    `lastupdated`. Storage keeps the latest; point-in-time correctness is a
    query concern, handled by filtering on datekey."""
    original = fixtures.sf1(
        [
            {
                "ticker": "AAA",
                "reportperiod": "2020-03-31",
                "datekey": "2020-05-15",
                "eps": 1.00,
                "lastupdated": "2020-05-15",
            }
        ]
    )
    revised = fixtures.sf1(
        [
            {
                "ticker": "AAA",
                "reportperiod": "2020-03-31",
                "datekey": "2020-05-15",
                "eps": 0.80,
                "lastupdated": "2020-08-01",
            }
        ]
    )

    store.sync(FakeSharadarClient({schema.SF1.name: original}), schema.SF1)
    store.sync(
        FakeSharadarClient({schema.SF1.name: pd.concat([original, revised])}),
        schema.SF1,
        full=True,
    )

    stored = store.read(schema.SF1)
    assert len(stored) == 1
    assert stored["eps"].iloc[0] == pytest.approx(0.80)


def test_non_incremental_table_always_fully_refetched(store):
    client = FakeSharadarClient({schema.TICKERS.name: fixtures.tickers([{"ticker": "AAA"}])})
    store.sync(client, schema.TICKERS)
    store.sync(client, schema.TICKERS)

    assert all(since is None for _, since in client.calls)


def test_missing_upstream_column_is_an_error():
    """A renamed or dropped column must fail at sync, not silently produce
    absent factor values months later."""
    broken = fixtures.sep(fixtures.daily_series("AAA", "2020-01-01", 3)).drop(columns=["closeadj"])
    with pytest.raises(SharadarError, match="closeadj"):
        coerce(broken, schema.SEP)


def test_sync_state_survives_reopening(tmp_path):
    root = tmp_path / "raw"
    client = FakeSharadarClient(
        {schema.SEP.name: fixtures.sep(fixtures.daily_series("AAA", "2020-01-01", 5))}
    )
    Store(root).sync(client, schema.SEP)

    reopened = Store(root)
    assert reopened.last_synced(schema.SEP) is not None
    assert len(reopened.read(schema.SEP)) == 5


def test_query_exposes_tables_to_sql(store):
    store.write(schema.SEP, fixtures.sep(fixtures.daily_series("AAA", "2020-01-01", 4)))
    store.write(schema.TICKERS, fixtures.tickers([{"ticker": "AAA", "sector": "Energy"}]))

    result = store.query(
        "SELECT t.sector, count(*) AS n FROM sep s JOIN tickers t USING (ticker) GROUP BY 1"
    )
    assert result["sector"].iloc[0] == "Energy"
    assert result["n"].iloc[0] == 4
