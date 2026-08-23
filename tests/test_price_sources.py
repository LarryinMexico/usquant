"""Tests for the price adapters.

No network. Stooq is exercised against real ZIP archives and real CSV bodies;
Yahoo against the frame shapes yfinance actually returns.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd
import pytest

from usquant.data import schema
from usquant.data.source import SourceError
from usquant.data.sources import stooq, yahoo

CSV = "Date,Open,High,Low,Close,Volume\n2024-01-02,10.0,11.0,9.5,10.5,1000\n2024-01-03,10.5,12.0,10.0,11.5,2000\n"


def write_archive(path: Path, members: dict[str, str]) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        for name, body in members.items():
            zf.writestr(name, body)
    return path


# ─── Symbol conventions ───────────────────────────────────────────────────────


def test_symbol_conversion_roundtrips():
    """Stooq writes class shares with a hyphen and a .us suffix. Getting this
    wrong loses exactly the large caps a $2B universe is full of."""
    assert stooq.to_stooq_symbol("AAPL") == "aapl.us"
    assert stooq.to_stooq_symbol("BRK.B") == "brk-b.us"
    assert stooq.from_stooq_symbol("brk-b.us") == "BRK.B"
    assert stooq.from_stooq_symbol("aapl.us") == "AAPL"


def test_yahoo_symbol_conversion():
    assert yahoo._to_yahoo("BRK.B") == "BRK-B"
    assert yahoo._to_yahoo("aapl") == "AAPL"


# ─── Stooq archive ────────────────────────────────────────────────────────────


def test_archive_reads_symbols(tmp_path):
    path = write_archive(tmp_path / "d_us.zip", {"data/daily/us/aapl.us.txt": CSV})
    frame = stooq.StooqArchiveSource(path).fetch(schema.PRICES)

    assert list(frame["ticker"].unique()) == ["AAPL"]
    assert len(frame) == 2
    assert frame["close"].iloc[-1] == pytest.approx(11.5)


def test_archive_output_conforms_to_the_schema(tmp_path):
    path = write_archive(tmp_path / "d_us.zip", {"aapl.us.txt": CSV})
    frame = stooq.StooqArchiveSource(path).fetch(schema.PRICES)
    assert list(frame.columns) == list(schema.PRICES.columns)


def test_archive_records_which_source_filled_each_row(tmp_path):
    """Rows carry their provenance, so a mixed store can be audited later --
    which matters because the two sources adjust differently."""
    path = write_archive(tmp_path / "d_us.zip", {"aapl.us.txt": CSV})
    frame = stooq.StooqArchiveSource(path).fetch(schema.PRICES)
    assert set(frame["source"]) == {"stooq"}


def test_archive_restricts_to_requested_tickers(tmp_path):
    path = write_archive(
        tmp_path / "d_us.zip",
        {"aapl.us.txt": CSV, "msft.us.txt": CSV, "tsla.us.txt": CSV},
    )
    frame = stooq.StooqArchiveSource(path, tickers=["AAPL", "TSLA"]).fetch(schema.PRICES)
    assert set(frame["ticker"]) == {"AAPL", "TSLA"}


def test_archive_since_filter(tmp_path):
    path = write_archive(tmp_path / "d_us.zip", {"aapl.us.txt": CSV})
    frame = stooq.StooqArchiveSource(path).fetch(schema.PRICES, since=pd.Timestamp("2024-01-03"))
    assert len(frame) == 1
    assert frame["date"].iloc[0] == pd.Timestamp("2024-01-03")


def test_archive_can_read_an_extracted_directory(tmp_path):
    folder = tmp_path / "extracted" / "us"
    folder.mkdir(parents=True)
    (folder / "aapl.us.txt").write_text(CSV)

    frame = stooq.StooqArchiveSource(tmp_path / "extracted").fetch(schema.PRICES)
    assert list(frame["ticker"].unique()) == ["AAPL"]


def test_missing_archive_explains_the_captcha(tmp_path):
    """The bulk download cannot be automated. The error has to say so, or the
    next person assumes it is a bug."""
    with pytest.raises(SourceError, match="CAPTCHA-gated"):
        stooq.StooqArchiveSource(tmp_path / "absent.zip")


def test_corrupt_member_is_skipped_not_fatal(tmp_path):
    """One bad file in an archive of thousands must not abort the load."""
    path = write_archive(
        tmp_path / "d_us.zip",
        {"aapl.us.txt": CSV, "junk.us.txt": "not a csv at all"},
    )
    frame = stooq.StooqArchiveSource(path).fetch(schema.PRICES)
    assert set(frame["ticker"]) == {"AAPL"}


def test_empty_archive_returns_conforming_empty_frame(tmp_path):
    path = write_archive(tmp_path / "d_us.zip", {})
    frame = stooq.StooqArchiveSource(path).fetch(schema.PRICES)
    assert frame.empty
    assert list(frame.columns) == list(schema.PRICES.columns)


def test_archive_rejects_tables_it_does_not_serve(tmp_path):
    path = write_archive(tmp_path / "d_us.zip", {"aapl.us.txt": CSV})
    with pytest.raises(SourceError, match="does not provide"):
        stooq.StooqArchiveSource(path).fetch(schema.FUNDAMENTALS)


# ─── Yahoo frame shapes ───────────────────────────────────────────────────────


def yahoo_frame(adjusted: bool = True) -> pd.DataFrame:
    index = pd.to_datetime(["2024-01-02", "2024-01-03"])
    columns = {
        "Open": [10.0, 10.5],
        "High": [11.0, 12.0],
        "Low": [9.5, 10.0],
        "Close": [10.5, 11.5],
        "Volume": [1000, 2000],
    }
    if adjusted:
        # Adjusted below raw: a dividend has been paid.
        columns["Adj Close"] = [10.0, 11.0]
    return pd.DataFrame(columns, index=index)


def test_yahoo_keeps_raw_and_adjusted_close_apart():
    """The distinction is load-bearing: returns use adjusted, price screens use
    raw. Collapsing them reintroduces the exact defect that dominated the old
    Taiwan project."""
    frame = yahoo._extract(yahoo_frame(), "AAPL", "AAPL")

    assert frame["close"].iloc[0] == pytest.approx(10.5)
    assert frame["close_adj"].iloc[0] == pytest.approx(10.0)


def test_yahoo_handles_the_multi_symbol_frame_shape():
    single = yahoo_frame()
    multi = pd.concat({"AAPL": single, "MSFT": single}, axis=1)

    frame = yahoo._extract(multi, "AAPL", "AAPL")
    assert len(frame) == 2
    assert set(frame["ticker"]) == {"AAPL"}


def test_yahoo_falls_back_when_adjusted_close_is_absent():
    """If yfinance stops supplying Adj Close, losing dividends beats crashing
    the run -- but the columns must still both exist."""
    frame = yahoo._extract(yahoo_frame(adjusted=False), "AAPL", "AAPL")
    assert frame["close_adj"].iloc[0] == pytest.approx(10.5)


def test_yahoo_returns_none_for_an_unknown_symbol():
    multi = pd.concat({"MSFT": yahoo_frame()}, axis=1)
    assert yahoo._extract(multi, "AAPL", "AAPL") is None


# ─── Chaining ─────────────────────────────────────────────────────────────────


class StubSource:
    def __init__(self, frame: pd.DataFrame) -> None:
        self.frame = frame
        self.calls = 0

    def fetch(self, table, since=None):
        self.calls += 1
        return self.frame


def price_rows(ticker: str) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ticker": [ticker],
            "date": [pd.Timestamp("2024-01-02")],
            "open": [10.0],
            "high": [11.0],
            "low": [9.0],
            "close": [10.5],
            "close_adj": [10.5],
            "volume": [1000.0],
            "source": ["stub"],
        }
    )


def test_chain_fills_gaps_left_by_the_first_source():
    primary = StubSource(price_rows("AAPL"))
    fallback = StubSource(pd.concat([price_rows("AAPL"), price_rows("MSFT")]))

    frame = yahoo.ChainedPriceSource(primary, fallback).fetch(schema.PRICES)
    assert set(frame["ticker"]) == {"AAPL", "MSFT"}


def test_chain_does_not_let_a_later_source_overwrite_an_earlier_one():
    """Precedence has to be deterministic. The two sources adjust differently,
    so silently mixing them within one ticker would make its return series
    inconsistent with itself."""
    primary_rows = price_rows("AAPL").assign(source="stooq", close_adj=10.5)
    fallback_rows = price_rows("AAPL").assign(source="yahoo", close_adj=9.9)

    frame = yahoo.ChainedPriceSource(StubSource(primary_rows), StubSource(fallback_rows)).fetch(
        schema.PRICES
    )

    assert len(frame) == 1
    assert frame["source"].iloc[0] == "stooq"


def test_chain_requires_at_least_one_source():
    with pytest.raises(SourceError, match="at least one"):
        yahoo.ChainedPriceSource()


# ─── Incremental sync must not stub out a new symbol ──────────────────────────


class RecordingDownloader:
    """Stands in for yfinance.download, recording the window each call asks for."""

    def __init__(self) -> None:
        self.calls: list[tuple[tuple[str, ...], str]] = []

    def download(self, tickers, start, **kwargs):
        self.calls.append((tuple(tickers), start))
        return pd.DataFrame()


def test_a_new_symbol_is_fetched_from_the_beginning_not_from_the_increment(monkeypatch):
    """The silent failure this prevents: on an incremental sync a symbol being
    added would be asked for only the sessions since the last run. Two days of
    history is a plausible-looking amount of data for a recent listing, so
    nothing downstream complains -- the name simply fails every trailing factor
    and the minimum-history screen for the next year.
    """
    import sys
    import types

    recorder = RecordingDownloader()
    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(download=recorder.download))

    source = yahoo.YahooSource(["OLD", "NEW"], start="2015-01-01", batch_size=10, backfill={"NEW"})
    source.fetch(schema.PRICES, since=pd.Timestamp("2026-08-20"))

    windows = dict((symbols, start) for symbols, start in recorder.calls)
    assert windows[("OLD",)] == "2026-08-20"
    assert windows[("NEW",)] == "2015-01-01"


def test_without_a_backfill_set_every_symbol_takes_the_increment(monkeypatch):
    import sys
    import types

    recorder = RecordingDownloader()
    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(download=recorder.download))

    source = yahoo.YahooSource(["OLD", "ALSO_OLD"], start="2015-01-01", batch_size=10)
    source.fetch(schema.PRICES, since=pd.Timestamp("2026-08-20"))

    assert {start for _, start in recorder.calls} == {"2026-08-20"}
