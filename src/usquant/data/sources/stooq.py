"""Stooq: free end-of-day US prices.

Two ways in, because Stooq offers a bulk archive and a per-symbol endpoint and
they suit different jobs.

**Bulk.** Stooq publishes the whole US daily history as one archive, roughly
30 years and several hundred megabytes. It is the only practical way to seed
the store. The download sits behind a CAPTCHA, so it cannot be automated; this
adapter reads an archive you have already downloaded rather than pretending
otherwise. Once a quarter by hand is a reasonable cadence for history that
does not change.

**Per symbol.** There used to be a CSV endpoint at `/q/d/l/` that answered
without a CAPTCHA. As of August 2026 it serves a JavaScript proof-of-work
challenge instead, returning HTTP 200 with an HTML body, so it is no longer
usable from a plain HTTP client. No adapter for it is shipped here: a source
that always returns nothing is worse than an absent one, because it looks like
a bug in the caller. If the challenge is ever lifted, the archive parser below
already handles the CSV shape.

One important limitation, and the reason `usquant.data.coverage` exists:
Stooq's US coverage is good but not survivorship-bias free. Companies that
delisted years ago are patchy or absent. Do not read a clean parse here as a
clean universe.

Adjustment: Stooq's ASCII archive carries split-adjusted prices. Dividends are
not reflected, so `close_adj` from this source understates total return. Where
that matters, the Yahoo adapter supplies a dividend-adjusted series and is
preferred; see `usquant.data.sources.yahoo`.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd

from usquant.data import schema
from usquant.data.source import SourceError, coerce, empty

SYMBOL_URL = "https://stooq.com/q/d/l/"
BULK_PAGE = "https://stooq.com/db/h/"

SOURCE_NAME = "stooq"

# Stooq names US symbols `aapl.us`. Class shares use a dash where the US
# convention uses a dot or hyphen: BRK.B is `brk-b.us`.
US_SUFFIX = ".us"


def to_stooq_symbol(ticker: str) -> str:
    return f"{ticker.strip().lower().replace('.', '-')}{US_SUFFIX}"


def from_stooq_symbol(symbol: str) -> str:
    stem = symbol.strip().lower()
    if stem.endswith(US_SUFFIX):
        stem = stem[: -len(US_SUFFIX)]
    return stem.replace("-", ".").upper()


class StooqArchiveSource:
    """Reads a Stooq bulk archive already downloaded to disk.

    The archive is a ZIP of per-symbol CSV files under nested exchange
    directories. Only US daily data is read.

    Args:
        archive: Path to the downloaded ZIP, or to a directory of extracted
            CSV files.
        tickers: Restrict to these symbols. Reading all of them takes a while,
            and a run usually only needs the investable universe.
    """

    def __init__(self, archive: Path, *, tickers: list[str] | None = None) -> None:
        self.archive = Path(archive)
        if not self.archive.exists():
            raise SourceError(
                f"no Stooq archive at {self.archive}. Download the US daily ASCII archive "
                f"from {BULK_PAGE} -- it is CAPTCHA-gated, so this cannot be automated -- "
                f"and point this adapter at the file."
            )
        self.wanted = {t.upper() for t in tickers} if tickers else None

    def fetch(self, table: schema.Table, since: pd.Timestamp | None = None) -> pd.DataFrame:
        if table.key != schema.PRICES.key:
            raise SourceError(f"StooqArchiveSource does not provide {table.key!r}")

        frames = [
            frame
            for name, body in self._members()
            if (frame := self._parse_member(name, body, since)) is not None
        ]
        if not frames:
            return empty(schema.PRICES)
        return coerce(pd.concat(frames, ignore_index=True), schema.PRICES)

    def _members(self):
        """Yield (filename, bytes) for every CSV in the archive or directory."""
        if self.archive.is_dir():
            for path in sorted(self.archive.rglob("*.txt")) + sorted(self.archive.rglob("*.csv")):
                yield path.name, path.read_bytes()
            return

        with zipfile.ZipFile(self.archive) as zf:
            for info in zf.infolist():
                if info.is_dir() or not info.filename.lower().endswith((".txt", ".csv")):
                    continue
                yield Path(info.filename).name, zf.read(info)

    def _parse_member(
        self, filename: str, body: bytes, since: pd.Timestamp | None
    ) -> pd.DataFrame | None:
        ticker = from_stooq_symbol(Path(filename).stem)
        if self.wanted is not None and ticker not in self.wanted:
            return None
        frame = _parse_csv(body, ticker)
        if frame is None or frame.empty:
            return None
        if since is not None:
            frame = frame.loc[frame["date"] >= pd.Timestamp(since)]
        return frame if not frame.empty else None


def _parse_csv(body: bytes, ticker: str) -> pd.DataFrame | None:
    """Parse one Stooq CSV into canonical price rows.

    Stooq answers an unknown symbol with a short body rather than an HTTP
    error, so the shape is checked rather than the status code.
    """
    text = body.decode("utf-8", errors="replace").strip()
    if not text or "Date" not in text.split("\n", 1)[0]:
        return None

    frame = pd.read_csv(io.StringIO(text))
    required = {"Date", "Open", "High", "Low", "Close", "Volume"}
    if not required.issubset(frame.columns):
        return None

    out = pd.DataFrame(
        {
            "ticker": ticker,
            "date": pd.to_datetime(frame["Date"], errors="coerce"),
            "open": pd.to_numeric(frame["Open"], errors="coerce"),
            "high": pd.to_numeric(frame["High"], errors="coerce"),
            "low": pd.to_numeric(frame["Low"], errors="coerce"),
            "close": pd.to_numeric(frame["Close"], errors="coerce"),
            "volume": pd.to_numeric(frame["Volume"], errors="coerce"),
            "source": SOURCE_NAME,
        }
    )
    # Stooq's archive is split-adjusted but not dividend-adjusted, so the two
    # price columns coincide here. Naming them separately keeps the downstream
    # rule -- returns on close_adj, screens on close -- intact regardless of
    # which source filled the row.
    out["close_adj"] = out["close"]
    return out.dropna(subset=["date", "close"]).reset_index(drop=True)
