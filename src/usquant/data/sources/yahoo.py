"""Yahoo Finance prices, via yfinance.

Used as the fallback and the dividend-adjusted source. Stooq's archive is
split-adjusted only, so total return needs Yahoo's adjusted close; Yahoo in
turn cannot seed thirty years of history for thousands of names without a very
long afternoon, which is what the Stooq archive is for.

Two cautions, both worth keeping in view rather than in a footnote:

- **Yahoo removes delisted companies.** A name that went bankrupt in 2021 is
  simply absent, which is the survivorship gap this project measures rather
  than pretends away. Symbols that return nothing are recorded in
  `unavailable` instead of being silently dropped.
- **There is no supported API.** yfinance scrapes. It works well and is widely
  used, but it can break without notice, and a run that suddenly returns
  nothing is more likely a Yahoo change than a market event. The quality gate
  is what catches that.
"""

from __future__ import annotations

import pandas as pd

from usquant.data import schema
from usquant.data.source import SourceError, coerce, empty

SOURCE_NAME = "yahoo"


class YahooSource:
    """Fetches daily prices for a list of tickers.

    Args:
        tickers: Symbols to fetch, in normal US notation (BRK.B, not BRK-B).
        start: Earliest date to request.
        batch_size: Symbols per download call. yfinance batches internally;
            smaller batches isolate a failure to fewer names.
        backfill: Symbols to fetch from `start` even on an incremental sync.

    On `backfill`, because the failure it prevents is silent: an incremental
    sync asks for sessions after the last one stored, which is right for
    symbols already in the mirror and wrong for a symbol being added. A ticker
    that first appears in the register today would otherwise arrive with two
    days of history, pass every quality check -- two days is a plausible
    amount of data for a new listing -- and then fail every trailing factor and
    the minimum-history screen for a year. The caller knows which symbols are
    new; this class does not, so it has to be told.
    """

    def __init__(
        self,
        tickers: list[str],
        *,
        start: pd.Timestamp | str = "2000-01-01",
        batch_size: int = 100,
        backfill: set[str] | None = None,
    ) -> None:
        self.tickers = list(tickers)
        self.start = pd.Timestamp(start)
        self.batch_size = batch_size
        self.backfill = set(backfill or ())
        self.unavailable: list[str] = []

    def fetch(self, table: schema.Table, since: pd.Timestamp | None = None) -> pd.DataFrame:
        if table.key != schema.PRICES.key:
            raise SourceError(f"YahooSource does not provide {table.key!r}")

        try:
            import yfinance
        except ImportError as exc:  # pragma: no cover - declared dependency
            raise SourceError("yfinance is not installed; run `uv sync --all-extras`") from exc

        incremental = max(self.start, pd.Timestamp(since)) if since is not None else self.start

        # Symbols already in the mirror need only the increment; symbols being
        # added need everything, or they arrive with a stub of recent history.
        known = [t for t in self.tickers if t not in self.backfill]
        new = [t for t in self.tickers if t in self.backfill]

        self.unavailable = []
        frames = []
        for symbols, from_date in ((known, incremental), (new, self.start)):
            for batch in _batched(symbols, self.batch_size):
                frames.extend(self._fetch_batch(yfinance, batch, from_date))

        if not frames:
            return empty(schema.PRICES)
        return coerce(pd.concat(frames, ignore_index=True), schema.PRICES)

    def _fetch_batch(self, yfinance, batch: list[str], start: pd.Timestamp) -> list[pd.DataFrame]:
        raw = yfinance.download(
            [_to_yahoo(t) for t in batch],
            start=start.strftime("%Y-%m-%d"),
            # Keep the raw close as well as the adjusted one. The distinction
            # is load-bearing: returns use adjusted, price screens use raw.
            auto_adjust=False,
            actions=False,
            progress=False,
            group_by="ticker",
            threads=True,
        )
        if raw is None or raw.empty:
            self.unavailable.extend(batch)
            return []

        frames = []
        for ticker in batch:
            frame = _extract(raw, _to_yahoo(ticker), ticker)
            if frame is None or frame.empty:
                self.unavailable.append(ticker)
                continue
            frames.append(frame)
        return frames


def _to_yahoo(ticker: str) -> str:
    """Yahoo writes class shares with a hyphen: BRK.B becomes BRK-B."""
    return ticker.strip().upper().replace(".", "-")


def _batched(items: list[str], size: int):
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _extract(raw: pd.DataFrame, yahoo_symbol: str, ticker: str) -> pd.DataFrame | None:
    """Pull one symbol out of a yfinance download.

    The frame is multi-indexed by (ticker, field) for several symbols and flat
    for one, so both shapes are handled.
    """
    if isinstance(raw.columns, pd.MultiIndex):
        if yahoo_symbol not in raw.columns.get_level_values(0):
            return None
        frame = raw[yahoo_symbol]
    else:
        frame = raw

    required = {"Open", "High", "Low", "Close", "Volume"}
    if not required.issubset(frame.columns):
        return None

    # With auto_adjust=False yfinance supplies "Adj Close"; if a future version
    # stops doing so, fall back to Close and accept the loss of dividends
    # rather than crash the run.
    adjusted = frame["Adj Close"] if "Adj Close" in frame.columns else frame["Close"]
    # An adjusted close is the raw close times a strictly positive factor, so a
    # zero or negative one is not a cheap price -- it is a broken adjustment,
    # and Yahoo does emit them. Left alone it yields an infinite return, which
    # then dominates every cross-sectional statistic downstream. Missing is the
    # honest value: the raw close is still good, so the row stays and only the
    # return is undefined.
    adjusted = pd.to_numeric(adjusted, errors="coerce")
    adjusted = adjusted.where(adjusted > 0)

    out = pd.DataFrame(
        {
            "ticker": ticker,
            "date": pd.to_datetime(frame.index),
            "open": pd.to_numeric(frame["Open"], errors="coerce"),
            "high": pd.to_numeric(frame["High"], errors="coerce"),
            "low": pd.to_numeric(frame["Low"], errors="coerce"),
            "close": pd.to_numeric(frame["Close"], errors="coerce"),
            "close_adj": adjusted,
            "volume": pd.to_numeric(frame["Volume"], errors="coerce"),
            "source": SOURCE_NAME,
        }
    )
    return out.dropna(subset=["date", "close"]).reset_index(drop=True)


class ChainedPriceSource:
    """Tries sources in order, filling gaps rather than overwriting.

    The intended arrangement is the Stooq archive first, for breadth and
    history, then Yahoo for names it lacks and for dividend adjustment.
    A ticker already covered by an earlier source is not refetched.
    """

    def __init__(self, *sources) -> None:
        if not sources:
            raise SourceError("ChainedPriceSource needs at least one source")
        self.sources = sources

    def fetch(self, table: schema.Table, since: pd.Timestamp | None = None) -> pd.DataFrame:
        if table.key != schema.PRICES.key:
            raise SourceError(f"ChainedPriceSource does not provide {table.key!r}")

        collected: list[pd.DataFrame] = []
        seen: set[str] = set()
        for source in self.sources:
            frame = source.fetch(table, since=since)
            if frame.empty:
                continue
            fresh = frame.loc[~frame["ticker"].isin(seen)]
            if fresh.empty:
                continue
            collected.append(fresh)
            seen.update(fresh["ticker"].unique())

        if not collected:
            return empty(schema.PRICES)
        return coerce(pd.concat(collected, ignore_index=True), schema.PRICES)
