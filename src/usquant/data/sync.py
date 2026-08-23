"""Wiring sources to the store.

The store knows how to merge a fetch into a table, and each adapter knows how
to produce one. What was missing until now was the part that says which
adapter serves which table, in what order, over what date range -- so the
mirror in `data/raw` was built by a script that no longer exists and could not
be rebuilt from the repository.

Three things this module is deliberately responsible for:

- **Order.** Prices are fetched for a list of symbols, and that list comes from
  the listing register. Syncing prices before listings fetches nothing and
  reports success, which is the worst possible outcome. The order is fixed
  here, not left to the order arguments arrive on the command line.
- **Backfilling symbols that are new to the mirror.** An incremental sync
  asks each source for what changed since last time, which is right for a
  symbol already stored and wrong for one being added -- it would arrive
  holding only the increment. Which symbols are new is a fact about the store,
  so it is established here and handed to the adapter.
- **Naming the survivorship gap.** `YahooSource` records the symbols it could
  not serve. Those are companies the register says existed and the price
  source will not admit to; they are the measured gap this project exists to
  be honest about. They are returned and reported, never dropped.
- **Keeping the date range out of the strategy configuration.** `start` and
  `end` bound the local mirror. They are operational -- a longer mirror does
  not change what the strategy does -- so they are arguments rather than YAML
  parameters. Anything that *does* change the strategy stays in
  `config/strategy.yaml`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from usquant.config import Config
from usquant.data import schema
from usquant.data.source import Source, SourceError
from usquant.data.store import Store, SyncResult

# Dependency order, not preference: `prices` needs the symbol list that
# `listings` produces.
# `insider` follows `listings` because issuer CIKs resolve to tickers through
# the register; a ticker on the filing itself is the one that gets reused.
TABLE_ORDER: tuple[str, ...] = ("listings", "fundamentals", "prices", "insider")

# Earliest session the mirror covers by default. Coverage of the listed
# universe decays going back in time (see docs/RESEARCH_LOG.md section 1), so
# reaching further back makes the data worse, not better.
DEFAULT_START = "2015-01-01"


@dataclass
class SyncOutcome:
    results: list[SyncResult] = field(default_factory=list)
    unavailable: list[str] = field(default_factory=list)

    def summary(self) -> str:
        lines = [
            f"  {r.table:<14} {r.rows_fetched:>10,} fetched  {r.rows_total:>10,} total  "
            f"{'full' if r.was_full_sync else f'since {r.since:%Y-%m-%d}'}"
            for r in self.results
        ]
        if self.unavailable:
            lines.append("")
            lines.append(
                f"  {len(self.unavailable)} listed symbols returned no prices. "
                f"This is the survivorship gap, not a transient failure: free price "
                f"sources drop companies that have delisted. See usquant.data.coverage."
            )
        return "\n".join(lines)


def order(keys: list[str]) -> list[str]:
    """Requested tables in dependency order, unknown ones rejected."""
    unknown = [k for k in keys if k not in schema.ALL_TABLES]
    if unknown:
        raise SourceError(f"unknown tables {unknown}; known: {sorted(schema.ALL_TABLES)}")
    known = [k for k in TABLE_ORDER if k in keys]
    # Tables with no adapter yet are still valid schema keys; keep them last so
    # the failure is about the missing adapter rather than about ordering.
    return known + [k for k in keys if k not in TABLE_ORDER]


def price_tickers(store: Store, config: Config) -> list[str]:
    """Symbols to request prices for: the listing register plus benchmarks.

    Benchmarks are ETFs and have no CIK, so they never enter the register and
    never enter the investable universe. They ride along in the same table so
    the comparison in every report is drawn on the same price convention as the
    strategy it judges.
    """
    listings = store.read(schema.LISTINGS)
    if listings.empty:
        raise SourceError(
            "the listing register is empty, so there is no symbol list to fetch prices for. "
            "Run `usquant sync listings` first -- it is what decides which companies existed."
        )

    tickers = listings["ticker"].dropna().astype(str).str.strip()
    tickers = sorted({t for t in tickers if t})
    benchmarks = [b for b in config.strategy.reporting.benchmarks if b not in set(tickers)]
    return tickers + benchmarks


def cik_to_ticker(store: Store) -> pd.Series:
    """The listing register as a CIK-to-ticker map.

    CIK is the stable key. A ticker is reassigned when a company dies and its
    successor takes the symbol, which is the BBBY case `quality.check_ticker_reuse`
    exists to catch; a CIK belongs to one company forever.
    """
    listings = store.read(schema.LISTINGS)
    if listings.empty:
        return pd.Series(dtype="object")
    resolved = listings.loc[listings["ticker"].astype(str).str.len() > 0]
    return resolved.drop_duplicates("cik").set_index("cik")["ticker"]


def new_symbols(store: Store, tickers: list[str]) -> set[str]:
    """Symbols the price mirror has never held.

    These need their whole history rather than the increment. Newly listed
    companies and newly configured benchmarks both land here.
    """
    prices = store.read(schema.PRICES)
    if prices.empty:
        return set(tickers)
    return set(tickers) - set(prices["ticker"].dropna().astype(str))


def default_sources(
    store: Store,
    config: Config,
    *,
    start: pd.Timestamp | str = DEFAULT_START,
    end: pd.Timestamp | str | None = None,
    edgar_cache: Path | None = None,
) -> dict[str, Source]:
    """The adapter serving each table.

    Built lazily per table so that syncing fundamentals alone does not require
    a listing register, and so an import of `yfinance` only happens when prices
    are actually wanted.
    """
    from usquant.data.sources.edgar import EdgarSource
    from usquant.data.sources.form345 import InsiderSource
    from usquant.data.sources.yahoo import YahooSource

    cache = edgar_cache or (config.paths.data / "edgar")
    edgar = EdgarSource(cache_dir=cache, start=start, end=end)

    tickers = price_tickers(store, config)
    return {
        "listings": edgar,
        "fundamentals": edgar,
        "prices": YahooSource(tickers, start=start, backfill=new_symbols(store, tickers)),
        "insider": InsiderSource(
            cache_dir=config.paths.data / "insider",
            start=start,
            end=end,
            tickers=cik_to_ticker(store),
        ),
    }


def run(
    store: Store,
    keys: list[str],
    sources: dict[str, Source],
    *,
    full: bool = False,
) -> SyncOutcome:
    """Sync each requested table through its adapter, in dependency order."""
    outcome = SyncOutcome()
    for key in order(keys):
        source = sources.get(key)
        if source is None:
            raise SourceError(
                f"no adapter is wired for table {key!r}. Tables with adapters: {sorted(sources)}"
            )
        outcome.results.append(store.sync(source, schema.get(key), full=full))
        # Adapters that know which symbols they could not serve say so; the
        # protocol does not require it, so ask rather than assume.
        outcome.unavailable.extend(getattr(source, "unavailable", []) or [])
    return outcome
