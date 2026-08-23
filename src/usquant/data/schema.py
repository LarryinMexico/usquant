"""Canonical table definitions.

These are *our* column names, not any vendor's. Sources adapt into this shape,
so nothing downstream -- the point-in-time join, the universe, the factors --
ever learns where a row came from. Swapping a price source, or paying for a
better one later, touches only an adapter.

Declaring the schema explicitly rather than inferring it means a source that
starts returning a renamed or missing column fails at ingest time, instead of
becoming a silently absent factor months later.

Two column pairs carry the correctness rules of the whole project:

- `filed` versus `period_end` on fundamentals. `period_end` is the fiscal
  period end; `filed` is when the figures became public, typically six weeks
  later. Point-in-time joins use `filed`. See `usquant.data.pit`.
- `close` versus `close_adj` on prices. `close` is the raw traded price;
  `close_adj` carries splits and dividends and is rebased to the present.
  Returns use `close_adj`, price-level screens use `close`. See
  `usquant.data.universe`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Dtype = Literal["str", "date", "float", "int"]


@dataclass(frozen=True, slots=True)
class Table:
    """A canonical table.

    Attributes:
        key: Short name, used for filenames and SQL views.
        columns: Column name to dtype. A source must supply all of them.
        primary_key: Columns uniquely identifying a row, used to deduplicate
            when an incremental fetch overlaps stored data.
        date_column: The column ordering the table in time, if any.
        version_column: Column recording when the source last changed a row.
            Enables incremental sync that also catches restatements. None if
            the source has no such concept.
    """

    key: str
    columns: dict[str, Dtype]
    primary_key: tuple[str, ...]
    date_column: str | None
    version_column: str | None = None

    @property
    def incremental(self) -> bool:
        return self.version_column is not None


# Daily prices.
#
# One row per ticker per session. Delisted names keep their history: a company
# that stopped trading in 2021 must still appear on every date it traded.
PRICES = Table(
    key="prices",
    columns={
        "ticker": "str",
        "date": "date",
        "open": "float",
        "high": "float",
        "low": "float",
        "close": "float",
        "close_adj": "float",
        "volume": "float",
        "source": "str",
    },
    primary_key=("ticker", "date"),
    date_column="date",
    # Prices are immutable once printed, so the trade date doubles as the
    # version stamp: an incremental sync asks only for sessions after the last
    # one stored.
    version_column="date",
)

# Fundamentals, one row per filing per period.
#
# A restatement is a later filing covering the same period, carried as a
# separate row with a later `filed`. Nothing is overwritten, so a query as of
# any past date returns what was actually knowable then.
FUNDAMENTALS = Table(
    key="fundamentals",
    columns={
        "ticker": "str",
        "cik": "str",
        "period_end": "date",
        "filed": "date",
        "fiscal_period": "str",
        "form": "str",
        "accession": "str",
        "revenue": "float",
        "net_income": "float",
        "equity": "float",
        "assets": "float",
        "liabilities": "float",
        "operating_cash_flow": "float",
        "capex": "float",
        "gross_profit": "float",
        "shares_diluted": "float",
    },
    # A filer can amend, producing a second filing for the same period; the
    # accession number distinguishes them.
    primary_key=("cik", "period_end", "accession"),
    date_column="filed",
    # New filings and restatements alike arrive with a later filing date, so
    # `filed` serves as the version stamp for incremental sync.
    version_column="filed",
)

# The listing register: which securities existed, and when.
#
# This is the denominator for survivorship analysis. It is built from the
# regulator's record rather than from whichever tickers a price source still
# serves, so a company that delisted in 2021 is present here with its true
# listing window even when no free price source will admit it ever existed.
LISTINGS = Table(
    key="listings",
    columns={
        "ticker": "str",
        "cik": "str",
        "name": "str",
        "exchange": "str",
        "category": "str",
        "sector": "str",
        "industry": "str",
        "first_date": "date",
        "last_date": "date",
        "is_delisted": "str",
    },
    primary_key=("ticker", "cik"),
    date_column=None,
)

# Corporate actions: splits, dividends, delistings.
#
# Used to tell a genuine 80% move from corrupt data, and to know when a
# listing ended.
ACTIONS = Table(
    key="actions",
    columns={
        "date": "date",
        "ticker": "str",
        "action": "str",
        "value": "float",
    },
    primary_key=("date", "ticker", "action"),
    date_column="date",
)

# Insider transactions, one row per reported non-derivative trade.
#
# From SEC Form 4. The row is a transaction; `filed` is when it became public,
# `trans_date` is when it happened, and the gap between them is usually two
# business days but is sometimes much longer. Point-in-time joins use `filed`,
# for exactly the reason fundamentals use `filed` and not `period_end`.
#
# `trans_code` is what makes this table usable or useless. Only `P` and `S` --
# open-market purchase and sale -- express a view about the price. Grants (`A`),
# option exercises (`M`), tax withholding (`F`) and gifts (`G`) are the output
# of a compensation schedule and vastly outnumber the discretionary trades.
# Aggregating without filtering measures the vesting calendar.
INSIDER = Table(
    key="insider",
    columns={
        "accession": "str",
        "trans_sk": "str",
        "cik": "str",
        "ticker": "str",
        "filed": "date",
        "period_of_report": "date",
        "form": "str",
        "owner_cik": "str",
        "owner_relationship": "str",
        "n_owners": "int",
        "trans_date": "date",
        "trans_code": "str",
        "shares": "float",
        "price": "float",
        "acquired_disposed": "str",
        "direct_indirect": "str",
        "shares_owned_after": "float",
    },
    # NONDERIV_TRANS_SK is the SEC's own surrogate key for the transaction and
    # is unique within a filing.
    primary_key=("accession", "trans_sk"),
    date_column="filed",
    # An amendment is a later filing with its own filing date, so `filed`
    # versions the table the same way it versions fundamentals.
    version_column="filed",
)

# Daily market capitalisation, for the universe size screen.
MARKET_CAP = Table(
    key="market_cap",
    columns={
        "ticker": "str",
        "date": "date",
        "market_cap": "float",
        "shares_outstanding": "float",
    },
    primary_key=("ticker", "date"),
    date_column="date",
)

ALL_TABLES: dict[str, Table] = {
    table.key: table for table in (PRICES, FUNDAMENTALS, LISTINGS, ACTIONS, MARKET_CAP, INSIDER)
}


def get(key: str) -> Table:
    try:
        return ALL_TABLES[key]
    except KeyError:
        raise KeyError(f"unknown table {key!r}; known: {sorted(ALL_TABLES)}") from None
