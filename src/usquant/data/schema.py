"""Sharadar table schemas.

Declared explicitly rather than inferred, for two reasons: the sync layer can
detect upstream schema drift instead of silently ingesting renamed columns, and
the test fixtures can be generated from the same definitions the production
code reads, so a fixture cannot describe a table shape that does not exist.

Reference: https://data.nasdaq.com/publishers/SHARADAR
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Dtype = Literal["str", "date", "float", "int"]


@dataclass(frozen=True, slots=True)
class Table:
    """A Sharadar table as we consume it.

    Attributes:
        name: Nasdaq Data Link table identifier.
        columns: Column name to dtype. Only columns we actually use are listed;
            the sync stores exactly these and ignores the rest.
        primary_key: Columns uniquely identifying a row. Used to deduplicate
            when an incremental fetch overlaps existing data, and to apply
            upstream restatements.
        date_column: The column that orders the table in time, if any.
        incremental: Whether the table supports `lastupdated`-based incremental
            sync. Reference tables are small and refetched whole.
    """

    name: str
    columns: dict[str, Dtype]
    primary_key: tuple[str, ...]
    date_column: str | None
    incremental: bool


# Daily prices. Includes delisted issuers, which is the entire reason this
# provider was chosen.
#
# `close` is the raw traded price. `closeadj` is adjusted for splits and
# dividends and rebased to the present. Returns use closeadj; price-level
# filters use close. See usquant.data.universe.
SEP = Table(
    name="SHARADAR/SEP",
    columns={
        "ticker": "str",
        "date": "date",
        "open": "float",
        "high": "float",
        "low": "float",
        "close": "float",
        "volume": "float",
        "closeadj": "float",
        "closeunadj": "float",
        "lastupdated": "date",
    },
    primary_key=("ticker", "date"),
    date_column="date",
    incremental=True,
)

# Fundamentals.
#
# `reportperiod` is the fiscal period end. `datekey` is the SEC filing date --
# the first moment the figures were public. Point-in-time joins filter on
# datekey, never reportperiod.
#
# `dimension` selects the reporting basis. ARQ is as-reported quarterly: the
# numbers as originally filed, never retroactively restated. MRQ is
# most-recent-restated and is contaminated with hindsight for backtesting.
SF1 = Table(
    name="SHARADAR/SF1",
    columns={
        "ticker": "str",
        "dimension": "str",
        "calendardate": "date",
        "datekey": "date",
        "reportperiod": "date",
        "lastupdated": "date",
        "revenue": "float",
        "netinc": "float",
        "eps": "float",
        "equity": "float",
        "assets": "float",
        "liabilities": "float",
        "ncfo": "float",
        "capex": "float",
        "gp": "float",
        "ebit": "float",
        "sharesbas": "float",
    },
    primary_key=("ticker", "dimension", "datekey"),
    date_column="datekey",
    incremental=True,
)

# Per-ticker metadata, including the listing lifespan that defines the
# point-in-time universe.
TICKERS = Table(
    name="SHARADAR/TICKERS",
    columns={
        "table": "str",
        "permaticker": "int",
        "ticker": "str",
        "name": "str",
        "exchange": "str",
        "isdelisted": "str",
        "category": "str",
        "sector": "str",
        "industry": "str",
        "siccode": "str",
        "firstpricedate": "date",
        "lastpricedate": "date",
        "firstquarter": "date",
        "lastquarter": "date",
    },
    primary_key=("table", "ticker"),
    date_column=None,
    incremental=False,
)

# Corporate actions: splits, dividends, delistings, ticker changes. Used to
# distinguish a genuine 80% single-day move from corrupt data.
ACTIONS = Table(
    name="SHARADAR/ACTIONS",
    columns={
        "date": "date",
        "action": "str",
        "ticker": "str",
        "name": "str",
        "value": "float",
        "contraticker": "str",
        "contraname": "str",
    },
    primary_key=("date", "action", "ticker"),
    date_column="date",
    incremental=False,
)

# Daily valuation metrics, most importantly market capitalisation for the
# universe size filter.
DAILY = Table(
    name="SHARADAR/DAILY",
    columns={
        "ticker": "str",
        "date": "date",
        "lastupdated": "date",
        "marketcap": "float",
        "ev": "float",
        "pb": "float",
        "pe": "float",
        "ps": "float",
    },
    primary_key=("ticker", "date"),
    date_column="date",
    incremental=True,
)

ALL_TABLES: dict[str, Table] = {
    "sep": SEP,
    "sf1": SF1,
    "tickers": TICKERS,
    "actions": ACTIONS,
    "daily": DAILY,
}


def get(key: str) -> Table:
    try:
        return ALL_TABLES[key]
    except KeyError:
        raise KeyError(f"unknown table {key!r}; known: {sorted(ALL_TABLES)}") from None
