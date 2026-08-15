"""Synthetic data for tests, in the canonical schema.

Deliberately small and hand-checkable. The point is not to look like the real
market -- it is to encode specific situations whose correct handling we can
assert exactly: a filing that arrives six weeks after period end, a
restatement, a stock split, a delisting.

Because these build canonical frames rather than any vendor's shape, the tests
they feed keep working when a source is swapped.
"""

from __future__ import annotations

import pandas as pd


def prices(rows: list[dict]) -> pd.DataFrame:
    """Build a PRICES frame from partial rows.

    `close_adj` defaults to `close`, which is correct for a name that has paid
    no dividend and never split.
    """
    out = []
    for row in rows:
        close = row.get("close", 100.0)
        out.append(
            {
                "ticker": row["ticker"],
                "date": pd.Timestamp(row["date"]),
                "open": row.get("open", close),
                "high": row.get("high", close),
                "low": row.get("low", close),
                "close": close,
                "close_adj": row.get("close_adj", close),
                "volume": row.get("volume", 1_000_000.0),
                "source": row.get("source", "test"),
            }
        )
    return pd.DataFrame(out)


def fundamentals(rows: list[dict]) -> pd.DataFrame:
    """Build a FUNDAMENTALS frame.

    `filed` is required and has no default: the whole point of this table is
    that a filing date is a distinct fact from a period end, and a fixture that
    let them silently coincide would quietly disarm the point-in-time tests.
    """
    out = []
    for index, row in enumerate(rows):
        period_end = pd.Timestamp(row["period_end"])
        out.append(
            {
                "ticker": row["ticker"],
                "cik": row.get("cik", f"{1000 + index:010d}"),
                "period_end": period_end,
                "filed": pd.Timestamp(row["filed"]),
                "fiscal_period": row.get("fiscal_period", "Q1"),
                "form": row.get("form", "10-Q"),
                "accession": row.get("accession", f"0000000000-00-{index:06d}"),
                "revenue": row.get("revenue", 1_000.0),
                "net_income": row.get("net_income", 100.0),
                "equity": row.get("equity", 5_000.0),
                "assets": row.get("assets", 10_000.0),
                "liabilities": row.get("liabilities", 5_000.0),
                "operating_cash_flow": row.get("operating_cash_flow", 200.0),
                "capex": row.get("capex", -50.0),
                "gross_profit": row.get("gross_profit", 400.0),
                "shares_diluted": row.get("shares_diluted", 1_000.0),
            }
        )
    return pd.DataFrame(out)


def listings(rows: list[dict]) -> pd.DataFrame:
    """Build a LISTINGS frame.

    A `last_date` in the past with `is_delisted='Y'` represents a delisted
    name. Such names must remain in the historical universe on every date they
    were genuinely tradable.
    """
    out = []
    for index, row in enumerate(rows):
        out.append(
            {
                "ticker": row["ticker"],
                "cik": row.get("cik", f"{1000 + index:010d}"),
                "name": row.get("name", f"{row['ticker']} Inc"),
                "exchange": row.get("exchange", "NASDAQ"),
                "category": row.get("category", "Domestic Common Stock"),
                "sector": row.get("sector", "Technology"),
                "industry": row.get("industry", "Software"),
                "first_date": pd.Timestamp(row.get("first_date", "2000-01-03")),
                "last_date": pd.Timestamp(row.get("last_date", "2030-01-01")),
                "is_delisted": row.get("is_delisted", "N"),
            }
        )
    return pd.DataFrame(out)


def actions(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "date": pd.Timestamp(row["date"]),
                "ticker": row["ticker"],
                "action": row["action"],
                "value": row.get("value", float("nan")),
            }
            for row in rows
        ]
    )


def market_cap(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "ticker": row["ticker"],
                "date": pd.Timestamp(row["date"]),
                "market_cap": row.get("market_cap", 1_000_000_000.0),
                "shares_outstanding": row.get("shares_outstanding", 10_000_000.0),
            }
            for row in rows
        ]
    )


def price_series(
    ticker: str,
    start: str,
    periods: int,
    *,
    close: float = 100.0,
    volume: float = 1_000_000.0,
    freq: str = "B",
) -> list[dict]:
    """A flat price series, as raw row dicts for `prices`.

    Useful when a test needs a name to satisfy a history-length or
    dollar-volume threshold without caring about the path.
    """
    return [
        {"ticker": ticker, "date": d, "close": close, "close_adj": close, "volume": volume}
        for d in pd.date_range(start, periods=periods, freq=freq)
    ]
