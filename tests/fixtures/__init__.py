"""Synthetic Sharadar data for tests.

Deliberately small and hand-checkable. The point is not to look like the real
market -- it is to encode specific situations whose correct handling we can
assert exactly: a filing that arrives six weeks after period end, a restated
figure, a stock split, a delisting.
"""

from __future__ import annotations

import pandas as pd


def sep(rows: list[dict]) -> pd.DataFrame:
    """Build a SHARADAR/SEP frame from partial rows.

    Defaults fill the columns a test is not asserting on. `closeadj` defaults
    to `close`, which is correct for a name with no splits or dividends.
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
                "volume": row.get("volume", 1_000_000.0),
                "closeadj": row.get("closeadj", close),
                "closeunadj": row.get("closeunadj", close),
                "lastupdated": pd.Timestamp(row.get("lastupdated", row["date"])),
            }
        )
    return pd.DataFrame(out)


def sf1(rows: list[dict]) -> pd.DataFrame:
    """Build a SHARADAR/SF1 frame.

    `dimension` defaults to ARQ (as reported, never restated), which is the
    only dimension safe for backtesting.
    """
    out = []
    for row in rows:
        reportperiod = pd.Timestamp(row["reportperiod"])
        out.append(
            {
                "ticker": row["ticker"],
                "dimension": row.get("dimension", "ARQ"),
                "calendardate": pd.Timestamp(row.get("calendardate", reportperiod)),
                "datekey": pd.Timestamp(row["datekey"]),
                "reportperiod": reportperiod,
                "lastupdated": pd.Timestamp(row.get("lastupdated", row["datekey"])),
                "revenue": row.get("revenue", 1_000.0),
                "netinc": row.get("netinc", 100.0),
                "eps": row.get("eps", 1.0),
                "equity": row.get("equity", 5_000.0),
                "assets": row.get("assets", 10_000.0),
                "liabilities": row.get("liabilities", 5_000.0),
                "ncfo": row.get("ncfo", 200.0),
                "capex": row.get("capex", -50.0),
                "gp": row.get("gp", 400.0),
                "ebit": row.get("ebit", 150.0),
                "sharesbas": row.get("sharesbas", 1_000.0),
            }
        )
    return pd.DataFrame(out)


def tickers(rows: list[dict]) -> pd.DataFrame:
    """Build a SHARADAR/TICKERS frame.

    `lastpricedate` in the past with `isdelisted='Y'` is how a delisted name is
    represented. Such names must remain in the historical universe on every
    date they were genuinely tradable.
    """
    out = []
    for index, row in enumerate(rows):
        out.append(
            {
                "table": row.get("table", "SEP"),
                "permaticker": row.get("permaticker", 100_000 + index),
                "ticker": row["ticker"],
                "name": row.get("name", f"{row['ticker']} Inc"),
                "exchange": row.get("exchange", "NASDAQ"),
                "isdelisted": row.get("isdelisted", "N"),
                "category": row.get("category", "Domestic Common Stock"),
                "sector": row.get("sector", "Technology"),
                "industry": row.get("industry", "Software"),
                "siccode": row.get("siccode", "7372"),
                "firstpricedate": pd.Timestamp(row.get("firstpricedate", "2000-01-03")),
                "lastpricedate": pd.Timestamp(row.get("lastpricedate", "2030-01-01")),
                "firstquarter": pd.Timestamp(row.get("firstquarter", "2000-03-31")),
                "lastquarter": pd.Timestamp(row.get("lastquarter", "2030-01-01")),
            }
        )
    return pd.DataFrame(out)


def actions(rows: list[dict]) -> pd.DataFrame:
    out = []
    for row in rows:
        out.append(
            {
                "date": pd.Timestamp(row["date"]),
                "action": row["action"],
                "ticker": row["ticker"],
                "name": row.get("name", f"{row['ticker']} Inc"),
                "value": row.get("value", float("nan")),
                "contraticker": row.get("contraticker", ""),
                "contraname": row.get("contraname", ""),
            }
        )
    return pd.DataFrame(out)


def daily(rows: list[dict]) -> pd.DataFrame:
    out = []
    for row in rows:
        out.append(
            {
                "ticker": row["ticker"],
                "date": pd.Timestamp(row["date"]),
                "lastupdated": pd.Timestamp(row.get("lastupdated", row["date"])),
                "marketcap": row.get("marketcap", 1_000_000_000.0),
                "ev": row.get("ev", 1_100_000_000.0),
                "pb": row.get("pb", 3.0),
                "pe": row.get("pe", 20.0),
                "ps": row.get("ps", 5.0),
            }
        )
    return pd.DataFrame(out)


def daily_series(
    ticker: str,
    start: str,
    periods: int,
    *,
    close: float = 100.0,
    volume: float = 1_000_000.0,
    freq: str = "B",
) -> list[dict]:
    """A flat price series, as raw row dicts for `sep`.

    Useful when a test needs a name to satisfy a history-length or
    dollar-volume threshold without caring about the path.
    """
    dates = pd.date_range(start, periods=periods, freq=freq)
    return [
        {"ticker": ticker, "date": d, "close": close, "closeadj": close, "volume": volume}
        for d in dates
    ]
