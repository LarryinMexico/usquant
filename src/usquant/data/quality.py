"""Data quality gate.

Runs after every sync and before anything downstream consumes the data. The
purpose is narrow: stop bad data from reaching a model or an order, and say
plainly what is wrong.

The failure mode this exists to prevent is silent. A provider backfills a bad
price, a column starts arriving null, a ticker's history develops a hole -- and
the pipeline carries on, producing a model, weights, and orders that look
entirely normal. By the time it shows up in returns the cause is weeks buried.

Checks return findings rather than raising, so a report can show every problem
at once. `Report.raise_if_failed` is the gate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum

import pandas as pd

from usquant.data import schema


class Severity(StrEnum):
    # Halts the pipeline. Data is wrong or unusable.
    ERROR = "error"
    # Worth a human looking, but not obviously wrong.
    WARNING = "warning"


@dataclass(frozen=True, slots=True)
class Finding:
    check: str
    severity: Severity
    message: str
    detail: pd.DataFrame | None = None

    def __str__(self) -> str:
        return f"[{self.severity.value}] {self.check}: {self.message}"


class QualityError(RuntimeError):
    """Raised when the gate fails. Carries the findings for inspection."""

    def __init__(self, findings: list[Finding]) -> None:
        self.findings = findings
        super().__init__("\n".join(str(f) for f in findings))


@dataclass
class Report:
    findings: list[Finding] = field(default_factory=list)

    def add(self, finding: Finding) -> None:
        self.findings.append(finding)

    @property
    def errors(self) -> list[Finding]:
        return [f for f in self.findings if f.severity is Severity.ERROR]

    @property
    def warnings(self) -> list[Finding]:
        return [f for f in self.findings if f.severity is Severity.WARNING]

    @property
    def ok(self) -> bool:
        return not self.errors

    def raise_if_failed(self) -> None:
        """The gate. Nothing downstream should run if this raises."""
        if self.errors:
            raise QualityError(self.errors)

    def summary(self) -> str:
        if not self.findings:
            return "All quality checks passed."
        return "\n".join(str(f) for f in self.findings)


# ─── Individual checks ────────────────────────────────────────────────────────


def check_missing_rate(
    frame: pd.DataFrame,
    table: schema.Table,
    *,
    max_missing: float = 0.05,
    columns: list[str] | None = None,
) -> list[Finding]:
    """Flag columns whose null rate exceeds a threshold.

    Applies to price columns by default. Fundamentals are legitimately sparse
    -- not every company reports every line item -- so callers screen those
    explicitly rather than inheriting a blanket rule.
    """
    if frame.empty:
        return [Finding("missing_rate", Severity.ERROR, f"{table.key} is empty")]

    targets = columns if columns is not None else list(table.columns)
    findings = []
    for column in targets:
        if column not in frame.columns:
            continue
        rate = float(frame[column].isna().mean())
        if rate > max_missing:
            findings.append(
                Finding(
                    "missing_rate",
                    Severity.ERROR,
                    f"{table.key}.{column} is {rate:.1%} null (limit {max_missing:.1%})",
                )
            )
    return findings


def check_date_continuity(
    prices: pd.DataFrame,
    *,
    max_gap_days: int = 10,
    min_observations: int = 20,
) -> list[Finding]:
    """Flag tickers with holes in their price history.

    A gap wider than a long weekend and holiday means either the provider
    dropped data or the stock was halted. Both matter: a hole silently corrupts
    every trailing factor computed across it.

    Names are only checked between their own first and last observation, so a
    genuine delisting is not reported as a gap.
    """
    if prices.empty:
        return [Finding("date_continuity", Severity.ERROR, "prices table is empty")]

    rows = []
    for ticker, group in prices.sort_values("date").groupby("ticker", observed=True):
        if len(group) < min_observations:
            continue
        gaps = group["date"].diff().dt.days
        worst = gaps.max()
        if pd.notna(worst) and worst > max_gap_days:
            at = group.loc[gaps.idxmax(), "date"]
            rows.append({"ticker": ticker, "gap_days": int(worst), "resumes": at})

    if not rows:
        return []

    detail = pd.DataFrame(rows).sort_values("gap_days", ascending=False)
    return [
        Finding(
            "date_continuity",
            Severity.WARNING,
            f"{len(detail)} tickers have a price gap over {max_gap_days} days "
            f"(worst: {detail['ticker'].iloc[0]}, {detail['gap_days'].iloc[0]} days)",
            detail,
        )
    ]


def check_extreme_returns(
    prices: pd.DataFrame,
    actions: pd.DataFrame | None = None,
    *,
    threshold: float = 0.50,
) -> list[Finding]:
    """Flag single-day moves beyond a threshold that no corporate action explains.

    Large moves are real and common -- biotech readouts, takeovers, earnings
    shocks -- so this cannot simply reject them. What it can do is subtract the
    ones attributable to a split or dividend recorded in ACTIONS, and surface
    the rest for inspection. An unexplained move of this size in a mega-cap is
    usually corrupt data.

    Returns are computed on `close_adj`, so a correctly adjusted split should
    not appear here at all. One that does means the adjustment failed.
    """
    if prices.empty:
        return [Finding("extreme_returns", Severity.ERROR, "prices table is empty")]

    wide = prices.pivot_table(index="date", columns="ticker", values="close_adj").sort_index()
    moves = wide.pct_change()

    flagged = (
        moves.abs().stack().rename("abs_return").reset_index().rename(columns={"level_1": "ticker"})
    )
    flagged = flagged.loc[flagged["abs_return"] > threshold]

    if flagged.empty:
        return []

    if actions is not None and not actions.empty:
        corporate = actions.loc[
            actions["action"].isin(["split", "dividend", "spinoff"]),
            ["date", "ticker"],
        ].drop_duplicates()
        # A corporate action can settle a day either side of the price move.
        explained = set()
        for offset in (-1, 0, 1):
            shifted = corporate.assign(date=corporate["date"] + pd.Timedelta(days=offset))
            explained |= set(map(tuple, shifted.itertuples(index=False, name=None)))
        keys = list(zip(flagged["date"], flagged["ticker"], strict=True))
        flagged = flagged.loc[[k not in explained for k in keys]]

    if flagged.empty:
        return []

    detail = flagged.sort_values("abs_return", ascending=False)
    return [
        Finding(
            "extreme_returns",
            Severity.WARNING,
            f"{len(detail)} single-day moves over {threshold:.0%} unexplained by corporate "
            f"actions (largest: {detail['ticker'].iloc[0]} "
            f"{detail['abs_return'].iloc[0]:.0%} on {detail['date'].iloc[0].date()})",
            detail,
        )
    ]


def check_row_count_drop(
    current: pd.DataFrame,
    previous_rows: int | None,
    table: schema.Table,
    *,
    max_shrink: float = 0.02,
) -> list[Finding]:
    """Flag a table that shrank between syncs.

    Tables only grow. A drop means a partial fetch was written over a complete
    one, which is the kind of thing that quietly halves a universe.
    """
    if previous_rows is None:
        return []
    if previous_rows == 0:
        return []

    shrink = (previous_rows - len(current)) / previous_rows
    if shrink > max_shrink:
        return [
            Finding(
                "row_count_drop",
                Severity.ERROR,
                f"{table.key} shrank {shrink:.1%} ({previous_rows:,} to {len(current):,} rows). "
                f"A partial fetch may have overwritten complete data; re-run with full=True.",
            )
        ]
    return []


def check_price_sanity(prices: pd.DataFrame) -> list[Finding]:
    """Prices must be positive and ordered: low <= close <= high.

    Both closes are checked, not just the raw one. `close_adj` is the raw close
    scaled by a strictly positive adjustment factor, so a zero or negative
    value is arithmetically impossible and means the source got it wrong. It
    matters more than a bad raw close, not less: returns are computed from
    `close_adj`, so a zero produces an infinite return, and one infinity is
    enough to dominate any cross-sectional statistic it reaches -- the
    standardised factor panel, the IC, the weights.
    """
    if prices.empty:
        return [Finding("price_sanity", Severity.ERROR, "prices table is empty")]

    findings = []

    nonpositive = prices.loc[prices["close"] <= 0]
    if not nonpositive.empty:
        findings.append(
            Finding(
                "price_sanity",
                Severity.ERROR,
                f"{len(nonpositive)} rows have a non-positive close",
                nonpositive[["ticker", "date", "close"]],
            )
        )

    nonpositive_adj = prices.loc[prices["close_adj"] <= 0]
    if not nonpositive_adj.empty:
        findings.append(
            Finding(
                "price_sanity",
                Severity.ERROR,
                f"{len(nonpositive_adj)} rows have a non-positive close_adj "
                f"({nonpositive_adj['ticker'].nunique()} tickers); returns computed from "
                f"these are infinite",
                nonpositive_adj[["ticker", "date", "close", "close_adj"]],
            )
        )

    inverted = prices.loc[
        (prices["low"] > prices["high"])
        | (prices["close"] > prices["high"])
        | (prices["close"] < prices["low"])
    ]
    if not inverted.empty:
        findings.append(
            Finding(
                "price_sanity",
                Severity.ERROR,
                f"{len(inverted)} rows violate low <= close <= high",
                inverted[["ticker", "date", "low", "close", "high"]],
            )
        )

    return findings


def check_ticker_reuse(listings: pd.DataFrame) -> list[Finding]:
    """Flag tickers held by more than one company over time.

    Delisted symbols get reassigned, and price sources present the result as
    one continuous series. BBBY is the live example: Bed Bath & Beyond went
    bankrupt in May 2023 trading at pennies, the symbol passed to Beyond Inc,
    and Yahoo now serves a single unbroken series from 2021 to today with no
    gap larger than a holiday weekend. Around $15 in late 2023 -- which is
    Beyond, not Bed Bath.

    Nothing about that series looks wrong. A momentum factor reads a phantom
    move, a value factor joins one company's fundamentals to another's price,
    and no downstream check notices, because the data is internally consistent.
    It is simply about two different companies.

    Detection needs the listing register, where each company keeps its own CIK
    and its own active window. A ticker mapped to two CIKs whose windows do not
    overlap has been reused; the price series for it must be split at the
    handover or the symbol dropped.
    """
    if listings.empty:
        return []

    _require(listings, {"ticker", "cik", "first_date", "last_date"}, "listings")

    named = listings.loc[listings["ticker"].astype(str).str.len() > 0]
    counts = named.groupby("ticker")["cik"].nunique()
    reused = counts.loc[counts > 1]
    if reused.empty:
        return []

    detail = (
        named.loc[
            named["ticker"].isin(reused.index), ["ticker", "cik", "name", "first_date", "last_date"]
        ]
        .sort_values(["ticker", "first_date"])
        .reset_index(drop=True)
    )
    return [
        Finding(
            "ticker_reuse",
            Severity.ERROR,
            f"{len(reused)} tickers map to more than one company over time "
            f"(e.g. {reused.index[0]}). A price series for a reused symbol splices two "
            f"unrelated companies together with no visible discontinuity.",
            detail,
        )
    ]


def _require(frame: pd.DataFrame, needed: set[str], name: str) -> None:
    missing = needed - set(frame.columns)
    if missing:
        raise ValueError(f"{name} is missing columns {sorted(missing)}")


# ─── Composite ────────────────────────────────────────────────────────────────


def check_prices(
    prices: pd.DataFrame,
    *,
    actions: pd.DataFrame | None = None,
    previous_rows: int | None = None,
) -> Report:
    """The standard battery for the price table."""
    report = Report()
    for finding in [
        *check_missing_rate(prices, schema.PRICES, columns=["close", "close_adj", "volume"]),
        *check_price_sanity(prices),
        *check_date_continuity(prices),
        *check_extreme_returns(prices, actions),
        *check_row_count_drop(prices, previous_rows, schema.PRICES),
    ]:
        report.add(finding)
    return report


def check_listings(listings: pd.DataFrame) -> Report:
    """The standard battery for the listing register."""
    report = Report()
    for finding in check_ticker_reuse(listings):
        report.add(finding)
    return report


def check_fundamentals(fundamentals: pd.DataFrame, *, previous_rows: int | None = None) -> Report:
    """The standard battery for fundamentals.

    Includes the assumption check that matters most: `filed` must lag
    `period_end`. If a provider ever ships them equal, the point-in-time
    guarantee in `usquant.data.pit` is void and every backtest built on it is
    contaminated.
    """
    report = Report()

    for finding in check_missing_rate(
        fundamentals,
        schema.FUNDAMENTALS,
        columns=["ticker", "filed", "period_end", "form"],
        max_missing=0.0,
    ):
        report.add(finding)

    for finding in check_row_count_drop(fundamentals, previous_rows, schema.FUNDAMENTALS):
        report.add(finding)

    if not fundamentals.empty:
        lag = (fundamentals["filed"] - fundamentals["period_end"]).dt.days
        if (lag < 0).any():
            report.add(
                Finding(
                    "reporting_lag",
                    Severity.ERROR,
                    f"{int((lag < 0).sum())} rows are filed before their period ends, "
                    f"which is impossible",
                )
            )
        median_lag = float(lag.median())
        if median_lag < 15:
            report.add(
                Finding(
                    "reporting_lag",
                    Severity.ERROR,
                    f"median filing lag is {median_lag:.0f} days. `filed` is expected to be "
                    f"the filing date, roughly 30-90 days after period end. A near-zero lag "
                    f"means it is not, and every point-in-time guarantee is void.",
                )
            )

    return report
