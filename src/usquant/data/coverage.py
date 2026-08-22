"""Measuring the survivorship gap.

Free price sources do not carry companies that have since delisted. Yahoo
removes them; bulk archives are patchy. Paid providers exist and this project
does not use one, so some survivorship bias is unavoidable.

What is avoidable is the bias being *invisible*. That is what sank the previous
Taiwan project: its universe silently contained only companies that still
existed, so the backtest looked clean while selecting from survivors.

The fix here is to keep two separate notions of "the universe":

- **listed** -- from the regulator's own record. Every company that filed, with
  the dates it actually traded, including ones that later went bankrupt. This
  is the truth, and it is free.
- **priced** -- the names a price source will actually serve.

The difference between them, per date, is the survivorship gap. It cannot be
closed for free, but it can be measured, reported, and reasoned about. A month
where we can price 98% of the listed universe is nearly unbiased. One where we
can price 60% is not a backtest, it is a survivor sample, and the number it
produces should not inform a decision.

Nothing here corrects anything. It quantifies, so the quantity travels
alongside every result instead of being forgotten.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from usquant.config import UniverseConfig


@dataclass(frozen=True, slots=True)
class CoverageThresholds:
    """When a coverage ratio stops being a caveat and starts being a problem.

    Defaults are judgement calls, not results of a study, and are stated here
    so they can be argued with rather than buried in a comparison.
    """

    # Below this, a backtest is materially a survivor sample.
    poor: float = 0.90
    # Below this, results are unusable for any decision.
    unusable: float = 0.75

    def verdict(self, ratio: float) -> str:
        if ratio < self.unusable:
            return "unusable"
        if ratio < self.poor:
            return "poor"
        return "acceptable"


def listed_denominator(
    listings: pd.DataFrame,
    as_of_date: pd.Timestamp,
    config: UniverseConfig,
) -> set[str]:
    """Companies listed on a date, judged only on facts knowable for all of them.

    Deliberately *not* `universe.listed_on`. That applies the tradability
    screens, and one of them -- exchange -- is only populated for companies the
    current ticker mapping still resolves, which by construction means
    survivors. Filtering the denominator on it removes the very names this
    measurement exists to count, and coverage comes back near a hundred per
    cent no matter how much history is missing. On one real date it shrank the
    denominator from 6,209 companies to 1,434 and dropped every one of the
    2,386 whose exchange is unknown.

    So membership here rests on the listing window alone, which is derived from
    filing history and is therefore available for delisted and surviving
    companies alike. A company with no resolvable ticker still counts: it was
    listed, and we cannot price it, which is exactly the gap being measured.

    Names are identified by CIK rather than ticker, since an unresolvable
    company has no ticker to be identified by.
    """
    stamp = pd.Timestamp(as_of_date)
    live = listings.loc[(listings["first_date"] <= stamp) & (listings["last_date"] >= stamp)]
    if config.categories:
        live = live.loc[live["category"].isin(config.categories)]
    # Fall back to the CIK where no ticker resolves, so the row still counts.
    return set(
        live.apply(
            lambda r: (
                r["ticker"] if isinstance(r["ticker"], str) and r["ticker"] else f"cik:{r['cik']}"
            ),
            axis=1,
        )
    )


def by_date(
    dates: list[pd.Timestamp] | pd.DatetimeIndex,
    *,
    listings: pd.DataFrame,
    prices: pd.DataFrame,
    config: UniverseConfig,
) -> pd.DataFrame:
    """Coverage of the listed universe by the priced universe, per date.

    Args:
        dates: Rebalance dates to measure.
        listings: Canonical LISTINGS -- the regulator-derived record of what
            was listed when. This is the denominator and must not be filtered
            by what the price source happens to carry.
        prices: Canonical PRICES.
        config: Universe rules, applied to the listed side only. The screens
            that need prices (level, liquidity) cannot be applied to names we
            have no prices for, so the denominator uses the screens that do
            not: category, exchange, and the listing window.

    Returns:
        One row per date with `listed`, `priced`, `missing` and `ratio`.
    """
    priced_tickers = set(prices["ticker"].unique()) if not prices.empty else set()

    rows = []
    for date in dates:
        stamp = pd.Timestamp(date)
        listed = listed_denominator(listings, stamp, config)
        # A name counts as priced only if it has a quote at or before the date,
        # not merely if the source knows the symbol.
        with_history = (
            set(prices.loc[prices["date"] <= stamp, "ticker"].unique())
            if not prices.empty
            else set()
        )
        priced = listed & priced_tickers & with_history

        rows.append(
            {
                "date": stamp,
                "listed": len(listed),
                "priced": len(priced),
                "missing": len(listed) - len(priced),
                "ratio": len(priced) / len(listed) if listed else float("nan"),
            }
        )

    return pd.DataFrame(rows)


def missing_names(
    as_of_date: pd.Timestamp | str,
    *,
    listings: pd.DataFrame,
    prices: pd.DataFrame,
    config: UniverseConfig,
) -> pd.DataFrame:
    """Which listed companies we have no price for on a date.

    For inspecting the gap rather than only its size. If the missing names are
    overwhelmingly ones that later delisted, the bias is the expected kind and
    its direction is known. If they are a random cross-section, the price
    source has a coverage problem that is worth fixing separately.
    """
    stamp = pd.Timestamp(as_of_date)
    listed = listed_denominator(listings, stamp, config)
    priced = (
        set(prices.loc[prices["date"] <= stamp, "ticker"].unique()) if not prices.empty else set()
    )

    gap = sorted(listed - priced)
    if not gap:
        return listings.head(0)

    out = listings.loc[listings["ticker"].isin(gap)].copy()
    # Whether the name was heading for delisting tells us which kind of gap
    # this is.
    out["delisted_within_2y"] = out["last_date"] <= stamp + pd.DateOffset(years=2)
    return out.sort_values("ticker").reset_index(drop=True)


def summarise(
    coverage: pd.DataFrame,
    thresholds: CoverageThresholds | None = None,
) -> str:
    """A block of text stating the survivorship gap plainly.

    Intended to be printed at the top of every backtest report, so no result
    is ever read without it.
    """
    thresholds = thresholds or CoverageThresholds()

    if coverage.empty:
        return "Survivorship coverage: no dates measured."

    ratios = coverage["ratio"].dropna()
    if ratios.empty:
        return "Survivorship coverage: no listed names found; check the listings table."

    worst_row = coverage.loc[coverage["ratio"].idxmin()]
    mean_ratio = float(ratios.mean())
    verdict = thresholds.verdict(mean_ratio)

    lines = [
        "Survivorship coverage",
        f"  mean      {mean_ratio:.1%} of the listed universe had prices",
        f"  worst     {worst_row['ratio']:.1%} on {worst_row['date']:%Y-%m} "
        f"({int(worst_row['missing'])} of {int(worst_row['listed'])} names missing)",
        f"  verdict   {verdict}",
    ]

    if verdict == "unusable":
        lines.append(
            "  Results below this coverage describe a sample of survivors, not the market. "
            "Do not size a position on them."
        )
    elif verdict == "poor":
        lines.append(
            "  Returns are biased upward by an unmeasured amount. Treat comparisons between "
            "variants as informative and absolute levels as not."
        )
    else:
        lines.append(
            "  Some upward bias remains -- missing names are disproportionately ones that "
            "delisted -- but it is bounded by the gap above."
        )

    return "\n".join(lines)
