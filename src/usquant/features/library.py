"""The factor library.

Well-documented effects rather than invented ones. Each is a pure function of
the input bundle, registered by name, and returns its natural sign -- the model
decides direction, never this file.

Importing this module is what populates the registry.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from usquant.data.sources.form345 import OPEN_MARKET_CODES
from usquant.features.registry import FactorInputs, as_of_sample, factor, safe_divide

# Trading days. Approximate by construction: the point is a consistent lookback
# window, not a precise calendar month.
MONTH = 21
YEAR = 252


def _returns(inputs: FactorInputs) -> pd.DataFrame:
    """Daily total returns. Always from the adjusted close.

    Using the raw close here would book every ex-dividend gap as a loss, which
    is the defect that dominated the previous project's reported performance.
    """
    return inputs.close_adj.sort_index().pct_change()


# ─── Momentum ─────────────────────────────────────────────────────────────────


@factor(
    "mom_12_1",
    category="momentum",
    description="Twelve-month return excluding the most recent month.",
)
def momentum_12_1(inputs: FactorInputs) -> pd.DataFrame:
    """Cross-sectional momentum, the classic specification.

    The most recent month is skipped deliberately. Short-horizon returns
    reverse rather than continue, largely from bid-ask bounce and liquidity
    provision, so including them contaminates a medium-horizon signal with a
    short-horizon one pointing the other way.
    """
    price = inputs.close_adj.sort_index()
    trailing = price.shift(MONTH) / price.shift(YEAR) - 1
    return as_of_sample(trailing, inputs.dates)


@factor("mom_6_1", category="momentum", description="Six-month return excluding the last month.")
def momentum_6_1(inputs: FactorInputs) -> pd.DataFrame:
    price = inputs.close_adj.sort_index()
    return as_of_sample(price.shift(MONTH) / price.shift(6 * MONTH) - 1, inputs.dates)


@factor("reversal_1m", category="momentum", description="Most recent one-month return.")
def reversal_1m(inputs: FactorInputs) -> pd.DataFrame:
    """The month deliberately excluded from momentum, kept as its own factor.

    Returned raw, not negated. Whether recent losers or winners pay is for the
    model to learn from the training fold; hardcoding the sign here would be
    the mistake the old project made.
    """
    price = inputs.close_adj.sort_index()
    return as_of_sample(price / price.shift(MONTH) - 1, inputs.dates)


@factor(
    "mom_risk_adjusted",
    category="momentum",
    description="Twelve-month momentum divided by realised volatility.",
)
def momentum_risk_adjusted(inputs: FactorInputs) -> pd.DataFrame:
    """Momentum scaled by how much risk was taken to earn it.

    A quiet grind upward and a violent one look the same to raw momentum and
    behave differently afterwards.
    """
    price = inputs.close_adj.sort_index()
    trailing = price.shift(MONTH) / price.shift(YEAR) - 1
    volatility = _returns(inputs).rolling(YEAR, min_periods=MONTH * 3).std()
    return as_of_sample(safe_divide(trailing, volatility), inputs.dates)


# ─── Risk ─────────────────────────────────────────────────────────────────────


@factor("volatility_60d", category="risk", description="Realised volatility over sixty sessions.")
def volatility_60d(inputs: FactorInputs) -> pd.DataFrame:
    return as_of_sample(
        _returns(inputs).rolling(60, min_periods=30).std(),
        inputs.dates,
    )


@factor(
    "max_drawdown_1y",
    category="risk",
    description="Worst peak-to-trough decline over the trailing year.",
)
def max_drawdown_1y(inputs: FactorInputs) -> pd.DataFrame:
    price = inputs.close_adj.sort_index()
    running_peak = price.rolling(YEAR, min_periods=MONTH * 3).max()
    return as_of_sample(safe_divide(price, running_peak) - 1, inputs.dates)


# ─── Liquidity and flow ───────────────────────────────────────────────────────


@factor(
    "turnover",
    category="liquidity",
    description="Daily traded value as a share of market capitalisation.",
)
def turnover(inputs: FactorInputs) -> pd.DataFrame:
    """How much of the company changes hands in a day.

    A size-neutral liquidity measure: dollar volume alone mostly restates market
    capitalisation.
    """
    traded = inputs.dollar_volume.sort_index().rolling(MONTH, min_periods=5).mean()
    return as_of_sample(safe_divide(traded, inputs.market_cap.sort_index()), inputs.dates)


@factor(
    "volume_trend",
    category="liquidity",
    description="Twenty-session average volume against the sixty-session average.",
)
def volume_trend(inputs: FactorInputs) -> pd.DataFrame:
    """Whether trading interest is picking up or fading."""
    traded = inputs.dollar_volume.sort_index()
    fast = traded.rolling(20, min_periods=10).mean()
    slow = traded.rolling(60, min_periods=30).mean()
    return as_of_sample(safe_divide(fast, slow), inputs.dates)


# ─── Value ────────────────────────────────────────────────────────────────────
#
# All of these read the point-in-time panel, so the figures were public on the
# date they are used. Joining on the fiscal period instead would hand the model
# roughly six weeks of hindsight every quarter.


@factor("earnings_yield", category="value", description="Net income over market capitalisation.")
def earnings_yield(inputs: FactorInputs) -> pd.DataFrame:
    return safe_divide(
        inputs.fundamental("net_income"),
        as_of_sample(inputs.market_cap, inputs.dates),
    )


@factor("book_to_price", category="value", description="Shareholders' equity over market value.")
def book_to_price(inputs: FactorInputs) -> pd.DataFrame:
    return safe_divide(
        inputs.fundamental("equity"),
        as_of_sample(inputs.market_cap, inputs.dates),
    )


@factor("sales_to_price", category="value", description="Revenue over market capitalisation.")
def sales_to_price(inputs: FactorInputs) -> pd.DataFrame:
    """Survives loss-making quarters, where earnings yield stops being defined."""
    return safe_divide(
        inputs.fundamental("revenue"),
        as_of_sample(inputs.market_cap, inputs.dates),
    )


@factor(
    "fcf_yield",
    category="value",
    description="Operating cash flow less capital expenditure, over market value.",
)
def fcf_yield(inputs: FactorInputs) -> pd.DataFrame:
    """Harder to flatter through accounting choices than reported earnings.

    Capital expenditure is filed as a negative number, so it is added.
    """
    operating = inputs.fundamental("operating_cash_flow")
    capex = inputs.fundamental("capex")
    return safe_divide(operating + capex, as_of_sample(inputs.market_cap, inputs.dates))


# ─── Quality ──────────────────────────────────────────────────────────────────


@factor("return_on_equity", category="quality", description="Net income over shareholders' equity.")
def return_on_equity(inputs: FactorInputs) -> pd.DataFrame:
    return safe_divide(inputs.fundamental("net_income"), inputs.fundamental("equity"))


@factor("gross_margin", category="quality", description="Gross profit over revenue.")
def gross_margin(inputs: FactorInputs) -> pd.DataFrame:
    return safe_divide(inputs.fundamental("gross_profit"), inputs.fundamental("revenue"))


@factor(
    "accruals",
    category="quality",
    description="Earnings not backed by cash, scaled by assets.",
)
def accruals(inputs: FactorInputs) -> pd.DataFrame:
    """The gap between reported profit and cash generated.

    A large positive gap means profit exists on paper and not in the bank,
    which historically precedes disappointing returns.
    """
    return safe_divide(
        inputs.fundamental("net_income") - inputs.fundamental("operating_cash_flow"),
        inputs.fundamental("assets"),
    )


@factor("leverage", category="quality", description="Total liabilities over total assets.")
def leverage(inputs: FactorInputs) -> pd.DataFrame:
    return safe_divide(inputs.fundamental("liabilities"), inputs.fundamental("assets"))


# ─── Size ─────────────────────────────────────────────────────────────────────


@factor("log_market_cap", category="size", description="Natural log of market capitalisation.")
def log_market_cap(inputs: FactorInputs) -> pd.DataFrame:
    """Size, logged because the raw distribution spans several orders of
    magnitude and would otherwise be one long tail."""
    import numpy as np

    capitalisation = as_of_sample(inputs.market_cap, inputs.dates)
    return pd.DataFrame(
        np.log(capitalisation.where(capitalisation > 0)),
        index=capitalisation.index,
        columns=capitalisation.columns,
    )


# ─── Insider transactions ─────────────────────────────────────────────────────
#
# Form 4 discloses what officers, directors and large holders bought and sold.
# The premise is narrow and worth stating exactly, because a wider reading of it
# is what makes this data misleading: an insider who buys shares on the open
# market with their own money has expressed a view, and nothing else in the
# filing has.
#
# Three filters carry that premise, and dropping any one of them turns the
# signal into something else entirely:
#
# 1. **Open-market codes only.** Grants, option exercises and shares withheld
#    for tax outnumber real trades by roughly two to one, and they happen on
#    vesting dates chosen years earlier. Aggregating them measures the
#    compensation calendar -- which is genuinely seasonal and genuinely
#    persistent, and has nothing to do with the price.
# 2. **Originals, not amendments.** A `4/A` restates a filing already counted.
# 3. **Trailing windows over the FILING date.** The trade is public when the
#    form lands, not when it happened. The median lag is two days, which is why
#    this looks safe to ignore; the 99th percentile is 165.
#
# All three are enforced in `_insider_events`, which every factor below goes
# through. There is no second path.

# Relationships that carry the premise. A ten-percent owner is excluded: their
# trades are position management by an institution, not a manager's view of
# their own company.
INSIDER_ROLES = ("Officer", "Director")

BUY, SELL = "P", "S"


def _insider_events(inputs: FactorInputs) -> pd.DataFrame:
    """Open-market trades by officers and directors, bucketed by rebalance date.

    Returns a long frame with a `period` column: the index of the first
    rebalance date at or after the filing date. A transaction filed on the
    rebalance date itself is knowable that day and lands in that bucket;
    anything filed later cannot reach it. That is what makes every window built
    on top of this point-in-time correct, so it is done once, here.
    """
    frame = inputs.insider
    if frame is None or frame.empty or len(inputs.dates) == 0:
        return pd.DataFrame(columns=["period", "ticker", "owner_cik", "code", "shares", "dollars"])

    form = frame["form"].astype(str)
    role = frame["owner_relationship"].astype(str)
    keep = (
        frame["trans_code"].isin(OPEN_MARKET_CODES)
        & ~form.str.endswith("/A")
        & role.str.contains("|".join(INSIDER_ROLES), regex=True)
        & frame["ticker"].astype(str).str.len().gt(0)
    )
    frame = frame.loc[keep]
    if frame.empty:
        return pd.DataFrame(columns=["period", "ticker", "owner_cik", "code", "shares", "dollars"])

    dates = pd.DatetimeIndex(inputs.dates)
    period = np.searchsorted(dates.to_numpy(), frame["filed"].to_numpy(), side="left")

    shares = pd.to_numeric(frame["shares"], errors="coerce")
    price = pd.to_numeric(frame["price"], errors="coerce")
    events = pd.DataFrame(
        {
            "period": period,
            "ticker": frame["ticker"].astype(str).to_numpy(),
            "owner_cik": frame["owner_cik"].astype(str).to_numpy(),
            "code": frame["trans_code"].astype(str).to_numpy(),
            "shares": shares.to_numpy(),
            # A trade reported at a price of zero is not a purchase at a
            # bargain; it is a price the filer did not state. Left out of the
            # dollar figures rather than counted as free.
            "dollars": (shares * price.where(price > 0)).to_numpy(),
        }
    )
    # Filings after the last rebalance date have nowhere to go.
    return events.loc[events["period"] < len(dates)].dropna(subset=["shares"])


def _rolling_sum(events: pd.DataFrame, column: str, code: str, inputs: FactorInputs, months: int):
    """Sum `column` over the trailing `months` rebalance periods, per ticker."""
    dates = pd.DatetimeIndex(inputs.dates)
    subset = events.loc[events["code"] == code]
    wide = subset.pivot_table(
        index="period", columns="ticker", values=column, aggfunc="sum"
    ).reindex(index=range(len(dates)))
    rolled = wide.rolling(months, min_periods=1).sum()
    rolled.index = dates
    # Fill after widening to the full ticker set, not before. A ticker with no
    # trades on this side has none anywhere in the frame, so filling first
    # leaves its column missing and `bought - sold` silently returns nothing
    # for every name that only ever bought or only ever sold. Whether zero is
    # the right value at a given date is decided by `_observed`, not here.
    return rolled.reindex(columns=inputs.close_adj.columns).fillna(0.0)


def _observed(inputs: FactorInputs) -> pd.DataFrame:
    """True where the Form 4 record actually covers a date.

    Three situations look identical once the aggregates are computed, and only
    two of them mean zero:

    - The company's insiders traded nothing. Zero net buying, and that is
      information -- marking it missing would throw it away.
    - The company's insiders only received grants and exercised options. Also
      zero open-market buying, for the same reason.
    - The date is outside the span of loaded filings. Nothing is known either
      way, and filling zero here would invent a fact about every company at
      once.

    Both ends of the span matter, and the later one is the easier to miss. The
    SEC publishes insider datasets a quarter or so behind the financial
    statement sets, so the insider record routinely stops months before the
    price history does. Treating that trailing window as "nobody bought
    anything" would hand the model a confident zero for precisely the recent
    stretch a live deployment would trade against -- the same shape as the bug
    that once made the universe go empty for every recent date.

    Coverage is judged on the raw filing record, not on the filtered trades. A
    company that appears only as a grant is still a company the record covers;
    deriving coverage from the surviving open-market rows would make its
    silence indistinguishable from the data not existing.
    """
    dates = pd.DatetimeIndex(inputs.dates)
    grid = pd.DataFrame(False, index=dates, columns=inputs.close_adj.columns)

    frame = inputs.insider
    if frame is None or frame.empty or len(dates) == 0:
        return grid

    filed = pd.to_datetime(frame["filed"], errors="coerce").dropna()
    if filed.empty:
        return grid
    grid.loc[(dates >= filed.min()) & (dates <= filed.max())] = True
    return grid


@factor(
    "insider_net_buy_6m",
    category="insider",
    description="Open-market shares bought less sold by officers and directors over six months, over shares outstanding.",
)
def insider_net_buy_6m(inputs: FactorInputs) -> pd.DataFrame:
    """Net insider buying, scaled by the share count that was public.

    Scaling matters: a hundred thousand shares is a conviction trade at a small
    company and a rounding error at a large one, and the universe spans both.

    Only 53% of filings report a diluted share count, which sounds like a
    crippling gap and is not: market capitalisation is derived from that same
    field, so a company missing it has no market cap and already fails the
    universe size screen. Within the investable set, coverage is complete by
    construction.
    """
    events = _insider_events(inputs)
    bought = _rolling_sum(events, "shares", BUY, inputs, months=6)
    sold = _rolling_sum(events, "shares", SELL, inputs, months=6)
    shares_out = inputs.fundamental("shares_diluted")
    return safe_divide(bought - sold, shares_out).where(_observed(inputs))


@factor(
    "insider_buy_ratio_6m",
    category="insider",
    description="Share of open-market insider dollar volume that was buying, over six months.",
)
def insider_buy_ratio_6m(inputs: FactorInputs) -> pd.DataFrame:
    """Buying as a fraction of all open-market insider trading, by value.

    Missing rather than zero where there was no trading at all. A company whose
    insiders did nothing has not expressed a bearish view, and scoring it at the
    bottom of the cross-section would say that it had -- selling pressure and
    silence are different things.
    """
    events = _insider_events(inputs)
    bought = _rolling_sum(events, "dollars", BUY, inputs, months=6)
    sold = _rolling_sum(events, "dollars", SELL, inputs, months=6)
    return safe_divide(bought, bought + sold)


@factor(
    "insider_buyer_breadth_3m",
    category="insider",
    description="Distinct officers and directors making an open-market purchase over three months.",
)
def insider_buyer_breadth_3m(inputs: FactorInputs) -> pd.DataFrame:
    """How many insiders bought, not how much.

    Separates a cluster of managers acting on a shared view from one large
    trade, which may be a house purchase or a divorce. Counted on distinct
    owners rather than filings, so one person filing three times counts once.

    Joint filings are attributed to a single owner upstream, so this undercounts
    them; `insider.n_owners` records by how much.
    """
    events = _insider_events(inputs)
    dates = pd.DatetimeIndex(inputs.dates)
    grid = pd.DataFrame(0.0, index=dates, columns=inputs.close_adj.columns)

    buys = events.loc[events["code"] == BUY, ["period", "ticker", "owner_cik"]].drop_duplicates()
    if buys.empty:
        return grid.where(_observed(inputs))

    # A purchase in period j is still inside the trailing window at j, j+1 and
    # j+2. Expanding to those targets and then deduplicating counts each person
    # once per window, which a rolling sum of per-period counts would not.
    windows = pd.concat(
        [buys.assign(period=buys["period"] + offset) for offset in range(3)], ignore_index=True
    )
    windows = windows.loc[windows["period"] < len(dates)].drop_duplicates()

    counted = windows.groupby(["period", "ticker"]).size().unstack(fill_value=0)
    counted = counted.reindex(index=range(len(dates)), fill_value=0)
    counted.index = dates
    counted = counted.reindex(columns=inputs.close_adj.columns, fill_value=0)
    return counted.astype(float).where(_observed(inputs))
