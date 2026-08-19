"""The factor library.

Well-documented effects rather than invented ones. Each is a pure function of
the input bundle, registered by name, and returns its natural sign -- the model
decides direction, never this file.

Importing this module is what populates the registry.
"""

from __future__ import annotations

import pandas as pd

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
