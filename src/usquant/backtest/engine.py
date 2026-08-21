"""The backtest engine.

Positions are tracked in **shares**, not weights. Weights drift as prices move,
and a engine that carries weights forward silently rebalances every day for
free -- which flatters any strategy holding volatile names and is invisible in
the output. Shares drift correctly by construction: hold the count fixed and
the weight moves on its own.

Three rules the engine enforces rather than trusts a caller to respect:

1. **Execution lags the signal.** Weights derived from the close of date `t`
   cannot trade at that close; the order goes in afterwards. The lag comes from
   configuration and applies identically here and in live execution. The old
   project's live trader computed a target from the close it had just observed
   and booked a fill at that same price, which is not achievable and quietly
   awarded itself every overnight move.
2. **Costs come from `portfolio.costs`.** The same function the executor calls.
3. **Delisted names are liquidated, not dropped.** A holding whose price series
   simply ends is not a position that vanished at no cost; it is a position
   that had to be closed. Dropping it books no loss at all, which is the
   backtest equivalent of survivorship bias applied one name at a time.

On that third point, one assumption is worth stating loudly because it cannot
be avoided with free data: liquidation happens at the last observed price. For
an acquisition that is roughly right. For a bankruptcy it is far too kind --
the real recovery is usually near zero, and the last print before a halt is not
where holders got out. Results therefore overstate performance by an amount
that grows with how many holdings delist. `usquant.data.coverage` measures how
exposed a given run is.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from usquant.config import StrategyConfig
from usquant.portfolio import costs as cost_model


class BacktestError(ValueError):
    """Raised when a backtest cannot be run from the inputs given."""


@dataclass
class BacktestResult:
    """Everything a run produced, including what it cost and what it assumed."""

    equity: pd.Series
    holdings: pd.DataFrame
    trades: pd.DataFrame
    costs: pd.DataFrame
    liquidations: pd.DataFrame
    initial_capital: float
    caveats: list[str] = field(default_factory=list)

    @property
    def returns(self) -> pd.Series:
        return self.equity.pct_change().dropna()

    @property
    def total_cost(self) -> float:
        return float(self.costs["total"].sum()) if not self.costs.empty else 0.0

    def summary(self) -> str:
        from usquant.backtest import metrics

        lines = [metrics.summarise(self.equity, self.initial_capital)]
        if not self.costs.empty:
            drag = self.total_cost / self.initial_capital
            lines.append(f"  trading cost   {self.total_cost:,.0f} ({drag:.2%} of initial capital)")
        if self.caveats:
            lines.append("")
            lines.append("Caveats")
            lines.extend(f"  - {c}" for c in self.caveats)
        return "\n".join(lines)


def run(
    target_weights: pd.DataFrame,
    prices: pd.DataFrame,
    config: StrategyConfig,
    *,
    initial_capital: float = 100_000.0,
    dollar_volume: pd.DataFrame | None = None,
    raw_prices: pd.DataFrame | None = None,
) -> BacktestResult:
    """Walk the price history applying target weights on a lag.

    Args:
        target_weights: Rebalance dates by ticker. Rows need not sum to one;
            whatever is not allocated is held as cash.
        prices: Daily adjusted close, sessions by ticker. Adjusted, because
            returns must include dividends.
        config: Strategy configuration, for the execution lag and cost model.
        initial_capital: Starting cash.
        dollar_volume: Daily traded value, for the spread and impact estimates.
            Without it every name is priced as the least liquid tier.
        raw_prices: Unadjusted close, used only to convert trade values into
            share counts for the per-share fee. Falls back to `prices`, which
            makes the share count wrong for names that have split but leaves
            the far larger spread and impact terms untouched.

    Returns:
        The equity curve and the record behind it.
    """
    if prices.empty:
        raise BacktestError("no price data")
    if initial_capital <= 0:
        raise BacktestError(f"initial_capital must be positive, got {initial_capital}")

    sessions = prices.index.sort_values()
    lag = config.rebalance.execution_lag_days

    schedule = _execution_schedule(target_weights.index, sessions, lag)
    if not schedule:
        raise BacktestError(
            "no rebalance date has a tradable session after the configured lag; "
            "the weights and the price history may not overlap"
        )

    share_prices = raw_prices if raw_prices is not None else prices

    cash = float(initial_capital)
    shares = pd.Series(0.0, index=prices.columns, dtype=float)
    last_seen = pd.Series(np.nan, index=prices.columns, dtype=float)

    equity_rows: dict[pd.Timestamp, float] = {}
    holding_rows: dict[pd.Timestamp, pd.Series] = {}
    trade_rows: list[dict] = []
    cost_rows: list[dict] = []
    liquidation_rows: list[dict] = []

    for session in sessions:
        quotes = prices.loc[session]

        # A name that was held and no longer prints has stopped trading. Close
        # it at the last price seen; see the module docstring on why that is
        # optimistic and cannot be improved on free data.
        vanished = shares[(shares != 0) & quotes.isna()].index
        for ticker in vanished:
            recovery = last_seen.get(ticker, np.nan)
            if np.isnan(recovery):
                continue
            proceeds = float(shares[ticker] * recovery)
            cash += proceeds
            liquidation_rows.append(
                {
                    "date": session,
                    "ticker": ticker,
                    "shares": float(shares[ticker]),
                    "price": float(recovery),
                    "proceeds": proceeds,
                }
            )
            shares[ticker] = 0.0

        last_seen = last_seen.where(quotes.isna(), quotes)

        held_value = (shares * quotes.fillna(0.0)).sum()
        nav = cash + float(held_value)

        if session in schedule:
            signal_date = schedule[session]
            target = target_weights.loc[signal_date].reindex(prices.columns).fillna(0.0)

            tradable = quotes.notna() & (quotes > 0)
            # A target in a name that is not quoting today cannot be bought.
            target = target.where(tradable, 0.0)

            target_value = target * nav
            current_value = shares * quotes.fillna(0.0)
            trade_value = (target_value - current_value).where(tradable, 0.0)

            breakdown = cost_model.estimate(
                trade_value,
                config.costs,
                prices=share_prices.loc[session] if session in share_prices.index else None,
                dollar_volume=dollar_volume.loc[session]
                if dollar_volume is not None and session in dollar_volume.index
                else None,
            )

            # Costs are paid out of cash, so the book buys slightly less than
            # the uncosted target. Charging them after sizing would let the
            # backtest hold more than it could afford.
            payable = breakdown.total
            investable = max(nav - payable, 0.0)
            scaled_target = target_value * (investable / nav) if nav > 0 else target_value * 0.0

            new_shares = (scaled_target / quotes.where(tradable)).fillna(0.0)
            shares = new_shares
            cash = investable - float((shares * quotes.fillna(0.0)).sum())
            nav = cash + float((shares * quotes.fillna(0.0)).sum())

            for ticker, value in trade_value[trade_value != 0].items():
                trade_rows.append(
                    {
                        "date": session,
                        "signal_date": signal_date,
                        "ticker": ticker,
                        "value": float(value),
                    }
                )
            cost_rows.append(
                {
                    "date": session,
                    "signal_date": signal_date,
                    "notional": float(trade_value.abs().sum()),
                    "commission": breakdown.commission,
                    "regulatory": breakdown.regulatory,
                    "spread": breakdown.spread,
                    "impact": breakdown.impact,
                    "total": breakdown.total,
                }
            )

        equity_rows[session] = nav
        holding_rows[session] = (shares * quotes.fillna(0.0)) / nav if nav > 0 else shares * 0.0

    equity = pd.Series(equity_rows, name="equity").sort_index()
    holdings = pd.DataFrame(holding_rows).T.sort_index()

    caveats = [
        "Delisted holdings are closed at their last observed price. For a "
        "bankruptcy the real recovery is far lower, so returns are overstated.",
    ]
    if dollar_volume is None:
        caveats.append(
            "No volume data supplied: every trade was priced at the widest spread tier "
            "and market impact was not charged at all."
        )
    if raw_prices is None:
        caveats.append(
            "No unadjusted prices supplied: per-share fees used adjusted prices, so share "
            "counts are wrong for names that have split."
        )

    return BacktestResult(
        equity=equity,
        holdings=holdings,
        trades=pd.DataFrame(trade_rows),
        costs=pd.DataFrame(cost_rows),
        liquidations=pd.DataFrame(liquidation_rows),
        initial_capital=float(initial_capital),
        caveats=caveats,
    )


def _execution_schedule(
    signal_dates: pd.Index, sessions: pd.DatetimeIndex, lag: int
) -> dict[pd.Timestamp, pd.Timestamp]:
    """Map each execution session to the signal date it came from.

    The lag counts trading sessions, not calendar days, so a signal produced on
    a Friday close executes on the Monday rather than over the weekend.
    """
    if lag < 1:
        raise BacktestError(
            f"execution_lag_days must be at least 1, got {lag}. Trading at the close a signal "
            f"was derived from is not achievable."
        )

    positions = {session: i for i, session in enumerate(sessions)}
    schedule: dict[pd.Timestamp, pd.Timestamp] = {}

    for signal_date in sorted(signal_dates):
        # The signal is known after the close of the last session at or before
        # its date, so execution is `lag` sessions after that one.
        prior = sessions[sessions <= signal_date]
        if len(prior) == 0:
            continue
        index = positions[prior[-1]] + lag
        if index < len(sessions):
            schedule[sessions[index]] = signal_date

    return schedule
