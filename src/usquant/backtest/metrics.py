"""Performance measurement.

Deliberately plain. Every figure here is computed from the equity curve and
nothing else, so none of them can be quietly improved by a different choice of
benchmark or window.

Two notes on convention, since both are places where numbers get flattered
without anyone lying:

- **Sharpe is annualised from daily returns** by the square root of 252. That
  assumes returns are independent day to day. For a monthly-rebalanced book
  they are not quite, so the figure runs slightly high; it is reported this way
  because it is the convention, not because it is exact.
- **Drawdown is measured on the daily curve**, not on month ends. Monthly
  sampling hides intra-month troughs and can halve a reported drawdown. The
  previous project reported drawdowns from a monthly series.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TRADING_DAYS = 252


@dataclass(frozen=True, slots=True)
class Performance:
    total_return: float
    cagr: float
    volatility: float
    sharpe: float
    sortino: float
    max_drawdown: float
    drawdown_days: int
    hit_rate: float
    n_days: int


def performance(equity: pd.Series, initial_capital: float | None = None) -> Performance:
    """Summary statistics from an equity curve."""
    curve = equity.dropna().sort_index()
    if len(curve) < 2:
        return Performance(*([float("nan")] * 6 + [0, float("nan"), len(curve)]))

    start = float(initial_capital) if initial_capital is not None else float(curve.iloc[0])
    daily = curve.pct_change().dropna()

    years = (curve.index[-1] - curve.index[0]).days / 365.25
    total = float(curve.iloc[-1] / start - 1)
    cagr = float((curve.iloc[-1] / start) ** (1 / years) - 1) if years > 0 else float("nan")

    volatility = float(daily.std() * np.sqrt(TRADING_DAYS))
    sharpe = (
        float(daily.mean() / daily.std() * np.sqrt(TRADING_DAYS))
        if daily.std() > 0
        else float("nan")
    )

    downside = daily[daily < 0]
    sortino = (
        float(daily.mean() / downside.std() * np.sqrt(TRADING_DAYS))
        if len(downside) > 1 and downside.std() > 0
        else float("nan")
    )

    drawdown = curve / curve.cummax() - 1
    return Performance(
        total_return=total,
        cagr=cagr,
        volatility=volatility,
        sharpe=sharpe,
        sortino=sortino,
        max_drawdown=float(drawdown.min()),
        drawdown_days=int(_longest_drawdown(curve)),
        hit_rate=float((daily > 0).mean()),
        n_days=len(curve),
    )


def _longest_drawdown(curve: pd.Series) -> int:
    """Longest run of sessions spent below a previous peak."""
    underwater = curve < curve.cummax()
    longest = current = 0
    for below in underwater:
        current = current + 1 if below else 0
        longest = max(longest, current)
    return longest


def drawdown_series(equity: pd.Series) -> pd.Series:
    curve = equity.dropna().sort_index()
    return curve / curve.cummax() - 1


def turnover(holdings: pd.DataFrame) -> pd.Series:
    """Fraction of the book replaced between consecutive observations.

    The first observation is excluded. It has no predecessor, and opening a
    position is not turnover -- counting it inflates the first period and, over
    a short sample, the average.
    """
    if len(holdings) < 2:
        return pd.Series(dtype=float)
    return (holdings.diff().abs().sum(axis=1) / 2).iloc[1:]


def summarise(equity: pd.Series, initial_capital: float | None = None) -> str:
    stats = performance(equity, initial_capital)
    return "\n".join(
        [
            "Performance",
            f"  total return   {stats.total_return:>8.1%}",
            f"  CAGR           {stats.cagr:>8.1%}",
            f"  volatility     {stats.volatility:>8.1%}",
            f"  Sharpe         {stats.sharpe:>8.2f}",
            f"  Sortino        {stats.sortino:>8.2f}",
            f"  max drawdown   {stats.max_drawdown:>8.1%}",
            f"  longest slump  {stats.drawdown_days:>8,} sessions",
            f"  positive days  {stats.hit_rate:>8.1%}",
        ]
    )


def compare(curves: dict[str, pd.Series], initial_capital: float | None = None) -> pd.DataFrame:
    """Side-by-side statistics for several equity curves."""
    rows = []
    for name, curve in curves.items():
        stats = performance(curve, initial_capital)
        rows.append(
            {
                "strategy": name,
                "total_return": stats.total_return,
                "cagr": stats.cagr,
                "volatility": stats.volatility,
                "sharpe": stats.sharpe,
                "max_drawdown": stats.max_drawdown,
            }
        )
    return pd.DataFrame(rows)
