"""The factor registry.

Every factor is a pure function of a fixed input bundle, registered by name.
That buys three things the old project lacked: each factor can be unit tested
on its own, each can have its predictive content measured separately, and the
whole set can be swept by a single property test that no factor sees the
future.

**Factors are never sign-corrected here.** They return their natural value --
higher momentum is a higher number, higher leverage is a higher number -- and
the model learns which direction pays. The old project negated factors by hand
based on information criteria measured over the entire sample, test period
included, which is a lookahead. It also had no effect on the tree model it fed,
since a decision tree splits `x` and `-x` identically, so the improvement
attributed to those flips was noise being read as alpha. Both mistakes are
avoided by simply not doing it.

Every factor returns a wide frame indexed by the rebalance dates, columns by
ticker. Price factors compute on the daily panel and are sampled with
`as_of_sample`, which takes the last observation at or before each rebalance
date and can therefore never reach forward. Fundamental factors read the
point-in-time panel, which was resolved by filing date upstream in
`usquant.data.pit`.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import pandas as pd


class FactorError(ValueError):
    """Raised when a factor is misdeclared or cannot be computed."""


@dataclass(frozen=True, slots=True)
class FactorInputs:
    """Everything a factor is allowed to see.

    Passing one bundle rather than loose frames means a factor cannot quietly
    reach for a data source nobody audited, and the no-lookahead property test
    knows exactly what to perturb.

    Attributes:
        dates: Rebalance dates. Every factor returns a frame indexed by these.
        close_adj: Daily split- and dividend-adjusted close, for returns.
        close: Daily raw close, for price levels. Never for returns.
        volume: Daily share volume.
        dollar_volume: Daily traded value.
        market_cap: Daily market capitalisation.
        fundamentals: Point-in-time fundamentals, indexed by
            (as_of_date, ticker), already resolved by filing date.
        insider: Long frame of Form 4 transactions, one row per reported trade,
            carrying its own `filed` date. Unlike `fundamentals` this arrives
            unresolved, because an insider factor is an aggregate over a
            trailing window of filings rather than a snapshot of the latest
            one -- so the window, not a join, is what enforces point-in-time
            correctness. Every consumer must bucket on `filed` and never on
            `trans_date`; see `usquant.data.sources.form345`.
    """

    dates: pd.DatetimeIndex
    close_adj: pd.DataFrame
    close: pd.DataFrame
    volume: pd.DataFrame
    dollar_volume: pd.DataFrame
    market_cap: pd.DataFrame
    fundamentals: pd.DataFrame
    # Defaulted so every existing construction site keeps working; a factor
    # that needs it must handle the empty frame rather than assume presence.
    insider: pd.DataFrame = field(default_factory=pd.DataFrame)

    def fundamental(self, column: str) -> pd.DataFrame:
        """A fundamental field as a wide frame on the rebalance dates.

        Missing entries stay missing. A company that has not filed is absent,
        which is different from having reported a zero, and collapsing the two
        would feed the model a fact that was never stated.
        """
        if self.fundamentals.empty or column not in self.fundamentals.columns:
            return pd.DataFrame(index=self.dates, columns=self.close_adj.columns, dtype=float)

        wide = self.fundamentals[column].unstack(level=-1)
        return wide.reindex(index=self.dates, columns=self.close_adj.columns)


@dataclass(frozen=True, slots=True)
class Factor:
    name: str
    fn: Callable[[FactorInputs], pd.DataFrame]
    category: str
    description: str

    def compute(self, inputs: FactorInputs) -> pd.DataFrame:
        result = self.fn(inputs)
        if not isinstance(result, pd.DataFrame):
            raise FactorError(f"factor {self.name!r} returned {type(result).__name__}, not a frame")
        # Reindexing here rather than trusting each factor keeps the contract
        # in one place, and makes a factor that quietly returns the wrong dates
        # produce missing values instead of a silent misalignment.
        return result.reindex(index=inputs.dates, columns=inputs.close_adj.columns)


@dataclass
class Registry:
    factors: dict[str, Factor] = field(default_factory=dict)

    def add(self, factor: Factor) -> None:
        if factor.name in self.factors:
            raise FactorError(f"factor {factor.name!r} is already registered")
        self.factors[factor.name] = factor

    def get(self, name: str) -> Factor:
        try:
            return self.factors[name]
        except KeyError:
            raise FactorError(
                f"unknown factor {name!r}; registered: {sorted(self.factors)}"
            ) from None

    def names(self) -> list[str]:
        return sorted(self.factors)

    def by_category(self) -> dict[str, list[str]]:
        grouped: dict[str, list[str]] = {}
        for name in self.names():
            grouped.setdefault(self.factors[name].category, []).append(name)
        return grouped

    def compute_all(
        self, inputs: FactorInputs, names: list[str] | None = None
    ) -> dict[str, pd.DataFrame]:
        chosen = names if names is not None else self.names()
        return {name: self.get(name).compute(inputs) for name in chosen}

    def panel(self, inputs: FactorInputs, names: list[str] | None = None) -> pd.DataFrame:
        """All factors as one long frame indexed by (date, ticker).

        The shape the model consumes.
        """
        computed = self.compute_all(inputs, names)
        if not computed:
            return pd.DataFrame()
        stacked = {name: frame.stack(future_stack=True) for name, frame in computed.items()}
        out = pd.DataFrame(stacked)
        out.index.names = ["date", "ticker"]
        return out.sort_index()


REGISTRY = Registry()


def factor(name: str, *, category: str, description: str = ""):
    """Register a factor function.

    Args:
        name: Unique identifier, used in configuration and reporting.
        category: Grouping for analysis -- momentum, value, quality and so on.
            Factors within a category tend to correlate, which matters when
            reading selection stability across folds.
        description: What the number means, in words. Written down because a
            factor whose meaning has to be reverse-engineered from code is one
            nobody will question later.
    """

    def wrap(fn: Callable[[FactorInputs], pd.DataFrame]):
        REGISTRY.add(
            Factor(name=name, fn=fn, category=category, description=description or fn.__doc__ or "")
        )
        return fn

    return wrap


# ─── Shared helpers ───────────────────────────────────────────────────────────


def as_of_sample(daily: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Take each name's last daily observation at or before each rebalance date.

    The only sanctioned way to move from the daily panel to the rebalance grid.
    A plain `reindex` would return missing values whenever a rebalance date is
    not itself a trading session, and interpolation or a backward fill would
    reach forward -- which is the entire failure this project exists to avoid.
    """
    if daily.empty:
        return pd.DataFrame(index=dates, columns=daily.columns, dtype=float)
    ordered = daily.sort_index()
    return ordered.reindex(ordered.index.union(dates)).ffill().reindex(dates)


def safe_divide(numerator: pd.DataFrame, denominator: pd.DataFrame) -> pd.DataFrame:
    """Element-wise division where a non-positive denominator yields missing.

    A ratio against zero or negative book value is not a small number or a
    large one; it is undefined, and letting it through as an infinity would
    dominate every cross-sectional statistic computed afterwards.
    """
    safe = denominator.where(denominator > 0)
    return numerator / safe
