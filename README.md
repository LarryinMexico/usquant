# usquant

US equity cross-sectional machine learning stock selection: monthly
rebalancing, 30-50 holdings, long only. Built for automated execution against a
broker API.

**Status: built, tested, and shown not to work.** The pipeline runs end to end
on real data. The strategy earns slightly more than SPY while running 1.5 times
its volatility and twice its drawdown -- Sharpe 0.81 against 1.06 -- and none of
its twenty factors survives a multiple-testing correction or a split-sample
test, including three built on SEC Form 4 insider transactions that were
supposed to be the promising direction. No capital is at risk and none should
be.

The infrastructure being sound and the strategy being worthless are separate
conclusions. See [docs/RESEARCH_LOG.md](docs/RESEARCH_LOG.md) for what was
measured and what it showed, including the negative results.

## Quick start

```bash
uv sync --all-extras
uv run pytest
```

No API key or network access is required for the test suite.

To rebuild the data and regenerate the findings:

```bash
cp .env.example .env          # then set SEC_USER_AGENT to "your-name your@email"
uv run usquant sync           # mirror EDGAR and yfinance locally, then gate it
uv run usquant research       # factor ICs, Bonferroni, split-half test
uv run usquant backtest --start 2015-01-01   # walk-forward vs the benchmarks
```

`sync` is incremental; the first full run takes hours, mostly waiting on
yfinance.

`--start` on `backtest` is the panel start, not the first test date. The model
trains on five years before it predicts anything, so a panel starting in 2020
produces its first fold in 2025. Start in 2015 to get out-of-sample results
from 2020.

## Data, and an honest caveat

The project runs on free sources only:
[SEC EDGAR](https://www.sec.gov/data-research/sec-markets-data/financial-statement-data-sets)
for fundamentals and insider transactions -- the primary record, carrying every
filing's own filing date -- and yfinance for prices.

That choice has a cost worth stating up front. No free price source carries
clean history for companies that have since delisted, so the backtest cannot be
fully survivorship-bias free. One published comparison of the same strategy
measured 11.7% CAGR / 0.91 Sharpe on current constituents against
[6.1% CAGR / 0.57 Sharpe once delistings were included](https://concretumgroup.com/how-to-construct-a-survivorship-bias-free-database-in-norgate-using-python/)
-- the effect is large.

What this project does instead is measure it. The listed universe comes from
EDGAR, so it includes companies that later disappeared; the priced universe is
whatever a price source will serve; and `usquant.data.coverage` reports the gap
between them for every rebalance date. Results are useful for comparing
variants and testing sensitivity. They are not an estimate of what the strategy
would have earned.

## Design

See [CLAUDE.md](CLAUDE.md) for the design principles, the two correctness rules
that are easy to get wrong, and the history of the Taiwan equity project this
replaces.

## Licence

MIT. See [LICENSE](LICENSE).
