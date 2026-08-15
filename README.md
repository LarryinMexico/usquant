# usquant

US equity cross-sectional machine learning stock selection: monthly
rebalancing, 30-50 holdings, long only. Built for automated execution against a
broker API.

**Status: under construction, pre-data.** No market data has been loaded, no
backtest has been run, and no capital is at risk. Do not read any number out of
this repository as a result yet.

## Quick start

```bash
uv sync --all-extras
uv run pytest
```

No API key or network access is required for the test suite.

## Data, and an honest caveat

The project runs on free sources only:
[SEC EDGAR](https://www.sec.gov/data-research/sec-markets-data/financial-statement-data-sets)
for fundamentals, which is the primary record and carries every filing's own
filing date, and Stooq with yfinance as a fallback for prices.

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
