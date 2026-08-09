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

To load market data you need a
[Sharadar Core US Equities Bundle](https://data.nasdaq.com/databases/SFA)
subscription. Copy `.env.example` to `.env` and fill in
`NASDAQ_DATA_LINK_API_KEY`.

## Why Sharadar

The universe must include delisted companies. Backtesting a stock selection
strategy against only the companies that still exist today inflates results
substantially -- one published comparison of the same strategy measured 11.7%
CAGR / 0.91 Sharpe on current constituents against
[6.1% CAGR / 0.57 Sharpe once delistings were included](https://concretumgroup.com/how-to-construct-a-survivorship-bias-free-database-in-norgate-using-python/).

Sharadar also provides fundamentals keyed by filing date rather than period
end, which is what makes an honest point-in-time join possible.

## Design

See [CLAUDE.md](CLAUDE.md) for the design principles, the two correctness rules
that are easy to get wrong, and the history of the Taiwan equity project this
replaces.

## Licence

MIT. See [LICENSE](LICENSE).
