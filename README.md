# usquant

US equity cross-sectional stock selection. Monthly rebalancing, 40 holdings,
long only, large caps, free data sources.

**Status: archived, September 2026.** The system was built, verified, and used
to establish that the strategy has no edge. That question is settled, so
development stopped. No capital was ever at risk.

## Why it was archived

The strategy's returns are fully explained by market exposure. Regressing its
daily returns on SPY over the traded window (2020-05 to 2026-07, 1,570
sessions):

| model | beta | alpha/yr | t | R2 |
|---|---|---|---|---|
| ridge | 1.22 | -0.6% | -0.09 | 0.62 |
| LightGBM | 1.25 | -4.8% | -0.74 | 0.63 |

Alpha is zero. The book held 1.22 times the market, and 1.22 times the market
is what it earned. The comparison that settles it is SPY held at that same
beta, which costs one trade a year:

| | CAGR | vol | Sharpe | max DD |
|---|---|---|---|---|
| SPY | 17.9% | 17.1% | 1.06 | -24.5% |
| **SPY x1.22** | **21.8%** | **20.7%** | **1.06** | **-29.4%** |
| Strategy (ridge) | 19.5% | 26.3% | 0.81 | -48.1% |
| Strategy (LightGBM) | 15.1% | 26.9% | 0.66 | -37.3% |

The levered index wins on return, volatility, Sharpe, and drawdown at once. No
borrowing cost closes a gap of four points of CAGR and nineteen of drawdown.

Four levers were tested and each is closed:

| Lever | Result |
|---|---|
| Factors | None of 20 clears a Bonferroni threshold. Sign persistence across a split sample is at or below chance. Includes three SEC Form 4 insider factors that were expected to be the promising direction. |
| Model | LightGBM loses to a ridge baseline. Removing the model entirely and averaging the same factors costs nothing (paired t = 1.39). Nothing is hiding in the estimator. |
| Horizon | Equally empty at 1, 3, 6, and 12 month forward returns once overlapping labels are corrected for. Uncorrected, the same data reads t = 8.2. |
| Construction | No alpha exists for any construction to work with. Rescaling risk cannot change Sharpe, and diversifying away the 16.2% idiosyncratic volatility converges on an equal-weight index that is already purchasable. |

What remains is the universe and the data, and neither can change without
changing what the project is. Paid data would reduce survivorship bias, but
survivorship bias inflates this strategy upward, so better data moves the alpha
further below zero rather than above it.

## What does work

The measurement system. It was built to make certain classes of error
impossible, and it caught several, including three separate ways of computing a
coverage denominator that reported near perfect coverage by filtering on
survivors first. Correctness rules are verified by mutation: break the rule and
a specific test fails.

The most instructive failure it caught was its own. For a year the headline
figure in the research log was wrong by nine points of CAGR, because the
strategy was annualised over a window including five years of not trading while
its benchmark was not. Every rule in the system guards against lookahead and
survivorship. None of them checks whether two numbers printed side by side were
measured the same way.

465 tests pass. Lint and format are clean. Every number in the research log is
regenerable from committed commands.

## Reproducing the findings

```bash
uv sync --all-extras
uv run pytest
```

The test suite needs no API key and no network access.

To rebuild the data and regenerate the results:

```bash
cp .env.example .env          # set SEC_USER_AGENT to "your-name your@email"
uv run usquant sync           # mirror EDGAR and yfinance, then gate what arrived
uv run usquant research       # factor ICs, Bonferroni, split-half
uv run usquant backtest --start 2015-01-01
uv run usquant attribution    # beta and alpha of the run above
uv run usquant noise          # how much the backtest moves when nothing changes
uv run usquant horizons       # the library at 1, 3, 6, and 12 month horizons
```

`sync` is incremental. The first full run takes hours, mostly waiting on
yfinance.

`--start` on `backtest` is the panel start, not the first test date. The model
trains on five years before predicting anything, so a panel starting in 2020
produces its first fold in 2025. Start in 2015 for out-of-sample results from
2020.

## Data

Free sources only.
[SEC EDGAR](https://www.sec.gov/data-research/sec-markets-data/financial-statement-data-sets)
supplies fundamentals and Form 4 insider transactions. It is the primary
record, and every filing carries its own filing date. yfinance supplies prices.

No free price source carries clean history for delisted companies, so the
backtest cannot be survivorship-bias free. Rather than ignore this, the project
measures it: the listed universe comes from EDGAR and therefore includes
companies that later disappeared, the priced universe is whatever a price
source will serve, and `usquant.data.coverage` reports the gap for every
rebalance date. Over the backtest window coverage averages 83%, with a worst
month of 73%. Of 6,307 companies that stopped filing with the SEC, 144 (2.3%)
still resolve to a ticker.

Results are useful for comparing variants and testing sensitivity. They are not
an estimate of what the strategy would have earned.

## Reading further

[docs/RESEARCH_LOG.md](docs/RESEARCH_LOG.md) records what was measured and what
it showed, including every negative result and the bugs found along the way.

[CLAUDE.md](CLAUDE.md) covers the design principles, the two correctness rules
that are easy to get wrong, and the Taiwan equity project this replaced.

## Licence

MIT. See [LICENSE](LICENSE).
