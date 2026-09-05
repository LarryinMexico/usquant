# CLAUDE.md

Project knowledge base. Read this before changing anything.

No emoji anywhere in this repository.

## What this is

A US equity cross-sectional machine learning stock selection system: monthly
rebalancing, 30-50 holdings, long only. The goal is automated trading with real
capital, with the full loop automated (data ingest, factor computation, model
retraining, order placement, reconciliation, monitoring).

**Current status: archived, September 2026.** The full pipeline runs on real
data and the strategy has no edge. Section 10 of the research log settles it:
regressed on SPY over its traded window the strategy shows beta 1.22 and alpha
of -0.6% a year at t = -0.09, and SPY held at that same 1.22 beats it on
return, volatility, Sharpe and drawdown at once. The returns it produced were
the market exposure it carried. No capital was ever at risk.

**Read `docs/RESEARCH_LOG.md` before proposing an experiment.** It records what
has been tested and what it showed, including the negative results. Four
directions are closed and re-measuring any of them wastes a session: the
original seventeen-factor library; SEC Form 4 insider transactions, built and
measured over 3.4M transactions; the horizon axis, empty at three, six and
twelve months; and portfolio construction, which section 10 closes by showing
there is no alpha for any construction to act on. The model is closed too --
see the noise floor below.

If work resumes here, the likely reason is that the infrastructure is wanted
for something else. It is worth reusing; the strategy is not.

The infrastructure being sound and the strategy being worthless are separate
conclusions. Keep them separate.

## History: this replaces a Taiwan equity project

The repository previously held a Taiwan stock ML project. It was removed, not
migrated -- see tag `legacy-tw-final` for the last commit with those files.

That project had twenty-one identified defects. Understanding five of them is
necessary, because most of the design decisions here exist specifically to make
them impossible to repeat:

1. **Strategy logic was duplicated three times.** The backtest, the live
   trader, and the report generator each built positions independently. They
   had drifted into materially different strategies: 5 vs 5 vs 30 holdings,
   three different fee rates, a stop-loss in one and not the others, a monthly
   regime filter in one and a daily one in another. The backtest validated
   something nobody was trading.
2. **Factor signs were chosen using the whole sample.** Momentum, RSI, and
   institutional-flow factors were negated based on IC measured over the entire
   period including the test window. Worse, for a tree model `x` and `-x` are
   equivalent splits, so the negation did nothing to predictions -- the
   reported improvement was pure noise being read as alpha.
3. **Prices were never adjusted for dividends or splits.** Every price factor
   and the equity curve absorbed ex-dividend gaps as losses, while the
   benchmark used dividend-adjusted data. A large part of the apparent
   underperformance was an artefact of comparing two different price
   conventions.
4. **The universe contained only currently listed stocks.** Delisted companies
   were absent, so the backtest selected from survivors only.
5. **Tests re-implemented the code they tested.** No test imported the real
   modules. Twenty-five tests passed while the shipped weight cap was dead
   code.

## Design principles

Each maps to a defect above. Violating one is a correctness bug, not a style
preference.

1. **Single source of truth for parameters.** Everything strategy-related lives
   in `config/strategy.yaml` and `config/universe.yaml`, loaded through
   `usquant.config`. Never hardcode a parameter that belongs there.
2. **One position-construction function.** `usquant.portfolio.construct` is the
   only place signals become weights. The backtest and the live executor call
   it. If you find yourself writing weight logic anywhere else, stop.
3. **Point-in-time data, delisted names included.** The universe on a given
   date reflects what was knowable and tradable on that date.
4. **Factors are pure functions in a registry.** Individually testable,
   individually measurable.
5. **Factor direction and selection happen inside the training fold.** Signed
   IC, never absolute IC, never full-sample.
6. **Costs are a module, not scattered constants.**
7. **The ledger is append-only and reconciled against the broker daily.**
8. **CI is a gate.** Lint and tests must pass.

## Data sources: free only

This project must cost nothing to run. That constraint is settled and shapes
the data layer.

**Fundamentals: SEC EDGAR.** Free, official, and better than a vendor feed in
one respect -- it is the primary record. Every company that ever filed is
present, including ones that later delisted, and each filing carries its own
filing date.

**Insider transactions: SEC EDGAR Form 3/4/5.** The quarterly Insider
Transactions Data Sets, structurally a sibling of the financial statement sets
and about 8 MB a quarter. One rule carries this data: only transaction codes
`P` and `S` -- open-market purchase and sale -- express a view. Grants,
option exercises and tax withholding outnumber real trades roughly two to one
and happen on vesting dates set years earlier, so aggregating them measures
the compensation calendar. See `data/sources/form345.py`.

**Prices: yfinance, with an optional Stooq bulk archive.** This is where free
hurts, and the damage was measured rather than assumed. Of six companies that
genuinely traded and then stopped -- SIVB, ATVI, TWTR, VMW, FRC, BBBY -- Yahoo
returns **nothing at all for five**.

Stooq's per-symbol CSV endpoint now serves a JavaScript proof-of-work challenge
and is unusable from a plain client; its bulk archive is CAPTCHA-gated but can
be downloaded by hand and read by `sources/stooq.py`. yfinance is therefore the
working source, and the only one that supplies dividend-adjusted prices.

**A second hazard, worse than absence: ticker reuse.** The sixth name, BBBY,
came back with 1,409 rows and no gap wider than a holiday weekend -- because
the symbol passed from Bed Bath & Beyond (bankrupt May 2023, trading at
pennies) to Beyond Inc, which trades around $15. One continuous series, two
unrelated companies, nothing in the prices to reveal it. `quality.check_ticker_reuse`
detects this from the listing register, where each company keeps its own CIK
and active window.

**The consequence, stated plainly: some survivorship bias is unavoidable, so
backtest returns are biased upward by an amount we can bound but not remove.**
Results are usable for comparing variants and for cost sensitivity. They are
not usable as an estimate of what the strategy would have earned. See
`data/coverage.py`, which measures the gap per rebalance date; its summary must
be printed on every backtest report.

Two choices limit the damage. The universe requires a $2B minimum market cap,
because delisting among large caps is usually acquisition at a premium --
omitting those understates returns, an error in the safe direction -- whereas
among small caps it is bankruptcy, which flatters. And the listed universe is
derived from EDGAR rather than from whichever tickers the price source still
serves, so the gap is measurable instead of invisible.

## Two correctness rules that are easy to get wrong

Both are enforced in code and covered by tests. Do not weaken them.

**Point-in-time fundamentals.** A quarterly report has `period_end` (the fiscal
period end, e.g. 3/31) and `filed` (when it reached the regulator, e.g. 5/15).
Joining on `period_end` gives the model six weeks of information it could not
have had. Always filter `filed <= as_of_date`. Restatements need no special
handling: a restatement is a later filing of the same period, a separate row
with its own filing date, so a query as of an earlier date returns the original
figures.

**`close_adj` versus `close`.** Returns use `close_adj`, which is adjusted for
splits and dividends. Price-level filters -- "price above $5" -- must use the
raw `close`. `close_adj` is rebased to the present, so filtering history with it
applies a future adjustment factor to the past. This is a quiet lookahead that
survives casual review.

Both are prices and both must be positive. An adjusted close is the raw close
times a strictly positive factor, so a zero is impossible -- and yfinance
emits them anyway. Returns are computed from `close_adj`, so a zero becomes an
infinite return, and one infinity dominates every cross-sectional statistic it
reaches. Rejected at the adapter and checked by the gate.

## Layout

```
config/          strategy.yaml, universe.yaml -- the only parameter definitions
src/usquant/
  config.py      typed, validated loading of the above
  data/          sources, sync wiring, local store, point-in-time joins, universe, coverage, quality gate
  features/      factor registry and cross-sectional pipeline
  model/         purged walk-forward splits, fold-internal factor selection, training
  portfolio/     construct (shared by backtest and live), risk limits, cost model
  backtest/      vectorised engine and metrics
  research/      IC measurement, multiple-testing correction, split-half test
  execution/     empty. Broker protocol and ledger, if a strategy ever earns one
  reporting/     empty
tests/           imports src/usquant directly; no re-implementations
data/            local source mirror (gitignored, reproducible)
artifacts/       models, predictions, weights, reports (gitignored, reproducible)
```

## Commands

```bash
uv sync --all-extras        # create/refresh the environment
uv run pytest               # unit tests, no network or credentials needed
uv run pytest -m live       # tests that hit a real source (none yet)
uv run ruff check .         # lint
uv run ruff format .        # format

uv run usquant config       # print the loaded configuration
uv run usquant check        # run the quality gate over the stored tables
uv run usquant sync         # mirror sources locally, then gate what arrived
uv run usquant research     # factor ICs, Bonferroni correction, split-half test
uv run usquant noise        # how much the backtest moves when nothing changes
uv run usquant horizons     # the library graded at 1, 3, 6 and 12 month horizons
uv run usquant backtest --start 2015-01-01   # walk-forward vs the benchmarks
uv run usquant attribution  # split a stored backtest into beta and alpha
```

`--start` on `research` and `backtest` is the panel start, not the first test
date. `model.train_months` is 60, so the first fold predicts five years in; a
backtest started in 2020 produces four folds in 2025 rather than the twenty-five
from 2020 that the research log reports.

Beating a benchmark is not the same as adding something to it. A book carrying
more market exposure than the index out-returns the index in a rising market on
that alone, so a favourable side-by-side table means nothing until the return
is regressed on the benchmark. `usquant attribution` does that, and
`usquant backtest` now prints it. Every claim of an edge has to survive it:
this strategy did not (beta 1.22, alpha -0.6%/yr, t = -0.09, RESEARCH_LOG
section 10).

Performance is measured from the first rebalance, never from the panel start,
and the benchmark uses the same window. This is not a presentational nicety:
measuring the panel is what produced the most-quoted figure in the research
log, a CAGR of 10.9% for a strategy that actually returned 19.5%, because 46%
of the equity curve was the book sitting in cash before the first fold. The
benchmark was measured over the traded window regardless, so the comparison
was between two different denominators. See RESEARCH_LOG section 3.

Python is pinned to 3.12 via `.python-version`. The system interpreter is
3.14, which does not yet have reliable wheels across the scientific stack; do
not run this project with it.

## Environment

Copy `.env.example` to `.env`. Nothing in the data layer requires a key --
EDGAR and Stooq are open. Alpaca credentials are optional and unused for now.

## Rules for changing things

- Changing a strategy parameter means editing YAML, never Python.
- Adding a factor means adding a pure function to the registry plus a test.
- A test that does not import the module it tests is not a test.
- Before trusting any new metric, ask what would make it wrong, then write the
  test that would catch that.
- Do not look at backtest performance numbers before Phase 4. Seeing them early
  is how the previous project ended up tuning parameters against its own test
  set.
- Every number that reaches `docs/RESEARCH_LOG.md` must be regenerable by a
  committed command. The log once carried a full factor study and a backtest
  produced by scripts that were never committed, so the conclusions could not
  be re-derived, audited, or checked against a later change. An analysis
  written in a scratch file is not a result.
- A new factor is measured before it is traded, against a threshold written
  down first. `usquant research` reports the Bonferroni correction next to the
  t-statistics for this reason: with twenty factors, one clearing t > 2 is the
  null hypothesis, not a finding.
- Overlapping labels deflate t by the square root of the overlap. Any measure
  built on multi-period returns has to do this; without it a longer horizon is
  more significant for arithmetic reasons and the result is indistinguishable
  from a discovery.
- A backtest improvement is not believed until it clears the noise floor, and
  is compared paired rather than run against run. `usquant noise` measures
  both. Three factors that predict nothing move CAGR by a point; the spread
  across twelve such perturbations is 5.6 points. Most "improvements" smaller
  than that are the selection reshuffling.

## What exists

- `config` -- validated parameter loading. Rejects the contradictions the old
  project shipped (unreachable weight caps, zero purge, label horizon longer
  than the purge gap).
- `data.schema` -- canonical, source-neutral table definitions. Sources adapt
  into them, so swapping a provider touches only an adapter, and a renamed
  upstream column fails at ingest rather than becoming an absent factor later.
- `data.source` -- the `Source` protocol, shared normalisation, and an
  in-memory fake used throughout the tests.
- `data.store` -- parquet mirror queried through DuckDB, incremental where a
  table has a version column.
- `data.pit` -- the point-in-time join. See the rules above.
- `data.universe` -- point-in-time membership including delisted names, with
  the raw-close price screen.
- `data.coverage` -- measures the survivorship gap the free price sources
  leave. Must be reported alongside every result. Its denominator must never
  be built from a frame that has already dropped unresolvable companies; that
  mistake has now been made three separate ways and each time it reported
  near-perfect coverage. `pipeline.Panels` carries `all_fundamentals`
  unresolved for this reason.
- `data.quality` -- the gate. Missing rates, price sanity, date continuity,
  unexplained extreme moves, row-count regressions, and a check that `filed`
  really is a filing date.
- `model.splits` -- purged walk-forward with fit/val, val/test, and embargo
  gaps.
- `data.sync` -- which adapter serves which table, in dependency order. Prices
  need the symbol list the listing register produces, so a sync that ran them
  the other way round would fetch nothing and report success.
- `research.horizons` -- the library graded against longer forward returns.
  Deflates t by the square root of the label overlap: a twelve-month return
  sampled monthly repeats eleven twelfths of itself, and uncorrected this
  produced t = 8.2 where the honest figure is 2.4. Both are printed.
- `research.noise` -- how much the backtest moves under perturbations that
  carry no information. One standard deviation is 1.6 points of CAGR, so an
  improvement under three points is not evidence. Also runs the no-fitting
  baseline: the same fold-selected factors averaged rather than weighted by a
  model. Comparisons are paired, because the difference of two noisy runs is
  noisier than either.
- `research.attribution` -- the regression of strategy returns on a benchmark's
  over the traded window. Answers the question the side-by-side performance
  table structurally cannot: a book holding more market than the index will
  out-return it in a rising market whether or not its selection is worth
  anything. It found beta 1.22 and alpha -0.6%/yr at t = -0.09, which is what
  closed the strategy question. Self-regression control raises rather than
  warns. `pipeline.report` prints it on every backtest, so the question is
  asked whether or not anyone thinks to ask it.
- `research.ic` -- the measurement harness: IC table, Bonferroni threshold,
  split-half persistence, and oracle/noise controls that raise rather than
  warn. It reads the whole sample deliberately, which is legitimate only
  because it answers "is there anything here" and never feeds a model.
  Fold-internal selection stays in `model.selection`.

## Known limitations

- **Survivorship bias is present and unremovable on free data.** Coverage of
  the investable universe runs 71-90% over the backtest window, mean 82% as
  re-measured in August 2026. Of companies that stopped filing, only 2.3% still
  resolve to a ticker. Backtest returns are biased upward by an amount that can
  be bounded but not removed. `data/coverage.py` measures it and its summary
  must appear on every result.
- **Coverage decays going back in time**, so a longer backtest is worse, not
  better. This inverts the usual instinct.
- **Market capitalisation is derived**, not sourced: price times the share
  count from the latest filing knowable on each date. Free data does not supply
  it.
- **Delisted holdings are liquidated at their last observed price.** Right for
  an acquisition, far too kind for a bankruptcy where real recovery is near
  zero.
- **Spread assumptions are assumed, not measured.** With no quote data the four
  liquidity tiers cannot be calibrated, and they account for roughly 90% of the
  modelled trading cost.
- **Stooq's per-symbol endpoint is dead** (JavaScript challenge as of August
  2026). yfinance is the working price source; the Stooq bulk archive still
  works via manual download.
- No execution layer. `execution/` is empty. Building one for a strategy with
  a worse Sharpe and twice the drawdown of an index fund would be building a
  machine to lose money efficiently.
- The SEC publishes its insider datasets a quarter or so behind the financial
  statement sets, so `usquant sync insider` cannot always reach the same end
  date as the rest.

## Testing approach

Correctness rules are verified by mutation, not just by assertion. Breaking a
guard must make a specific test fail. This has been checked for: the config
guards, the `datekey` filter and the reportperiod-instead-of-datekey mistake,
the raw-close price screen, adjusted-price returns, the survivorship filter,
the coverage denominator, and the two rules that carry the insider data --
open-market transaction codes only, and trailing windows over the filing date
rather than the transaction date. When adding a rule, break it deliberately
once and confirm something goes red.
