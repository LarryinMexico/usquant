# CLAUDE.md

Project knowledge base. Read this before changing anything.

No emoji anywhere in this repository.

## What this is

A US equity cross-sectional machine learning stock selection system: monthly
rebalancing, 30-50 holdings, long only. The goal is automated trading with real
capital, with the full loop automated (data ingest, factor computation, model
retraining, order placement, reconciliation, monitoring).

**Current status: pre-data. Nothing has been backtested. No capital is at
risk.** The data layer is being built; the Sharadar subscription is not yet
active, so no real market data has ever been loaded. Any performance number
produced before Phase 1's live-data verification passes is meaningless.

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

## Two correctness rules that are easy to get wrong

Both are enforced in code and covered by tests. Do not weaken them.

**Point-in-time fundamentals.** Sharadar does not filter for you. A quarterly
report has `reportperiod` (the period end, e.g. 3/31) and `datekey` (when it
was filed, e.g. 5/15). Joining on `reportperiod` gives the model six weeks of
information it could not have had. Always filter `dimension == 'ARQ'` (as
reported, never restated) **and** `datekey <= as_of_date`.

**`closeadj` versus `close`.** Returns use `closeadj`, which is adjusted for
splits and dividends. Price-level filters -- "price above $5" -- must use the
raw `close`. `closeadj` is rebased to the present, so filtering history with it
applies a future adjustment factor to the past. This is a quiet lookahead that
survives casual review.

## Layout

```
config/          strategy.yaml, universe.yaml -- the only parameter definitions
src/usquant/
  config.py      typed, validated loading of the above
  data/          Sharadar client, local store, point-in-time universe, quality gate
  features/      factor registry and cross-sectional pipeline
  model/         purged walk-forward splits, fold-internal factor selection, training
  portfolio/     construct (shared by backtest and live), risk limits, cost model
  backtest/      vectorised engine and metrics
  execution/     broker protocol, Alpaca adapter, append-only ledger, daily runner
  reporting/     tearsheets and dashboards
tests/           imports src/usquant directly; no re-implementations
data/            local Sharadar mirror (gitignored, reproducible)
artifacts/       models, predictions, weights, reports (gitignored, reproducible)
```

## Commands

```bash
uv sync --all-extras        # create/refresh the environment
uv run pytest               # unit tests, no API key or network needed
uv run pytest -m live       # tests that hit the real Sharadar API (needs a key)
uv run ruff check .         # lint
uv run ruff format .        # format

uv run usquant config       # print the loaded configuration
uv run usquant sync         # mirror Sharadar locally, then run the quality gate
uv run usquant sync sep sf1 --full   # refetch specific tables from scratch
```

Python is pinned to 3.12 via `.python-version`. The system interpreter is
3.14, which does not yet have reliable wheels across the scientific stack; do
not run this project with it.

## Environment

Copy `.env.example` to `.env`. `NASDAQ_DATA_LINK_API_KEY` is required only for
data sync. Alpaca paper credentials are free and need no funded account.

## Rules for changing things

- Changing a strategy parameter means editing YAML, never Python.
- Adding a factor means adding a pure function to the registry plus a test.
- A test that does not import the module it tests is not a test.
- Before trusting any new metric, ask what would make it wrong, then write the
  test that would catch that.
- Do not look at backtest performance numbers before Phase 4. Seeing them early
  is how the previous project ended up tuning parameters against its own test
  set.

## What exists

- `config` -- validated parameter loading. Rejects the contradictions the old
  project shipped (unreachable weight caps, zero purge, label horizon longer
  than the purge gap).
- `data.schema` -- explicit Sharadar table definitions, so upstream renames
  fail at sync rather than becoming absent factor values later.
- `data.client` -- `SharadarClient` protocol, a Nasdaq Data Link
  implementation, and an in-memory fake used throughout the tests.
- `data.store` -- parquet mirror queried through DuckDB, incremental via
  `lastupdated` so restatements are picked up as well as new rows.
- `data.pit` -- the point-in-time join. See the rules above.
- `data.universe` -- point-in-time membership including delisted names, with
  the raw-close price screen.
- `data.quality` -- the gate. Missing rates, price sanity, date continuity,
  unexplained extreme moves, row-count regressions, and a check that
  `datekey` really is a filing date.

## Known limitations

- **No market data has ever been loaded.** The data layer is verified against
  synthetic fixtures only. Real-data verification is pending the Sharadar
  subscription: delisted-name spot checks (SIVB, BBBY, ATVI, TWTR, VMW),
  `closeadj` cross-checked against another source, a real restatement, and
  universe counts over time.
- No factors, model, backtest, or execution code exists yet.
- The broker abstraction targets Alpaca paper first. Alpaca's availability to
  Taiwan residents has not been confirmed with their support team.

## Testing approach

Correctness rules are verified by mutation, not just by assertion. Breaking a
guard must make a specific test fail. This has been checked for: the config
guards, the `datekey` filter and the reportperiod-instead-of-datekey mistake,
the raw-close price screen, adjusted-price returns, and the survivorship
filter. When adding a rule, break it deliberately once and confirm something
goes red.
