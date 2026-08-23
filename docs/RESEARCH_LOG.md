# Research log

What has been tested and what it showed. Read this before proposing an
experiment -- most of the obvious ones have been run, and the results were
negative.

Findings are recorded whether or not they are flattering. A negative result
that is written down is worth more than a positive one that is not reproducible.

---

## Summary

A cross-sectional ML stock selection strategy was built end to end and tested
on US large caps, 2020-04 to 2026-07. **It has no demonstrated edge.** On the
2026-08 reproduction it earns slightly more than SPY (19.5% against 17.9%)
while running 1.5 times the volatility and twice the drawdown, for a Sharpe of
0.81 against 1.06 -- return bought with more risk than it pays for. None of its
twenty factors survives a multiple-testing correction, and fewer keep their
sign across a split sample than coin flips would produce.

The infrastructure is sound and verified. The strategy is not. Those are
separate conclusions and should stay separate.

Every figure below was regenerated from committed commands in August 2026 --
see section 6, which also records what had to be built before that was
possible, and the three defects the attempt uncovered.

Section 7 adds a second negative result: SEC Form 4 insider transactions, the
direction section 5 named as most promising, measured and dead.

---

## 1. Data coverage: 75-83%, and that is the ceiling on free data

Free price sources drop companies that have delisted. Measured directly, with
the figures below as first recorded -- section 6 re-measures them and explains
why the headline moved to 83% over the traded window:

**Of 6,307 companies that stopped filing with the SEC, only 144 (2.3%) still
resolve to a ticker.** A company that disappears takes its price history with
it.

Coverage of the listed universe, restricted to companies large enough for the
configured universe (assets >= $2B):

| Year | Coverage |
|---|---|
| 2016 | 57.6% |
| 2018 | 65.1% |
| 2020 | 72.4% |
| 2022 | 80.2% |
| 2024 | 85.4% |
| 2026 | 88.2% |

Mean 75%. Over the backtest window, 72-88%.

Two consequences that shape everything downstream:

- **Backtest returns are biased upward** by an amount that can be bounded but
  not removed. Results are usable for comparing variants; they are not an
  estimate of what a strategy would have earned.
- **Coverage decays going back in time**, so a longer backtest is *worse*, not
  better. This inverts the usual instinct and is easy to forget.

Verified that ticker-resolvable implies priceable: of 200 sampled large caps
listed in 2019, 98.5% return quotes from yfinance. The coverage table is a real
measurement, not a proxy.

### Do not repeat this mistake

The first version of the coverage measurement filtered its denominator through
`universe.listed_on`, which screens on exchange -- and exchange is only
populated for companies the current SEC ticker mapping resolves, meaning
survivors. On 2021-06-30 that cut the denominator from 6,209 companies to
1,434 and reported 82.8% coverage. The measurement was reading its own
conclusion. `coverage.listed_denominator` now judges membership on the listing
window alone.

---

## 2. Factor ICs: no signal

17 factors across momentum, value, quality, risk, liquidity and size. Measured
over 126 monthly cross-sections, roughly 650 names each.

**The measurement was verified before the results were believed:** an oracle
factor (the forward label itself) returns IC = 1.0000 exactly; pure noise
returns 0.005. Factor values are standardised correctly. The plumbing works.

Full-sample IC, most significant first:

| Factor | IC mean | ICIR | t |
|---|---|---|---|
| leverage | 0.0235 | 0.21 | 2.4 |
| return_on_equity | 0.0168 | 0.20 | 2.3 |
| earnings_yield | 0.0190 | 0.19 | 2.1 |
| volume_trend | -0.0101 | -0.15 | -1.7 |
| sales_to_price | 0.0157 | 0.12 | 1.3 |
| ... | | | |
| mom_6_1 | 0.0017 | 0.01 | 0.1 |
| reversal_1m | -0.0011 | -0.01 | -0.1 |
| **mom_12_1** | **-0.0004** | **-0.00** | **0.0** |

Only 3 of 17 clear |t| > 2, and testing 17 factors you expect ~0.85 to clear it
by chance. The Bonferroni threshold for 17 tests is t ~= 2.9. **Nothing clears
it.**

Momentum -- the most documented anomaly in the literature -- has an IC of
essentially zero in this universe and period.

### The split-sample test is what settles it

First half 2015-2020 against second half 2021-2026:

| | |
|---|---|
| Factors keeping their sign across halves | **5 of 17** |
| Expected if all noise | **8** |
| Correlation of first-half IR to second-half IR | **+0.14** |

**Fewer factors persist than coin flips would produce.** `mom_12_1` flips from
-0.12 to +0.14. Most of the library flips.

The one thing not noise-shaped: `leverage`, `return_on_equity` and
`earnings_yield` all kept their sign *and strengthened* (0.14 to 0.30, 0.11 to
0.27, 0.09 to 0.30). These three are mechanically related -- it is one
quality/value effect measured three ways, not three findings. It is the only
candidate the data pointed at, and it is weak.

### Why this is unsurprising

Large-cap US is the most analysed equity market in existence and published
factor premia there have decayed sharply since roughly 2010. Near-zero IC on
textbook factors in a 650-name mega-cap universe is the expected result, not a
symptom of a bug.

---

## 3. Backtest: no risk-adjusted edge over a passive benchmark

25 folds, 2020-04 to 2026-07, walk-forward with purged splits.

| | CAGR | Vol | Sharpe | Max DD |
|---|---|---|---|---|
| **SPY** | **20.8%** | 17.5% | **1.17** | **-24.5%** |
| RSP (equal-weight S&P) | 18.8% | 17.7% | 1.07 | -21.4% |
| Russell 1000 | 20.6% | 17.6% | 1.16 | -25.2% |
| Strategy (ridge) | 10.9% | 18.9% | 0.64 | **-44.0%** |
| Strategy (LightGBM) | 7.9% | 18.3% | 0.51 | -32.7% |

Dominated on every dimension. Half the return, more volatility, nearly double
the drawdown.

**LightGBM lost to the ridge baseline, and still does** -- 15.1% against
19.5% on the reproduction, Sharpe 0.66 against 0.81. By the rule written into
`model/train.py` before any data was seen: a boosted model that cannot beat
ridge on the same features is not finding structure, it is fitting noise with
more parameters. The ML earns nothing here.

The true figures are probably worse. Survivorship bias inflates the strategy
upward; delisted holdings are liquidated at last observed price, which inflates
it again. Both push the same way, and the benchmarks have neither.

The one point in the strategy's favour: 2020-2026 was exceptional for mega-cap
concentration, and a 40-name diversified book structurally lags that. But
equal-weight RSP still beat it by 8 points, so this does not rescue it.

**Caveat on this specific run:** it was executed before the dust-position bug
was fixed, so the book was holding and paying spreads on immaterial remnants.
Re-running would improve the strategy's number slightly. It will not close a
10-point gap.

### Reproduction, 2026-08

25 folds, 2020-04 to 2026-07 -- the same window, from
`usquant backtest --start 2015-01-01 --end 2026-07-31`.

| | CAGR | Vol | Sharpe | Max DD |
|---|---|---|---|---|
| **SPY** | 17.9% | 17.1% | **1.06** | **-24.5%** |
| RSP | 15.6% | 17.0% | 0.94 | -21.4% |
| IWB | 17.6% | 17.1% | 1.04 | -25.2% |
| Strategy (ridge) | **19.5%** | 26.3% | 0.81 | -48.1% |
| Strategy (LightGBM) | 15.1% | 26.9% | 0.66 | -37.3% |

Coverage over this window: mean 83.0%, worst 72.7%, verdict "poor".

**The benchmark side reproduces exactly.** Measured over the original window,
2020-04-01 onward, SPY returns CAGR 20.8%, vol 17.5%, Sharpe 1.17, max
drawdown -24.5% -- all four figures identical to the table above this one. The
price data and the metrics are the same ones that produced the original
result.

**The original comparison gave the benchmark a month the strategy never
had.** The panel starts 2020-04-01 but the first rebalance is 2020-04-30, so
the book is in cash through April 2020 -- a month SPY gained 12.7%. Measured
from the first rebalance, which is now what `pipeline.report` does for both
sides, SPY is 17.9% rather than 20.8%. The error ran against the strategy,
which is why it survived review: nobody audits a number that makes their own
result look worse.

**The strategy side did not reproduce, and this is not fully explained.** CAGR
moved from 10.9% to 19.5% and volatility from 18.9% to 26.3%. The caveat on the
original run is the leading candidate -- it predated the dust-position fix, so
the book was spread across immaterial remnants rather than concentrated in 40
names, and a more diversified book has lower volatility and lower return. That
is the right direction and plausibly the right magnitude, but it was not
isolated, and the original code no longer exists to test it against. Recorded
as unexplained rather than attributed.

### The conclusion changes in letter, not in substance

"Dominated on every dimension" is no longer literally true: ridge now returns
more than SPY. It is still the wrong way round on every measure that adjusts
for risk.

- Sharpe 0.81 against 1.06. Worse per unit of risk, which is the comparison
  that matters.
- Maximum drawdown -48.1% against -24.5%. Twice as deep.
- Volatility 26.3% against 17.1% -- 1.54 times the market. Scaling SPY to the
  same volatility would return roughly 27% before financing costs, against the
  strategy's 19.5%. The extra return is bought with more risk than it pays
  for.

A retail investor holding SPY and one holding this strategy end the period
with similar money, and the second one lived through a 48% drawdown to get
there. Both survivorship bias and last-price liquidation still push the
strategy's figures upward and neither touches the benchmark.


---

## 4. Bugs found by real data or by writing tests

None of these were caught by fixtures. Recorded because the pattern matters
more than the individual defects.

| Bug | How it presented | Found by |
|---|---|---|
| 7 filings dated before their own period ended (one by 251 days) | A PIT join would surface figures months before the quarter closed | Quality gate on real data |
| Active companies appeared delisted | `last_date` was the last filing seen, so every surviving company looked delisted at the dataset's end and the universe went **empty** for all later dates | Building the first real universe |
| Coverage measurement was circular | Denominator filtered on a survivor-only field; reported 82.8% instead of ~75% | Reading the pipeline output |
| Positions never fully exited | Turnover blend shrinks an exiting holding geometrically, never reaching zero. Book reached **23 names against a target of 10**, one at literally 0.000% | Writing pipeline tests |
| `rank_order` broke on a named index | Production always names the index `ticker`; fixtures never did | First real pipeline run |
| `.gitignore` excluded the data layer from git | `data/` matched `src/usquant/data/`; the whole layer was absent from two commits while tests passed locally | Inspecting a merge |
| Non-positive `close_adj` against a positive raw close | Infinite single-day returns; one is enough to dominate any cross-sectional statistic it reaches | Quality gate after a full price sync |
| Incremental sync would stub out newly listed names | A symbol added today receives only the increment -- a few days of history, plausible enough that nothing complains | Adding three benchmark tickers |
| Coverage denominator scoped to survivors, again | Reported 99.2% while a fifth of the large-cap universe had no ticker at all | Reproducing section 1 |

The second one is the most instructive: silent, and it removed precisely the
recent stretch a live deployment would trade against.

The last one is the most humbling. It is the same defect as the third row,
written down as a lesson, and reintroduced anyway through a different frame a
year later. Section 6 records how.

---

## 5. What has NOT been tried

Directions considered and not pursued, with the reasoning, so they are not
re-derived from scratch:

- **Small caps.** Factor premia survive better there, but that is exactly where
  the free-data survivorship gap is worst (~25% coverage). Free data and small
  caps are fundamentally incompatible.
- **Long-short.** Would strip market beta and change the benchmark question
  entirely. Needs a margin account, borrow costs, and a shortable-list feed.
  Not attempted.
- **Paid data.** EODHD at roughly $20-80/month would close most of the coverage
  gap. Ruled out by the zero-cost constraint.
- **SEC Form 4 (insider transactions).** No longer untried -- see section 7.
  Built, measured, and negative. 13F institutional holdings and 8-K events
  remain untried and are now the nearest remaining EDGAR-based ideas, but
  section 7 should temper expectations: the argument for Form 4 was that it is
  less traded than price and fundamental data, and that argument was wrong.
  The same argument applies to 13F with less force, since 13F is slower,
  quarterly, and at least as widely mined.
- **Crypto.** Lower market efficiency, free data. Different project.

---

## 6. Reproduction, 2026-08 -- and what it took to make one possible

Everything above was rerun from a clean invocation of committed commands. The
purpose was not to discover anything; it was to find out whether this document
could be re-derived at all.

**It could not, before this.** `scripts/` was empty and no research script
appears anywhere in the history. `usquant sync` refused to run. Nothing
connected the CLI to `pipeline.run`. Every number in sections 1 to 3 came from
code that no longer existed, which meant no result here could be audited,
checked against a later change, or corrected if it had been wrong. That is now
fixed: `usquant sync`, `usquant research` and `usquant backtest` regenerate all
of it.

The rule that follows from this is in CLAUDE.md: a number that reaches this
document must be regenerable by a committed command.

### What reproduced

Data is broader than the original run -- the price mirror went from 2,386
tickers to 5,230, and fundamentals now reach 2026-06 rather than 2025-12.
Figures therefore shift.

The factor conclusions reproduce closely. **The backtest did not**: the
strategy's CAGR moved from 10.9% to 19.5% and its volatility from 18.9% to
26.3%, which is not fully explained. Section 3 records what is known about it
and what is not. The finding that the strategy has no risk-adjusted edge
survives -- its Sharpe is still below every benchmark -- but the specific
figures in section 3 did not come back, and saying so is the point of running
the exercise.

| | Original | Reproduction |
|---|---|---|
| Factors clearing Bonferroni | 0 of 17 | **0 of 17** |
| Top three by t | leverage, ROE, earnings_yield | **same three, same order** |
| leverage IC / t | 0.0235 / 2.4 | 0.0257 / 2.6 |
| return_on_equity IC / t | 0.0168 / 2.3 | 0.0182 / 2.5 |
| earnings_yield IC / t | 0.0190 / 2.1 | 0.0220 / 2.5 |
| mom_12_1 IC | -0.0004 | -0.0013 |
| Sign kept across halves | 5 of 17 | **5 of 17** |
| Expected if noise | 8 | 8.5 |
| First-half IR to second-half IR | +0.14 | +0.17 |

The five factors that keep their sign are `leverage`, `return_on_equity`,
`earnings_yield`, `book_to_price` and `sales_to_price` -- every one of them
value or quality, and all five mechanically related. That is the same finding
section 2 recorded, now with two more members: still one effect measured five
ways, not five findings.

Momentum still has an IC indistinguishable from zero, and still flips sign
between halves (-0.029 to +0.026).

### The coverage number, and the same circularity found twice more

Section 1 reports mean coverage of 75%. Reproducing that figure took three
attempts, and the two failures in between are more instructive than the
result.

**First attempt: 61.8%, verdict "unusable"** -- worse than the original,
despite a price mirror with more than twice as many tickers. The original
table was restricted to companies with assets over $2B, matching the
configured universe; `coverage.by_date` had no way to express that, so it
counted every filer including thousands of micro-caps no $2B universe could
ever admit. Both numbers are real and they answer different questions. The
printed one was answering the broader question while being read as the
narrower one.

**Second attempt: 99.2%, verdict "acceptable".** That is the circularity from
section 1, reached from a new direction, and it is worth being precise about
how it got in. The size floor needs fundamentals. The obvious frame to hand it
was `panels.fundamentals` -- except `pipeline.load` resolves that frame to
tickers and drops what does not resolve, which is very nearly the definition
of "delisted". The denominator became survivors, and coverage came back at 99%
while a fifth of the large-cap universe on that date had no ticker at all. On
2021-06-30: 1,823 companies large enough to hold, 406 of them unpriceable.

The lesson section 1 drew was "judge membership on the listing window alone".
The sharper lesson is that **any** frame reaching this measurement must be
checked for whether it has already dropped the missing -- because a
measurement of what is absent, computed from data the absent have been removed
from, does not look broken. It looks like good news.

`Panels` now carries both frames, `all_fundamentals` unresolved for this
purpose, and a test asserts the two give different answers.

**Third attempt**, with the floor applied point-in-time to the unresolved
frame, so a company that grew past $2B in 2024 is not treated as large in
2016:

| Year | Original | Reproduction |
|---|---|---|
| 2016 | 57.6% | 59.8% |
| 2018 | 65.1% | 67.0% |
| 2020 | 72.4% | 74.2% |
| 2022 | 80.2% | 81.7% |
| 2024 | 85.4% | 87.0% |

Within about two points throughout, and uniformly slightly higher, which is
what a larger price mirror should do.

Which window a coverage figure covers has to be stated with it, since coverage
decays going back and the panel starts five years before the results do.
`usquant research --start 2015-01-01` reports 73.8% because it summarises the
whole panel including 2015-2019, where coverage runs 57-70%. The backtest
summarises the traded window instead, for the same reason it measures
performance there: a caveat has to describe the thing it qualifies. Over
2020-04 onward it reports 83.0%, worst 72.7%, against the original mean of 75%
-- better, and still short of the 90% at which this stops being a caveat.

Assets rather than market capitalisation, deliberately: market cap needs a
price, and companies with no price are exactly what this measurement counts.

### Three defects the reproduction exposed

None was found by reading code.

**Five tickers carried a non-positive `close_adj` against a positive raw
close.** Arithmetically impossible -- an adjusted close is the raw close times
a strictly positive factor -- and it produced infinite single-day returns. The
quality gate checked `close` for positivity and not `close_adj`, which is the
column returns are actually computed from. One infinity is enough to dominate
any cross-sectional statistic it reaches. Now rejected at the adapter and
checked by the gate.

**An incremental price sync would have stubbed out every newly listed name.**
Sync asks for sessions after the last one stored, which is right for a symbol
already mirrored and wrong for one being added: it would arrive holding a few
days of history. Nothing would complain, because a few days is plausible for a
recent listing -- the name would simply fail every trailing factor and the
minimum-history screen for a year. Found by adding three benchmark tickers and
asking what they would receive.

**A coverage denominator scoped to survivors** -- the 99.2% above. Recorded
here as well as in its own section because it is the third instance of the
same mistake in this project, and the first two were both written down as
lessons that did not prevent the third.

The pattern from section 4 holds: all three were found by running the thing,
not by inspecting it.

---

## 7. SEC Form 4 insider transactions: also no signal

Section 5 named this the most promising untried direction. It has now been
tried. **It does not work either**, and the direction is closed.

### What was built

3,435,432 insider transactions from the SEC's quarterly Insider Transactions
Data Sets, 2015-01 to 2026-03, covering 10,864 tickers. Free, filing-dated,
and including companies that later delisted -- the same properties that make
EDGAR the right fundamentals source.

Three factors, specified before anything was measured:

| Factor | Definition |
|---|---|
| `insider_net_buy_6m` | Open-market shares bought less sold over six months, over shares outstanding |
| `insider_buy_ratio_6m` | Buying as a share of open-market insider dollar volume |
| `insider_buyer_breadth_3m` | Distinct officers and directors making a purchase in three months |

### The rule, written down first

A factor counted as a candidate only if it cleared the Bonferroni threshold
for twenty tests on the full sample **and** kept its IR sign across halves with
second-half |IR| >= 0.10. Failing that, the result would be recorded as
negative and **no backtest would be run**.

That last clause is the point of writing the rule down in advance. Running a
backtest on a signal that has already failed its IC test is how a dead factor
gets tuned into an apparent edge, and it is the specific failure this
repository was built to prevent.

### The result

| Factor | IC mean | ICIR | t |
|---|---|---|---|
| insider_buyer_breadth_3m | 0.0021 | 0.04 | 0.5 |
| insider_buy_ratio_6m | -0.0027 | -0.04 | -0.4 |
| insider_net_buy_6m | 0.0014 | 0.02 | 0.2 |

The Bonferroni threshold for twenty tests is |t| > 3.02. **Nothing clears it,
and the insider factors do not come close** -- they rank tenth, eleventh and
fourteenth of twenty, below `gross_margin`. Across the full library, 5 of 20
factors keep their sign across halves against 10 expected under pure noise,
and the first-half to second-half IR correlation is -0.15.

Per the rule: negative, no backtest, direction closed.

### What this is and is not evidence for

The measurement is of **monthly cross-sectional rank correlation with forward
one-month sector-relative returns, in a $2B-plus universe, over 2015-2026**.
Insider buying may well predict something outside that specification --
longer horizons, smaller companies, or as a conditioning variable rather than
a ranking one. None of that was tested and none of it is claimed either way.

What can be said is that the obvious construction, on the obvious universe, at
the frequency this system trades, has no measurable edge. Given that large-cap
US equity is the most analysed market in existence and Form 4 data has been
free and machine-readable for two decades, this is the expected result rather
than a surprising one.

### Worth keeping regardless of the result

The adapter and the three filters that carry it are correct and tested, and
the parsing hazards are the kind that produce plausible numbers rather than
errors:

- **Only codes `P` and `S` express a view.** Just 38.3% of transactions are
  open-market trades; the rest are grants, option exercises and tax
  withholding on vesting schedules set years earlier. Aggregating those
  measures the compensation calendar, which is seasonal and persistent and
  has nothing to do with price.
- **Windows run over the filing date, never the transaction date.** The median
  lag is two days, which is exactly what makes this look safe to skip. The
  99th percentile is 308 days.
- **Joint filings report one transaction against several owners.** Merging
  naively multiplies every share count by the number of co-filers.

Both of the first two are mutation-tested: widening the code filter to include
grants, or bucketing on the transaction date, each turns a specific test red.

---

## 8. Honest assessment

The system works. It was built to make certain classes of error impossible and
it has repeatedly caught errors, including several of mine. Every correctness
rule is mutation-tested: break it, and a specific test fails.

The strategy does not work, and the system is what established that. The
previous Taiwan project could not have reached this conclusion -- it reported
CAGR 10.94% from a backtest contaminated by full-sample factor sign selection,
unadjusted prices, and a survivor-only universe.

Arriving at a well-supported negative result is the system functioning as
designed. It has now done it twice: the original factor library, and the
insider-transaction direction that was supposed to be the promising one.

Anyone continuing should treat both as closed. The honest reading of two
independent negative results on free data in the most analysed equity market
in existence is that the constraint, not the execution, is what binds. The
remaining levers are a different universe, a different horizon, or paid data
-- each of which changes the project rather than extending it.
