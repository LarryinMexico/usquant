# Research log

What has been tested and what it showed. Read this before proposing an
experiment -- most of the obvious ones have been run, and the results were
negative.

Findings are recorded whether or not they are flattering. A negative result
that is written down is worth more than a positive one that is not reproducible.

---

## Summary

A cross-sectional ML stock selection strategy was built end to end and tested
on US large caps, 2020-04 to 2026-07. **It has no edge, and as of section 10
that is a measurement rather than a failure to find one.** Regressed on SPY
over its traded window it shows beta 1.22 and alpha of -0.6% a year at
t = -0.09: the return it earned is the market exposure it carried, and SPY held
at that same 1.22 beats it on return, volatility, Sharpe and drawdown at once.

The rest is consistent with that. It runs 1.5 times SPY's volatility and twice
its drawdown for a Sharpe of 0.81 against 1.06. None of its twenty factors
survives a multiple-testing correction, and fewer keep their sign across a
split sample than coin flips would produce.

The infrastructure is sound and verified. The strategy is not. Those are
separate conclusions and should stay separate.

Every figure below was regenerated from committed commands in August 2026 --
see section 6, which also records what had to be built before that was
possible, and the three defects the attempt uncovered.

Section 7 adds a second negative result: SEC Form 4 insider transactions, the
direction section 5 named as most promising, measured and dead. Section 8
measures how much this backtest moves when nothing changes -- 5.6 points of
CAGR -- which is the bar every claim above has to clear, and shows that fitting
a model earns nothing over averaging the same factors. Section 9 adds a third
negative result: the factor library is equally empty at three, six and twelve
month horizons, and shows that the opposite conclusion is what an uncorrected
reading of the same data produces. Section 10 closes the fourth and last free
lever, portfolio construction, by showing there is no alpha for any
construction to work with.

Four levers have now been measured shut: **factors** (2, 7), **model** (8),
**horizon** (9), **construction** (10).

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

**The strategy was annualised over five years it spent in cash.** This is the
whole discrepancy, and it was found by running the original code against the
current data rather than by reasoning about it.

The panel starts 2015-01-01 because the model trains on sixty months before it
predicts anything, so the first fold trades in 2020-04. The engine simulates
the whole panel, which means **1,340 of 2,911 sessions -- 46% of the equity
curve -- are the book sitting in cash before it ever traded.** The original
report called `metrics.performance` on that entire curve, under a heading that
named the 2020-04 to 2026-07 fold window. The label described the trading
period; the numbers described the panel.

The same money, annualised two ways:

| Total return | Over | CAGR |
|---|---|---|
| 3.043x | 11.6 years (panel) | **10.1%** |
| 3.043x | 6.3 years (traded) | **19.5%** |

Volatility is deflated by the same mechanism and more starkly, since 1,340
sessions of flat cash contribute exactly zero variance: 26.3% becomes 19.0%.

**The benchmark was not measured the same way.** SPY's 20.8% in the table
above came from 2020-04 onward -- the real trading window. So the original
comparison put a strategy annualised over 11.6 years against an index
annualised over 6.3, and the gap it reported was mostly the difference between
those two denominators. That is where "returns roughly half of SPY" came from.

**The proof, and the full decomposition.** Three versions of the code were run
against today's data: `5a54315` (exactly what produced this log), `dbf2ebe`
(that plus the dust-position fix, and nothing else -- the commit between them
touches only `construct.py`), and current. Every step is one variable.

| ridge | CAGR | Vol | Sharpe |
|---|---|---|---|
| **As published in this log** | **10.9%** | **18.9%** | **0.64** |
| Log's code, current data, panel basis | 9.5% | 18.9% | 0.57 |
| Log's code, current data, **traded window** | 18.2% | 25.7% | 0.78 |
| + dust-position fix | 18.5% | 25.8% | 0.79 |
| + three insider factors in the selection pool | 19.5% | 26.3% | 0.81 |

Attributing the move from 10.9% to 19.5%:

| Cause | CAGR effect | Outside the noise floor? |
|---|---|---|
| Original price mirror was incomplete | -1.4 | no |
| **Annualising over the panel instead of the traded window** | **+8.7** | **yes** |
| Dust-position fix | +0.3 | no |
| Three dead factors joining the selection pool | +1.0 | no |

The last column was added after section 8 measured how much this backtest
moves when nothing changes: one standard deviation is 1.6 points of CAGR.
**Only the measurement window survives that bar.** The other three rows are
real mechanisms -- each was isolated by changing exactly one thing -- but their
sizes are inside the range the backtest produces from candidates that predict
nothing, so the individual figures should not be quoted. They are recorded to
show the decomposition was attempted and what it could and could not resolve.

The log's code reproduces the published volatility **exactly** on the panel
basis, 18.9% against 18.9%, and reproduces the current figures on the traded
basis. Nothing about the strategy changed; the window did.

Two of the small terms are worth their own sentence.

**The dust fix moved the ridge book from a maximum of 68 holdings to exactly
40 and barely moved the return** -- 0.3 of a point, which section 8 shows is
inside the noise. The remnants were immaterial by weight, so removing 28 of
them changes little. This log's guess that re-running "would improve the
strategy's number slightly" was right, though for a reason it did not state.

**Three factors with no predictive power moved the backtest by a full point.**
Fold-internal selection takes the best 12, so widening the pool from 17
candidates to 20 changes which features some folds train on, even though all
three additions are indistinguishable from noise on their own.

This observation is what prompted section 8, and section 8 is the more useful
version of it: measured properly over twelve draws, the spread is wider than
this single instance suggested.

**On the data term.** The original price mirror held 2,386 of 5,034 resolvable
tickers -- 47%, against the 99.1% yfinance serves today and the 98.5% this log
itself reports for a sampled check. An incomplete load, not a limit of the
source, so the original backtest chose from roughly half the names it should
have.

`pipeline.report` now measures both sides from the first rebalance, and
`_traded_index` exists so this cannot recur silently.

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
| Strategy annualised over 5 years it spent in cash | CAGR 19.5% reported as 10.9%, volatility 26.3% as 19.0%, against a benchmark measured over the traded window only | Running the original code against current data |
| Horizon sweep labelled against unmasked prices | A factor scoring t = 0.5 through the pipeline scored 3.90 through the sweep, clearing a pre-registered bar it had no business clearing | The sweep and section 7 disagreeing about the same number |

The second one is the most instructive: silent, and it removed precisely the
recent stretch a live deployment would trade against.

The last row is the one that justifies the whole reproducibility effort. It
was caught because section 7 already recorded `insider_buyer_breadth_3m` at
t = 0.5 and the sweep said 3.90 for the same factor at the same horizon on the
same data. Two answers to one question is a contradiction a reader can see;
without the earlier number on record there was nothing to contradict, and a
false positive would have cleared a threshold committed to one hour earlier.

Labels are excess returns against a cross-sectional baseline, so which names
the baseline covers is part of the label. The sweep passed unmasked prices and
took the sector median over every name in the price mirror rather than over the
investable universe. `pipeline.label_prices` is now the single definition, and
a test asserts the sweep reproduces the pipeline exactly at one month.

The two before it are the most humbling. The coverage one is the same defect as the
third row, written down as a lesson and reintroduced anyway through a different
frame a year later; section 6 records how. The annualisation one produced the
single most quoted number in this document and survived because it ran in the
unflattering direction -- nobody re-derives a figure that makes their own work
look worse.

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
- **Paid data.** Priced in September 2026: EODHD's EOD Historical Data All World
  tier, which is the one carrying delisted tickers, is $19.99/month or $199/year;
  their Fundamentals feed is $59.99/month and the all-in bundle $99.99. The
  engineering would be small -- one adapter in `data/sources/`, since the
  schema was built so a provider swap touches nothing else -- and 5,280 symbols
  fits inside a 100,000-call daily limit many times over.

  Ruled out by the zero-cost constraint, and **as of section 10 it would be the
  wrong purchase anyway.** What paid data buys is the removal of survivorship
  bias, and survivorship bias inflates the strategy *upward*. Removing it moves
  an alpha of -0.6% at t = -0.09 further below zero. Paying to sharpen a
  measurement whose answer is already zero, in the direction of making it more
  negative, is not a trade worth $199.
- **SEC Form 4 (insider transactions).** No longer untried -- see section 7.
  Built, measured, and negative. 13F institutional holdings and 8-K events
  remain untried and are now the nearest remaining EDGAR-based ideas, but
  section 7 should temper expectations: the argument for Form 4 was that it is
  less traded than price and fundamental data, and that argument was wrong.
  The same argument applies to 13F with less force, since 13F is slower,
  quarterly, and at least as widely mined.
- **Longer horizons.** No longer untried -- see section 9. One, three, six and
  twelve months, all empty once overlapping labels are corrected for.
- **Portfolio construction** -- more names, fewer names, volatility targeting,
  beta neutralisation. No longer untried -- see section 10, which shows there
  is no alpha for any of it to work with, and that the best case for
  diversifying the idiosyncratic risk away is convergence on an equal-weight
  index anyone can buy.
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

The factor conclusions reproduce closely. The backtest figures did not, and
running the log's own code against the current data explains why in full: the
strategy was annualised over 11.6 years while trading for 6.3 of them, against
a benchmark annualised over the 6.3. Section 3 decomposes the move from 10.9%
to 19.5% into four terms, of which the measurement window is 8.7. The
conclusion that the strategy has no risk-adjusted edge survives; the claim
that it "returns roughly half of SPY" does not, and was an artefact of the
comparison rather than a property of the strategy.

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

## 8. How much does this backtest move when nothing changes?

Every claim in this document is a difference between two backtest numbers.
None of them meant anything until somebody measured how much the number moves
on its own, and nobody had.

The prompt was concrete: adding three insider factors, each with an IC
indistinguishable from zero, shifted CAGR by a full point. Nothing improved --
selection simply picked a different twelve from a larger pool.

### Method

Twelve runs of the identical strategy, each perturbed only by three columns of
pure noise joining the factor pool. Same data, same folds, same rules. Anything
that differs between them is the backtest talking to itself.
`usquant noise` reproduces it.

### The floor

| | mean | sd | range | minimum detectable |
|---|---|---|---|---|
| CAGR | 15.08% | 1.61 | 12.15 to 17.78 | **3.21 points** |
| Sharpe | 0.65 | 0.05 | 0.56 to 0.74 | 0.10 |
| Volatility | 27.11% | 0.39 | 26.74 to 28.22 | 0.79 points |

**CAGR swings 5.6 points across runs of a strategy that did not change.**
Volatility barely moves. That asymmetry is itself a finding: the *risk* profile
is a stable property of this book, the *return* is not, so a claim about return
needs this bar and a claim about risk is on firmer ground.

### What it settles

| Claim | Gap | Bar | Verdict |
|---|---|---|---|
| Strategy beats SPY on CAGR (19.5 vs 17.9) | +1.6 | 4.54 | **noise** |
| Strategy loses to SPY on Sharpe (0.81 vs 1.06) | -0.25 | 0.14 | **holds** |

The bar for comparing two runs is wider than the floor itself by a factor of
root two, because the difference of two noisy quantities is noisier than
either.

So the project's central conclusion survives -- there is no risk-adjusted edge,
and that is now a measured statement rather than an impression -- while the
consolation that the strategy at least out-returned the index turns out to be
luck. Section 3's decomposition thins out the same way: of its four terms only
the measurement window clears the bar.

### Fitting a model earns nothing

The rung below ridge is not fitting at all: take the same factors, chosen the
same fold-internal way, and average their z-scores. Each perturbation was run
through both, so the comparison is paired and the shared noise cancels.

| | |
|---|---|
| mean difference (ridge minus composite) | +0.64% |
| standard error | 0.46% |
| t | **1.39** |

**Half the perturbations favour the composite.** Compared as single runs the
gap is +3.7 points and looks convincing; paired, it is nothing. That gap
between the two ways of asking is the reason this section exists.

Combined with what was already known, the ladder reads:

    LightGBM  <  ridge  ≈  no model at all

`model/train.py` refuses to believe a boosted model that cannot beat ridge.
The same reasoning applied one rung lower says the ridge is not earning its
keep either. **This strategy is a factor tilt with extra steps**, and the
honest description of the machine learning in it is that it costs compute and
returns nothing.

### What this changes about future work

Not "collect more factors and try more models". That path has now failed from
both directions -- more complexity loses, and removing the model entirely costs
nothing.

Anything proposed from here has to clear two gates that now exist:

1. **The IC gate**, `usquant research`, with its Bonferroni threshold fixed
   before the run. Nothing reaches a backtest without passing it.
2. **The noise gate**, `usquant noise`, paired. An improvement under three
   points of CAGR is inside the range this backtest produces from candidates
   that predict nothing, and a single-run comparison will overstate it.

Both gates are cheap. Neither existed when the seventeen-factor library was
built, which is part of why that work took as long as it did to reach a verdict.

---

## 9. Horizon sweep: pre-registration, and the result

**Written and committed before the sweep was run.** The threshold below is
therefore not a description of what was found; it is a commitment made while
the answer was still unknown. Section 7 made the same commitment about Form 4
and the discipline is the same one: a rule chosen after seeing results is not
a rule.

### The question

Every measurement in this document grades factors against a one-month forward
sector-relative return, because that is what the strategy trades. Whether the
same factors say anything about three, six or twelve months has never been
asked. It is the one specification axis untouched, and published factor premia
are generally slower than monthly, so a library dead at one month is not
automatically dead at twelve.

### What will be run

`usquant horizons --horizons 1 3 6 12`. Twenty factors at four horizons, on
the same panel, same universe, same standardisation. Only the label changes.

### The correction that decides whether this is a finding

A twelve-month forward return sampled monthly shares eleven months with the
next observation. Consecutive ICs are therefore not independent, the ordinary
standard error is too small, and **every horizon beyond one month would look
more significant than the month before it for purely mechanical reasons.**
That artefact would be indistinguishable from the result this sweep hopes for,
which makes it the single most dangerous thing about the experiment.

Effective sample size is `n / horizon`, deflating t by the square root of the
overlap. Blunter than Newey-West and deliberately conservative. The
uncorrected value is reported beside it so the correction can be inspected.

### The threshold, fixed now

Twenty factors at four horizons is **eighty tests**, and the correction is for
eighty, not twenty. Bonferroni at alpha 0.05 gives **|t| > 3.42** on the
overlap-corrected statistic, computed by `ic.bonferroni_t(80)` rather than
recalled -- the first draft of this paragraph said 3.66 from memory, which
would have made the bar harder than the stated method and the stated method
wrong.

A horizon counts as a candidate only if:

1. At least one factor clears |t| > 3.42 **after** the overlap correction, and
2. Split-half sign persistence at that horizon exceeds chance -- more than half
   the measurable factors keeping their sign, against the 50% a coin gives.

Both, not either.

### What happens on each outcome

- **No horizon clears both.** The horizon axis is closed, recorded as a third
  negative result, and no backtest is run at any horizon. The remaining levers
  are then paid data or a different market, and this document should say so.
- **A horizon clears both.** It still does not become the strategy. It earns
  one backtest, compared paired against the current one-month configuration
  through `usquant noise`, because section 8 showed that a single-run
  comparison overstates a difference and that three points of CAGR is inside
  the range this backtest produces from candidates that predict nothing.

Changing `labels.horizon_months` in `config/strategy.yaml` is the last step,
not the first, and only on evidence that clears both gates above.

### The result

`usquant horizons --start 2015-01-01 --end 2026-03-31 --horizons 1 3 6 12`

| Horizon | Strongest factor | t | t uncorrected | Clears 3.42 | Sign kept | Expected |
|---|---|---|---|---|---|---|
| 1m | return_on_equity | 2.69 | 2.69 | 0 | 4/20 | 10 |
| 3m | leverage | 2.32 | 4.01 | 0 | 4/20 | 10 |
| 6m | leverage | 2.25 | 5.52 | 0 | 5/20 | 10 |
| 12m | return_on_equity | 2.38 | 8.23 | 0 | 9/20 | 10 |

**Nothing clears at any horizon, and sign persistence is at or below chance
everywhere.** Both pre-registered conditions fail, and they fail at every
horizon rather than narrowly at one. Per the rule fixed above: the horizon axis
is closed, and no backtest was run.

Horizon one reproduces section 2 exactly -- `return_on_equity` at t = 2.69
against the 2.7 recorded there -- which is the check that the sweep is
measuring the same thing the rest of the project measures.

### The correction was the whole experiment

Read the uncorrected column on its own: 2.69, 4.01, 5.52, **8.23**, rising
monotonically with the horizon. That is a textbook result. Factor premia are
slow, the story goes, so of course they resolve better over a year than over a
month; a t of 8.2 on a twelve-month horizon would have been the strongest
number this project ever produced and would have justified rebuilding the
strategy around it.

It is an artefact, entire. Twelve-month returns sampled monthly share eleven
months with their neighbours, so the ICs are eleven-twelfths the same
measurement repeated, and the standard error shrinks accordingly. Correcting
for it flattens the column to 2.69, 2.32, 2.25, 2.38 -- no trend at all.

The corrected and uncorrected numbers are printed side by side for this
reason. **The gap between them is the finding**, and it is worth more than the
sweep's stated result: it is a demonstration that this class of experiment
manufactures significance unless the overlap is handled, and that the
manufactured version is far more persuasive than anything real in this
library.

### What this closes

Three directions have now been tested and found empty: the original factor
library, Form 4 insider transactions, and the horizon axis. They fail
independently and they fail the same way -- nothing survives a multiple-testing
correction, and sign persistence never beats a coin.

Section 8 already removed the model as a candidate lever. With the horizon
gone too, what remains inside the current constraints is the universe and the
data, and neither can be changed without changing the project: US large caps
on free data is the specification, and it is the specification that is
binding.


---

## 10. Market attribution: the return was beta, and the alpha is zero

Every comparison in this document up to here puts the strategy and an index
side by side and reads off which numbers are bigger. That answers "did it win".
It cannot answer "why", and the difference turns out to be the whole story.

`usquant attribution --run <backtest>` regresses daily strategy returns on the
benchmark's over the traded window:

    r_strategy = alpha + beta * r_SPY + e

Run against the same stored backtest that produced section 3's reproduction,
2020-05 to 2026-07, 1,570 sessions:

| curve | beta | alpha/yr | t | R2 | systematic vol | idiosyncratic vol |
|---|---|---|---|---|---|---|
| ridge | **1.22** | **-0.6%** | **-0.09** | 0.62 | 20.7% | 16.2% |
| lightgbm | 1.25 | -4.8% | -0.74 | 0.63 | 21.3% | 16.3% |

**Alpha is zero.** Not small, not promising, not "positive but short of
significance" -- t = -0.09, which is as close to nothing as this kind of
estimate gets. The strategy held 1.22 times the market, and 1.22 times the
market is what it earned.

### The comparison that settles it

If the strategy ran beta 1.22, the honest yardstick is not SPY. It is SPY held
at 1.22, which anyone can buy and which costs one trade a year:

| | CAGR | vol | Sharpe | max DD |
|---|---|---|---|---|
| SPY | 17.9% | 17.1% | 1.06 | -24.5% |
| **SPY x1.22** | **21.8%** | **20.7%** | **1.06** | **-29.4%** |
| Strategy (ridge) | 19.5% | 26.3% | 0.81 | -48.1% |
| SPY x1.25 | 22.4% | 21.3% | 1.06 | -30.1% |
| Strategy (LightGBM) | 15.1% | 26.9% | 0.66 | -37.3% |

The levered index beats the strategy on **all four** measures: more return,
less volatility, higher Sharpe, and a drawdown nineteen points shallower.

No borrowing cost is charged on the levered rows, which flatters them. It does
not rescue the strategy: financing 22% of a book for six years would have to
cost more than four points of CAGR and nine points of drawdown to close this,
and it would not.

This retires the one number that had been in the strategy's favour. Section 3's
reproduction showed it out-returning SPY by 1.6 points of CAGR, and section 8
established that 1.6 was inside the noise floor, so the claim was "not proven".
Attribution is sharper than "not proven": the excess return is accounted for,
and what accounts for it is market exposure.

### What this closes that sections 8 and 9 did not

Section 11 concluded that "what remains is the universe and the data". That was
incomplete. **Portfolio construction was also still open, and this closes it.**

The strategy's volatility decomposes into 20.7% systematic and 16.2%
idiosyncratic against SPY's 17.1% total. Two construction levers could act on
that, and neither survives:

- **Reduce risk-taking** -- fewer names, vol targeting, de-levering. Sharpe is
  scale-invariant, so none of it moves Sharpe at all. De-levering the strategy
  to SPY's volatility yields roughly 12.6% CAGR at 17% vol: same 0.81 Sharpe,
  now with less return than the index too.
- **Diversify away the 16.2% idiosyncratic vol** -- hold 100 names instead of
  40. This *would* raise Sharpe, but only if the return survived, and the return
  is beta. Its limit is an equal-weight index, and the equal-weight index is
  already in the table: RSP, which over this window returns 15.6% at Sharpe
  0.94. Purchasable, and it does not need any of this.

So the terminal state of every available construction change is either "no
change to Sharpe" or "converge to a product that already exists".

### The control

`attribution.controls` regresses the benchmark on itself before reporting
anything and raises unless beta comes back 1.0, alpha 0.0 and R-squared 1.0.
It catches an index misaligned by a session, returns computed off a curve on
one side and a return series on the other, and a curve reindexed onto dates it
does not have -- the class of error that produces a confident and wrong beta.

A second, softer check was run by hand: RSP against SPY gives beta 0.90 and
alpha +0.1% at t = 0.02. An equal-weight index should have close to zero alpha
against a cap-weight one, and it does. That is the regression behaving.

### What the numbers here do not say

- **The standard errors are ordinary least squares, with no autocorrelation
  correction.** Daily non-overlapping returns are the case where that is
  defensible -- unlike section 9, where the overlap correction *was* the
  result. Recorded so nobody assumes a correction was applied. At t = -0.09 no
  correction would change the reading.
- **Beta is constant over six years here.** It certainly was not in reality;
  a rolling estimate would show it moving. The constant-beta fit is enough to
  establish that the average exposure was 1.22 and that nothing is left over,
  which is the question asked.
- **Survivorship bias is still in these numbers**, and it inflates the
  strategy, not SPY. The true alpha is therefore *below* -0.6%/yr, not above.

### Why this was not measured two months ago

Nothing prevented it. The equity curves and the benchmark curves were sitting
in `artifacts/backtest/` the whole time, and the regression is four lines of
numpy. It went unmeasured because the report answered the question it was asked
-- "how does this compare" -- and nobody asked the next one.

That is the same shape as the defect in section 6: the most-quoted figure in
this document was wrong for a year because two numbers printed side by side had
been measured over different windows, and no rule in the system looks at
whether a comparison is like-for-like. The rules here guard against lookahead
and survivorship. Both failures were about what the comparison *meant*.

`pipeline.report` now prints the attribution and the levered benchmark on every
backtest, so the question is asked whether or not anyone thinks to ask it.

---

## 11. Honest assessment

The system works. It was built to make certain classes of error impossible and
it has repeatedly caught errors, including several of mine. Every correctness
rule is mutation-tested: break it, and a specific test fails.

The strategy does not work, and the system is what established that. The
previous Taiwan project could not have reached this conclusion -- it reported
CAGR 10.94% from a backtest contaminated by full-sample factor sign selection,
unadjusted prices, and a survivor-only universe.

Arriving at a well-supported negative result is the system functioning as
designed. It has now done it four times: the original factor library, the
insider-transaction direction that was supposed to be the promising one, the
horizon sweep, and the attribution.

It is worth recording what the system did *not* catch. The most-quoted figure
in this document was wrong by nine points of CAGR for a year, because a
strategy was annualised over a window that included five years of not trading
while its benchmark was not. Every correctness rule here guards against
lookahead and survivorship, and none of them looks at whether two numbers
printed side by side were measured the same way. The error was found only when
someone re-ran the code that produced it -- which was itself impossible until
this month.

Anyone continuing should treat all four as closed. Section 8 removes the model
as a lever -- complexity above ridge loses, and removing the model entirely
costs nothing, so nothing is hiding in the estimator. Section 9 removes the
horizon. Section 10 removes portfolio construction, and does it by removing the
premise the others were still leaving open: there is no alpha to construct
around.

An earlier version of this paragraph said that what remained was the universe
and the data. That was wrong by omission -- construction was still open at the
time and nobody had noticed -- and it is worth leaving the correction visible,
because the omission was not caught by any rule in the system either. It was
caught by asking a different question of data that had been sitting in
`artifacts/` for a fortnight.

What remains now really is the universe and the data, and neither can move
without changing what this project is. US large caps on free sources is the
specification. Section 10 makes the stronger statement available: it is not
that the specification prevented an edge from being found, it is that within
this specification the strategy's returns are fully accounted for by
something you can buy in one trade.

**The recommendation is to stop here.** Not because the work failed -- it
produced four reproducible negative results and a system that catches its own
errors, which is more than the previous project managed with a positive one --
but because every remaining move either costs money, changes the market, or
repeats an experiment whose answer is already recorded above.
