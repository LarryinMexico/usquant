# Research log

What has been tested and what it showed. Read this before proposing an
experiment -- most of the obvious ones have been run, and the results were
negative.

Findings are recorded whether or not they are flattering. A negative result
that is written down is worth more than a positive one that is not reproducible.

---

## Summary

A cross-sectional ML stock selection strategy was built end to end and tested
on US large caps, 2020-04 to 2026-07. **It has no demonstrated edge.** It
returns roughly half of SPY with more volatility and nearly double the
drawdown, and the underlying factors show no predictive power that survives a
split-sample test.

The infrastructure is sound and verified. The strategy is not. Those are
separate conclusions and should stay separate.

---

## 1. Data coverage: 75%, and that is the ceiling on free data

Free price sources drop companies that have delisted. Measured directly:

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

## 3. Backtest: dominated by a passive benchmark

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

**LightGBM lost to the ridge baseline.** By the rule written into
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

The second one is the most instructive: silent, and it removed precisely the
recent stretch a live deployment would trade against.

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
- **SEC Form 4 (insider transactions), 13F (institutional holdings), 8-K
  events.** Free from EDGAR, already-built adapter infrastructure, and *not* in
  the factor library shown above to be dead. This is the most promising
  untried direction. Base rate for finding real edge remains low -- these
  anomalies have also been studied for decades -- but they are less traded than
  price and fundamental factors.
- **Crypto.** Lower market efficiency, free data. Different project.

---

## 6. Honest assessment

The system works. It was built to make certain classes of error impossible and
it has repeatedly caught errors, including several of mine. Every correctness
rule is mutation-tested: break it, and a specific test fails.

The strategy does not work, and the system is what established that. The
previous Taiwan project could not have reached this conclusion -- it reported
CAGR 10.94% from a backtest contaminated by full-sample factor sign selection,
unadjusted prices, and a survivor-only universe.

Arriving at a well-supported negative result is the system functioning as
designed. Anyone continuing should treat the 17-factor library as a closed
question and start somewhere else.
