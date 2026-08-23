"""Tests for the insider transaction factors.

Three filters carry the entire premise of these factors, and each one has a
test here whose failure mode is that the factor silently becomes a measure of
something else:

- **Open-market codes only.** Widen the filter to include grants and the factor
  stops measuring conviction and starts measuring the vesting calendar, which
  is seasonal, persistent, and completely spurious.
- **Trailing windows over the filing date.** Bucket on the transaction date
  instead and the factor knows about trades days-to-months before they were
  public. The median filing lag is two days, which is exactly what makes this
  look safe.
- **Officers and directors only.** A ten-percent owner's trades are an
  institution managing a position, not a manager's view of their own company.

Each is checked by construction: a panel is built where the filter is the only
thing standing between the factor and a large wrong number.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from usquant.features import library  # noqa: F401  -- registers the factors
from usquant.features.registry import REGISTRY, FactorInputs

TICKERS = ["AAA", "BBB"]
SESSIONS = pd.bdate_range("2022-01-03", "2024-12-31")
REBALANCES = pd.date_range("2023-01-31", "2024-11-30", freq="ME")

SHARES_OUT = 1_000_000.0


def transaction(**overrides) -> dict:
    """One Form 4 transaction, with everything unremarkable by default."""
    row = {
        "accession": "0000000000-00-000000",
        "trans_sk": "1",
        "cik": "0000000001",
        "ticker": "AAA",
        "filed": pd.Timestamp("2023-06-05"),
        "period_of_report": pd.Timestamp("2023-06-01"),
        "form": "4",
        "owner_cik": "0000009001",
        "owner_relationship": "Officer",
        "n_owners": 1,
        "trans_date": pd.Timestamp("2023-06-01"),
        "trans_code": "P",
        "shares": 10_000.0,
        "price": 50.0,
        "acquired_disposed": "A",
        "direct_indirect": "D",
        "shares_owned_after": 100_000.0,
    }
    row.update(overrides)
    return row


# The loaded Form 4 record spans a range of filing dates, and factors are
# undefined outside it -- see `_observed`. Real data always has such a span;
# a fixture holding one filing would not, so tests that are not about the
# boundary get these markers to establish one. They name a ticker outside the
# panel, so they contribute a span and nothing else.
def record_markers() -> list[dict]:
    return [
        transaction(accession="span-start", ticker="ZZZ", filed=SESSIONS[0], trans_code="A"),
        transaction(accession="span-end", ticker="ZZZ", filed=SESSIONS[-1], trans_code="A"),
    ]


def inputs_with(rows: list[dict]) -> FactorInputs:
    close = pd.DataFrame(100.0, index=SESSIONS, columns=TICKERS)
    fundamentals = pd.DataFrame(
        [
            {"as_of_date": d, "ticker": t, "shares_diluted": SHARES_OUT}
            for d in REBALANCES
            for t in TICKERS
        ]
    ).set_index(["as_of_date", "ticker"])

    return FactorInputs(
        dates=REBALANCES,
        close_adj=close,
        close=close,
        volume=pd.DataFrame(1e6, index=SESSIONS, columns=TICKERS),
        dollar_volume=pd.DataFrame(1e8, index=SESSIONS, columns=TICKERS),
        market_cap=close * SHARES_OUT,
        fundamentals=fundamentals,
        insider=pd.DataFrame(rows),
    )


def compute(name: str, rows: list[dict], *, span: bool = True) -> pd.DataFrame:
    """Compute one factor. `span` adds markers so the record covers the whole
    panel; the boundary tests turn it off to test the boundary itself."""
    return REGISTRY.get(name).compute(inputs_with(rows + (record_markers() if span else [])))


JULY = pd.Timestamp("2023-07-31")


# ─── The transaction code filter ──────────────────────────────────────────────


def test_an_open_market_purchase_registers():
    out = compute("insider_net_buy_6m", [transaction(shares=10_000.0)])
    assert out.loc[JULY, "AAA"] == pytest.approx(10_000.0 / SHARES_OUT)


def test_a_grant_is_not_a_purchase():
    """The mutation test for the code filter. These are the same 500,000
    shares; only the code differs. Widen `OPEN_MARKET_CODES` to include `A` and
    this returns 0.5 instead of 0, and every insider factor silently becomes a
    reading of the compensation schedule."""
    out = compute("insider_net_buy_6m", [transaction(trans_code="A", shares=500_000.0)])
    assert out.loc[JULY, "AAA"] == 0.0


@pytest.mark.parametrize(
    ("code", "what"),
    [
        ("A", "a grant from the issuer"),
        ("M", "an option exercise"),
        ("F", "shares withheld to pay tax"),
        ("G", "a gift"),
    ],
)
def test_compensation_mechanics_never_count_as_conviction(code, what):
    out = compute("insider_net_buy_6m", [transaction(trans_code=code, shares=500_000.0)])
    assert out.loc[JULY, "AAA"] == 0.0, f"{what} was counted as a trade"


def test_a_sale_subtracts():
    rows = [
        transaction(trans_sk="1", trans_code="P", shares=30_000.0),
        transaction(trans_sk="2", trans_code="S", shares=10_000.0),
    ]
    out = compute("insider_net_buy_6m", rows)
    assert out.loc[JULY, "AAA"] == pytest.approx(20_000.0 / SHARES_OUT)


# ─── Point in time ────────────────────────────────────────────────────────────


def test_a_trade_is_invisible_until_it_is_filed():
    """The mutation test for the date choice. The trade happened in February
    and was disclosed in July -- a real pattern, since the 99th percentile
    filing lag is 165 days. Bucket on `trans_date` and the February and March
    rebalances both see it, months before anyone could have."""
    rows = [
        # An unrelated early filing, so the record demonstrably covers February
        # and a zero there means "nothing known to have been bought" rather
        # than "no data".
        transaction(trans_sk="0", ticker="BBB", filed=pd.Timestamp("2023-01-05")),
        transaction(
            trans_sk="1",
            trans_date=pd.Timestamp("2023-02-01"),
            filed=pd.Timestamp("2023-07-20"),
            shares=100_000.0,
        ),
    ]
    out = compute("insider_net_buy_6m", rows)

    assert out.loc[pd.Timestamp("2023-02-28"), "AAA"] == 0.0
    assert out.loc[pd.Timestamp("2023-03-31"), "AAA"] == 0.0
    assert out.loc[JULY, "AAA"] == pytest.approx(100_000.0 / SHARES_OUT)


def test_a_filing_on_the_rebalance_date_is_knowable_that_day():
    """Signals are computed from what was known at the close of the rebalance
    date, and orders execute the next session. A form that landed that morning
    counts."""
    rows = [transaction(filed=JULY, trans_date=pd.Timestamp("2023-07-28"))]
    assert compute("insider_net_buy_6m", rows).loc[JULY, "AAA"] > 0


def test_the_window_closes_after_six_months():
    rows = [transaction(filed=pd.Timestamp("2023-01-10"), shares=50_000.0)]
    out = compute("insider_net_buy_6m", rows)
    assert out.loc[pd.Timestamp("2023-06-30"), "AAA"] > 0
    assert out.loc[pd.Timestamp("2023-08-31"), "AAA"] == 0.0


# ─── Who filed ────────────────────────────────────────────────────────────────


def test_a_ten_percent_owner_is_not_an_insider_for_this_purpose():
    """An institution rebalancing a large stake is not a manager backing their
    own company, and the two would otherwise be summed together."""
    rows = [transaction(owner_relationship="TenPercentOwner", shares=500_000.0)]
    assert compute("insider_net_buy_6m", rows).loc[JULY, "AAA"] == 0.0


def test_a_director_who_is_also_a_ten_percent_owner_still_counts():
    rows = [transaction(owner_relationship="Director,TenPercentOwner")]
    assert compute("insider_net_buy_6m", rows).loc[JULY, "AAA"] > 0


def test_an_amendment_does_not_double_count_the_trade_it_restates():
    rows = [
        transaction(trans_sk="1", form="4", shares=10_000.0),
        transaction(trans_sk="2", form="4/A", shares=10_000.0),
    ]
    out = compute("insider_net_buy_6m", rows)
    assert out.loc[JULY, "AAA"] == pytest.approx(10_000.0 / SHARES_OUT)


# ─── Absence versus silence ───────────────────────────────────────────────────


def test_no_trading_is_zero_net_buying_not_missing():
    """A company whose insiders did nothing genuinely bought nothing on net.
    That is information, and marking it missing would discard it."""
    out = compute("insider_net_buy_6m", [transaction(ticker="AAA")])
    assert out.loc[JULY, "BBB"] == 0.0


def test_no_trading_leaves_the_buy_ratio_undefined():
    """Different question, different answer. A company with no insider trading
    has not expressed a bearish view; scoring it zero would put it at the
    bottom of the cross-section as though it had."""
    out = compute("insider_buy_ratio_6m", [transaction(ticker="AAA")])
    assert pd.isna(out.loc[JULY, "BBB"])


def test_dates_before_the_record_begins_are_missing_not_zero():
    """Before the insider data starts there is no claim to make either way."""
    rows = [
        transaction(filed=pd.Timestamp("2024-06-05")),
        # The record continues past the date asserted positive, so its
        # coverage is not in question -- only its start.
        transaction(accession="span-end", ticker="ZZZ", filed=pd.Timestamp("2024-11-30")),
    ]
    out = compute("insider_net_buy_6m", rows, span=False)
    assert pd.isna(out.loc[pd.Timestamp("2023-03-31"), "AAA"])
    assert out.loc[pd.Timestamp("2024-06-30"), "AAA"] > 0


def test_an_empty_insider_table_yields_a_missing_factor_not_a_crash():
    """A store without insider data must still run the other factors."""
    out = compute("insider_net_buy_6m", [], span=False)
    assert out.isna().to_numpy().all()


# ─── Dollar values ────────────────────────────────────────────────────────────


def test_the_buy_ratio_is_the_buying_share_of_traded_value():
    rows = [
        transaction(trans_sk="1", trans_code="P", shares=1_000.0, price=100.0),
        transaction(trans_sk="2", trans_code="S", shares=3_000.0, price=100.0),
    ]
    assert compute("insider_buy_ratio_6m", rows).loc[JULY, "AAA"] == pytest.approx(0.25)


def test_a_trade_reported_at_zero_price_contributes_no_dollars():
    """Not a purchase at a bargain -- a price the filer did not state. Counted
    as free, it would make every ratio it touches meaningless."""
    rows = [
        transaction(trans_sk="1", trans_code="P", shares=1_000.0, price=0.0),
        transaction(trans_sk="2", trans_code="S", shares=1_000.0, price=100.0),
    ]
    assert compute("insider_buy_ratio_6m", rows).loc[JULY, "AAA"] == pytest.approx(0.0)


# ─── Breadth ──────────────────────────────────────────────────────────────────


def test_breadth_counts_people_not_filings():
    """One person filing three times is one person. A rolling sum of per-period
    counts would say three."""
    rows = [
        transaction(trans_sk=str(i), filed=pd.Timestamp("2023-07-05") + pd.Timedelta(days=i))
        for i in range(3)
    ]
    assert compute("insider_buyer_breadth_3m", rows).loc[JULY, "AAA"] == 1.0


def test_breadth_counts_a_cluster_of_distinct_buyers():
    rows = [transaction(trans_sk=str(i), owner_cik=f"000000900{i}") for i in range(4)]
    assert compute("insider_buyer_breadth_3m", rows).loc[JULY, "AAA"] == 4.0


def test_the_same_person_across_two_months_is_still_one_buyer():
    """The window spans three months and the deduplication has to span it too."""
    rows = [
        transaction(trans_sk="1", filed=pd.Timestamp("2023-06-05")),
        transaction(trans_sk="2", filed=pd.Timestamp("2023-07-05")),
    ]
    assert compute("insider_buyer_breadth_3m", rows).loc[JULY, "AAA"] == 1.0


def test_breadth_ignores_sellers():
    rows = [transaction(trans_code="S", owner_cik="0000009009")]
    assert compute("insider_buyer_breadth_3m", rows).loc[JULY, "AAA"] == 0.0


def test_breadth_forgets_after_three_months():
    rows = [transaction(filed=pd.Timestamp("2023-03-05"))]
    out = compute("insider_buyer_breadth_3m", rows)
    assert out.loc[pd.Timestamp("2023-04-30"), "AAA"] == 1.0
    assert out.loc[JULY, "AAA"] == 0.0


# ─── Scaling ──────────────────────────────────────────────────────────────────


def test_net_buying_is_scaled_by_shares_outstanding():
    """The same trade is conviction at a small company and noise at a large
    one. Unscaled, the factor would rank by company size."""
    rows = [transaction(shares=10_000.0)]
    out = compute("insider_net_buy_6m", rows)
    assert out.loc[JULY, "AAA"] == pytest.approx(10_000.0 / SHARES_OUT)
    assert not np.isclose(out.loc[JULY, "AAA"], 10_000.0)


def test_dates_after_the_record_ends_are_missing_not_zero():
    """The easier end to miss, and the more damaging. The SEC publishes insider
    datasets a quarter or so behind the financial statement sets, so the
    insider record routinely stops months before the price history does.
    Reading that trailing window as "nobody bought anything" would give the
    model a confident zero for exactly the recent stretch a live deployment
    trades against."""
    rows = [
        transaction(accession="span-start", ticker="ZZZ", filed=pd.Timestamp("2023-01-05")),
        transaction(filed=pd.Timestamp("2023-06-05")),
    ]
    out = compute("insider_net_buy_6m", rows, span=False)
    # The record runs to 2023-06-05, so June is covered and everything after
    # the record stops is unknown rather than empty.
    assert out.loc[pd.Timestamp("2023-05-31"), "AAA"] == 0.0
    assert pd.isna(out.loc[pd.Timestamp("2024-11-30"), "AAA"])
