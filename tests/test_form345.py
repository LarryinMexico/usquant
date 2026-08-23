"""Tests for the Form 4 insider transaction adapter.

Run against a real slice of the SEC's 2025Q4 insider dataset -- 125 filings,
245 transactions -- rather than a hand-built frame. That choice is deliberate:
section 4 of the research log is a list of six bugs, and not one of them was
caught by a fixture. Every hazard tested below is present in the sample because
it was selected to be, including the single filing dated before the trade it
reports.

The load-bearing test is `test_only_open_market_codes_express_a_view`. Just
under half the transactions in this data are open-market trades; the rest are
grants, option exercises and tax withholding that happen on a vesting schedule
set years earlier. A factor built without that filter measures the
compensation calendar, and it will look seasonal and persistent while measuring
nothing.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd
import pytest

from usquant.data import schema
from usquant.data.source import SourceError, coerce
from usquant.data.sources import form345

FIXTURE = Path(__file__).parent / "fixtures" / "form345_sample.zip"


@pytest.fixture
def source(tmp_path) -> form345.InsiderSource:
    """The cache directory is never used: every test here parses the checked-in
    archive directly rather than reaching for the network."""
    return form345.InsiderSource(cache_dir=tmp_path / "cache")


@pytest.fixture
def parsed(source) -> pd.DataFrame:
    with zipfile.ZipFile(FIXTURE) as archive:
        return coerce(source.parse_archive(archive), schema.INSIDER)


# ─── Shape ────────────────────────────────────────────────────────────────────


def test_the_parse_conforms_to_the_canonical_schema(parsed):
    assert list(parsed.columns) == list(schema.INSIDER.columns)
    assert len(parsed) > 100


def test_the_primary_key_is_unique(parsed):
    """`NONDERIV_TRANS_SK` is the SEC's own surrogate key. If it were not
    unique within a filing, the store would silently drop transactions when it
    deduplicated."""
    assert not parsed.duplicated(list(schema.INSIDER.primary_key)).any()


def test_form_three_reports_holdings_not_trades_and_is_dropped(parsed):
    """The fixture carries five Form 3 filings. They state what an insider owned
    on becoming one, which is not a transaction and must not be counted as
    buying."""
    assert set(parsed["form"].unique()) <= {"4", "4/A", "5", "5/A"}


# ─── The transaction code, which is the whole game ────────────────────────────


def test_only_open_market_codes_express_a_view(parsed):
    """Grants, exercises and withholding outnumber real trades and follow a
    schedule nobody chose this year. Filtering them is what separates an
    insider signal from a vesting calendar."""
    assert {"P", "S"} == form345.OPEN_MARKET_CODES

    open_market = parsed.loc[parsed["trans_code"].isin(form345.OPEN_MARKET_CODES)]
    mechanical = parsed.loc[parsed["trans_code"].isin({"A", "M", "F", "G"})]

    assert len(open_market) > 0
    assert len(mechanical) > 0, "the fixture must carry the codes that have to be excluded"


def test_compensation_transactions_are_kept_in_the_table_not_discarded(parsed):
    """The filter belongs at factor time, not at ingest. A grant is a real
    disclosed event; it is simply not a purchase. Dropping it here would make
    it impossible to measure how much of the data the filter removes."""
    assert set(parsed["trans_code"].unique()) - form345.OPEN_MARKET_CODES


def test_grants_are_priced_at_zero_so_a_dollar_factor_must_exclude_them(parsed):
    """A share issued at a price of zero is not a purchase at a bargain. Any
    factor summing shares times price has to see this coming."""
    grants = parsed.loc[parsed["trans_code"] == "A"]
    assert (grants["price"].fillna(0) == 0).any()


# ─── Point in time ────────────────────────────────────────────────────────────


def test_a_filing_is_never_dated_before_the_trade_it_reports(parsed):
    """The fixture contains one such row, deliberately. It is corrupt in the
    same way the seven EDGAR filings dated before their own period end were
    corrupt: a point-in-time join would surface the trade before it happened."""
    assert (parsed["filed"] >= parsed["trans_date"]).all()


def test_late_filings_survive_parsing_with_their_real_lag(parsed):
    """Form 4 is due in two business days, which is what makes joining on the
    transaction date look harmless. It is not: the fixture carries filings more
    than sixty days late, and in the full quarter the 99th percentile is 165
    days."""
    lag = (parsed["filed"] - parsed["trans_date"]).dt.days
    assert lag.median() <= 5
    assert lag.max() > 60


def test_filed_is_the_version_column_so_amendments_arrive_as_new_rows():
    """A restatement must not overwrite what was knowable before it existed."""
    assert schema.INSIDER.version_column == "filed"
    assert schema.INSIDER.date_column == "filed"


def test_amendments_are_kept_and_distinguishable(parsed):
    """Kept for auditability, marked so factors can exclude them."""
    assert parsed["form"].str.endswith("/A").any()


# ─── Joint filings ────────────────────────────────────────────────────────────


def test_a_joint_filing_does_not_multiply_its_transactions(parsed):
    """The failure this prevents inflates every share count by the number of
    co-filers. It is invisible in aggregate -- the numbers just come out larger
    -- which is why it is asserted rather than eyeballed."""
    joint = parsed.loc[parsed["n_owners"] > 1]
    assert len(joint) > 0, "the fixture must carry joint filings"
    assert not joint.duplicated(["accession", "trans_sk"]).any()


def test_the_owner_count_records_that_a_choice_was_made(parsed):
    """One owner is attached per transaction, so a distinct-buyer count
    undercounts joint filings. `n_owners` is what makes the size of that
    undercount measurable instead of assumed."""
    assert parsed["n_owners"].max() > 1
    assert (parsed["n_owners"] >= 1).all()


def test_choosing_the_owner_is_deterministic(parsed, source):
    with zipfile.ZipFile(FIXTURE) as archive:
        again = coerce(source.parse_archive(archive), schema.INSIDER)
    pd.testing.assert_frame_equal(parsed, again)


# ─── Tickers ──────────────────────────────────────────────────────────────────


def test_the_listing_register_wins_over_the_symbol_on_the_filing(tmp_path):
    """A ticker is reassigned when a company dies and its successor takes the
    symbol -- the BBBY case. CIK is never reused, so the register is the safe
    key and the filing's own symbol is only a fallback."""
    with zipfile.ZipFile(FIXTURE) as archive:
        raw = form345._read(archive, "SUBMISSION.tsv", form345.SUBMISSION_COLUMNS)
    cik = raw["ISSUERCIK"].dropna().iloc[0].zfill(10)

    source = form345.InsiderSource(
        cache_dir=tmp_path / "cache", tickers=pd.Series({cik: "REGISTERED"})
    )
    with zipfile.ZipFile(FIXTURE) as archive:
        out = source.parse_archive(archive)

    assert (out.loc[out["cik"] == cik, "ticker"] == "REGISTERED").all()


def test_a_company_the_register_does_not_know_falls_back_to_the_filed_symbol(parsed):
    assert (parsed["ticker"].str.len() > 0).mean() > 0.9


# ─── Failing loudly ───────────────────────────────────────────────────────────


def test_a_renamed_upstream_column_fails_at_ingest(tmp_path, source):
    """The schema exists so a source that changes shape breaks here rather than
    becoming a quietly absent factor months later."""
    path = tmp_path / "broken.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("SUBMISSION.tsv", "ACCESSION_NUMBER\tRENAMED\n1\t2\n")
        archive.writestr("NONDERIV_TRANS.tsv", "ACCESSION_NUMBER\n1\n")
        archive.writestr("REPORTINGOWNER.tsv", "ACCESSION_NUMBER\n1\n")

    with zipfile.ZipFile(path) as archive, pytest.raises(SourceError, match="expected columns"):
        source.parse_archive(archive)


def test_a_missing_member_fails_at_ingest(tmp_path, source):
    path = tmp_path / "empty.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("README.txt", "nothing here")

    with zipfile.ZipFile(path) as archive, pytest.raises(SourceError, match="missing"):
        source.parse_archive(archive)


def test_the_source_refuses_tables_it_does_not_serve(source):
    with pytest.raises(SourceError, match="does not provide"):
        source.fetch(schema.PRICES)


# ─── Dates ────────────────────────────────────────────────────────────────────


def test_the_date_format_is_pinned_not_inferred():
    """`03-04-2025` is ambiguous; `03-APR-2025` is not. Pinning the format is
    what stops a future pandas release reinterpreting the column."""
    parsed_dates = form345.parse_dates(pd.Series(["31-OCT-2025", "01-JAN-2015"]))
    assert parsed_dates.iloc[0] == pd.Timestamp("2025-10-31")
    assert parsed_dates.iloc[1] == pd.Timestamp("2015-01-01")


def test_an_unparseable_date_becomes_missing_rather_than_wrong():
    assert pd.isna(form345.parse_dates(pd.Series(["not-a-date"])).iloc[0])
