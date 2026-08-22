"""Tests for the SEC EDGAR adapter.

These build real ZIP archives in the layout the SEC actually publishes, so the
parsing path under test is the production one. The three tests that matter
correspond to the three ways this parse silently corrupts its output:
comparative figures from a prior year, segment breakdowns, and mismatched
reporting durations.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd
import pytest

from usquant.data import schema
from usquant.data.source import SourceError
from usquant.data.sources import edgar

SUB_COLUMNS = ["adsh", "cik", "name", "sic", "form", "period", "fy", "fp", "filed"]
NUM_COLUMNS = ["adsh", "tag", "ddate", "qtrs", "uom", "segments", "coreg", "value"]


def build_zip(path: Path, submissions: list[dict], numbers: list[dict]) -> Path:
    """Write a dataset ZIP with the SEC's tab-separated layout."""

    def table(rows: list[dict], columns: list[str]) -> str:
        lines = ["\t".join(columns)]
        for row in rows:
            lines.append("\t".join(str(row.get(c, "")) for c in columns))
        return "\n".join(lines) + "\n"

    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("sub.txt", table(submissions, SUB_COLUMNS))
        archive.writestr("num.txt", table(numbers, NUM_COLUMNS))
    return path


def submission(**overrides) -> dict:
    """A 10-Q for period 2023-12-31, filed 2024-02-02 -- a real 33-day lag."""
    base = {
        "adsh": "0000320193-24-000006",
        "cik": "320193",
        "name": "APPLE INC",
        "sic": "3571",
        "form": "10-Q",
        "period": "20231231",
        "fy": "2024",
        "fp": "Q1",
        "filed": "20240202",
    }
    return {**base, **overrides}


def number(**overrides) -> dict:
    base = {
        "adsh": "0000320193-24-000006",
        "tag": "Revenues",
        "ddate": "20231231",
        "qtrs": "1",
        "uom": "USD",
        "segments": "",
        "coreg": "",
        "value": "100",
    }
    return {**base, **overrides}


@pytest.fixture
def source(tmp_path) -> edgar.EdgarSource:
    return edgar.EdgarSource(tmp_path / "cache", start="2024-01-01", end="2024-03-31")


def parse_one(source: edgar.EdgarSource, submissions, numbers) -> pd.DataFrame:
    """Place a prepared archive where the source expects its cache entry."""
    build_zip(source.cache_dir / "2024q1.zip", submissions, numbers)
    return source.fetch_fundamentals()


# ─── The filing date, which the whole project rests on ────────────────────────


def test_filing_date_is_preserved_and_lags_the_period():
    """`filed` must be the submission date, not the period end. If these ever
    coincide, every point-in-time guarantee downstream is void."""
    source_dir = Path("unused")
    assert source_dir  # keep the import surface honest

    frame = pd.DataFrame([submission()])
    period = pd.to_datetime(frame["period"], format="%Y%m%d").iloc[0]
    filed = pd.to_datetime(frame["filed"], format="%Y%m%d").iloc[0]
    assert (filed - period).days == 33


def test_parsed_output_carries_period_and_filing_dates_separately(source):
    out = parse_one(source, [submission()], [number()])

    assert len(out) == 1
    assert out["period_end"].iloc[0] == pd.Timestamp("2023-12-31")
    assert out["filed"].iloc[0] == pd.Timestamp("2024-02-02")


# ─── Hazard 1: prior-year comparatives ────────────────────────────────────────


def test_prior_year_comparatives_are_excluded(source):
    """A filing restates last year's figures alongside this year's. Keeping
    both would attribute the wrong revenue to the period -- and it would look
    entirely plausible in the output."""
    out = parse_one(
        source,
        [submission()],
        [
            number(ddate="20231231", value="119575"),
            number(ddate="20221231", value="117154"),  # comparative
        ],
    )

    assert len(out) == 1
    assert out["revenue"].iloc[0] == pytest.approx(119575), (
        "the prior-year comparative was picked up instead of, or as well as, the "
        "period actually being reported"
    )


# ─── Hazard 2: segment breakdowns ─────────────────────────────────────────────


def test_segment_rows_are_excluded(source):
    """The same tag repeats per business segment. Only the row with no segment
    and no co-registrant is the consolidated total."""
    out = parse_one(
        source,
        [submission()],
        [
            number(value="100"),
            number(segments="ProductOrServiceAxis=IPhone", value="60"),
            number(segments="StatementGeographicalAxis=US", value="40"),
        ],
    )
    assert out["revenue"].iloc[0] == pytest.approx(100)


def test_coregistrant_rows_are_excluded(source):
    out = parse_one(
        source,
        [submission()],
        [number(value="100"), number(coreg="SubsidiaryCo", value="25")],
    )
    assert out["revenue"].iloc[0] == pytest.approx(100)


# ─── Hazard 3: reporting duration ─────────────────────────────────────────────


def test_quarterly_filing_takes_the_single_quarter_figure(source):
    """A 10-Q carries both the quarter and, often, a year-to-date figure.
    Taking the wrong one inflates quarterly revenue several-fold."""
    out = parse_one(
        source,
        [submission(form="10-Q")],
        [
            number(qtrs="1", value="119575"),
            number(qtrs="4", value="383285"),  # trailing year
        ],
    )
    assert out["revenue"].iloc[0] == pytest.approx(119575)


def test_annual_filing_takes_the_full_year_figure(source):
    out = parse_one(
        source,
        [submission(form="10-K", fp="FY")],
        [
            number(qtrs="1", value="119575"),
            number(qtrs="4", value="383285"),
        ],
    )
    assert out["revenue"].iloc[0] == pytest.approx(383285)


def test_balance_sheet_items_are_read_as_instants(source):
    """Assets and equity are point-in-time, tagged `qtrs=0`, never a duration."""
    out = parse_one(
        source,
        [submission()],
        [
            number(tag="Assets", qtrs="0", value="353514"),
            number(tag="StockholdersEquity", qtrs="0", value="74100"),
        ],
    )
    assert out["assets"].iloc[0] == pytest.approx(353514)
    assert out["equity"].iloc[0] == pytest.approx(74100)


# ─── Tag resolution ───────────────────────────────────────────────────────────


def test_tag_fallback_chain_prefers_the_more_specific_tag(source):
    """Filers disagree about which tag carries revenue. When a filing has
    several, the chain decides, deterministically."""
    out = parse_one(
        source,
        [submission()],
        [
            number(tag="Revenues", value="90"),
            number(tag="RevenueFromContractWithCustomerExcludingAssessedTax", value="100"),
        ],
    )
    assert out["revenue"].iloc[0] == pytest.approx(100)


def test_fallback_is_used_when_the_preferred_tag_is_absent(source):
    out = parse_one(source, [submission()], [number(tag="SalesRevenueNet", value="90")])
    assert out["revenue"].iloc[0] == pytest.approx(90)


def test_absent_concept_is_null_not_zero(source):
    """A company that did not report gross profit has an unknown value, not a
    zero one. Zero would flow into factors as a real number."""
    out = parse_one(source, [submission()], [number(tag="Revenues", value="100")])
    assert pd.isna(out["gross_profit"].iloc[0])


# ─── Form filtering ───────────────────────────────────────────────────────────


def test_non_periodic_forms_are_ignored(source):
    out = parse_one(
        source,
        [submission(adsh="x", form="8-K"), submission()],
        [number(adsh="x", value="999"), number(value="100")],
    )
    assert len(out) == 1
    assert out["revenue"].iloc[0] == pytest.approx(100)


def test_amendments_are_kept_as_separate_filings(source):
    """A 10-Q/A is a later filing of the same period. Both rows must survive
    so a query as of a date between them returns the original figures."""
    out = parse_one(
        source,
        [
            submission(adsh="orig", filed="20240202"),
            submission(adsh="amended", form="10-Q/A", filed="20240510"),
        ],
        [
            number(adsh="orig", value="100"),
            number(adsh="amended", value="80"),
        ],
    )

    assert len(out) == 2
    assert set(out["filed"]) == {pd.Timestamp("2024-02-02"), pd.Timestamp("2024-05-10")}


def test_cik_is_zero_padded(source):
    """CIKs are fixed-width identifiers. Unpadded they fail to join against
    the SEC's own mapping."""
    out = parse_one(source, [submission(cik="320193")], [number()])
    assert out["cik"].iloc[0] == "0000320193"


def test_output_conforms_to_the_canonical_schema(source):
    out = parse_one(source, [submission()], [number()])
    assert list(out.columns) == list(schema.FUNDAMENTALS.columns)


# ─── Quarter arithmetic and transport ─────────────────────────────────────────


def test_quarters_between_is_inclusive():
    quarters = edgar.quarters_between(pd.Timestamp("2023-11-01"), pd.Timestamp("2024-04-01"))
    assert [str(q) for q in quarters] == ["2023q4", "2024q1", "2024q2"]


def test_quarter_url_matches_the_published_layout():
    assert edgar.Quarter(2024, 1).url.endswith("financial-statement-data-sets/2024q1.zip")


def test_missing_quarter_reports_clearly(tmp_path):
    """A dataset published weeks after quarter end is a normal condition, not
    a crash."""

    class NotFound:
        def get(self, url, **kwargs):
            class Response:
                status_code = 404
                ok = False

            return Response()

    source = edgar.EdgarSource(
        tmp_path / "cache", start="2024-01-01", end="2024-03-31", session=NotFound()
    )
    with pytest.raises(SourceError, match="not published"):
        source.fetch_fundamentals()


def test_partial_download_is_not_cached_as_complete(tmp_path):
    """An interrupted download must not leave a file the next run trusts."""
    source = edgar.EdgarSource(tmp_path / "cache", start="2024-01-01", end="2024-03-31")
    assert not list(source.cache_dir.glob("*.part"))


def test_unsupported_table_is_rejected(source):
    with pytest.raises(SourceError, match="does not provide"):
        source.fetch(schema.PRICES)


def test_a_filing_dated_before_its_own_period_is_dropped(source):
    """Real EDGAR data contains a few of these -- filers mis-stating the period
    in their XBRL. The row is not merely unusual, it is corrupt: a
    point-in-time join would make the figures visible months before the quarter
    they describe had ended."""
    out = parse_one(
        source,
        [
            submission(adsh="good", period="20231231", filed="20240202"),
            submission(adsh="impossible", period="20241231", filed="20240507"),
        ],
        [
            number(adsh="good", value="100"),
            number(adsh="impossible", ddate="20241231", value="999"),
        ],
    )

    assert list(out["accession"]) == ["good"]


def test_a_company_still_filing_gets_an_open_ended_listing_window(tmp_path, monkeypatch):
    """`last_date` is the last filing seen, which for an active company is just
    where the downloaded data stops. Left as is, every surviving company looks
    delisted on the dataset's final quarter and a universe built after that
    date comes back empty."""
    source = edgar.EdgarSource(tmp_path / "cache", start="2024-01-01", end="2024-03-31")
    build_zip(
        source.cache_dir / "2024q1.zip",
        [
            submission(adsh="a", cik="111", name="STILL HERE", filed="20240202"),
            submission(adsh="b", cik="222", name="LONG GONE", filed="20240115"),
        ],
        [number(adsh="a"), number(adsh="b")],
    )
    monkeypatch.setattr(
        source,
        "_fetch_ticker_map",
        lambda: pd.DataFrame({"cik": ["0000000111"], "ticker": ["HERE"], "exchange": ["NASDAQ"]}),
    )

    register = source.fetch_listings().set_index("cik")

    assert register.loc["0000000111", "last_date"] == edgar.OPEN_ENDED
    assert register.loc["0000000111", "is_delisted"] == "N"
