"""SEC Form 3/4/5: insider transactions.

The quarterly Insider Transactions Data Sets, one ZIP per calendar quarter:

    https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets/2025q4_form345.zip

Structurally a sibling of the Financial Statement Data Sets that `edgar.py`
reads, and mercifully smaller -- about 8 MB a quarter against 120 MB. Three of
the ten members matter: `SUBMISSION.tsv` (one row per filing: accession, filing
date, issuer CIK, form type), `NONDERIV_TRANS.tsv` (one row per reported trade)
and `REPORTINGOWNER.tsv` (who filed it). They join on `ACCESSION_NUMBER`.

Why this source rather than crawling Form 4 XML: the alternative is enumerating
the full-text index and fetching several hundred thousand documents a year, one
request each. The bulk sets are forty-odd downloads for the same content.

**The transaction code is what makes this data usable or useless.** Of 59,678
non-derivative transactions in 2025Q4, only 5,447 are open-market purchases and
22,489 are sales; the remaining 31,742 are grants (`A`), option exercises
(`M`), tax withholding (`F`), gifts (`G`) and other mechanics. Those are the
output of a compensation schedule, not a view about the price -- they happen on
vesting dates decided years earlier. An insider signal built without filtering
them measures the vesting calendar and will look seasonal, persistent and
entirely spurious. This is the Form 4 analogue of `close` versus `close_adj`:
a quiet corruption that survives casual review. `OPEN_MARKET_CODES` is the
filter, and `usquant.features.library` is where it is applied.

Four more hazards, each of which silently degrades the output if missed:

1. **Filing date, not transaction date.** Form 4 is due within two business
   days of the trade, and the median lag in 2025Q4 is exactly two -- which is
   what makes this look safe to ignore. The 99th percentile is 165 days.
   Joining on `TRANS_DATE` hands the model information months before it was
   public for the tail of filings, the same defect as joining fundamentals on
   `period_end`. A handful of rows go further and are dated *before* the trade
   they report; those are dropped at parse time.
2. **Amendments.** `DOCUMENT_TYPE` of `4/A` restates an earlier filing (402 of
   36,421 filings in 2025Q4). They are kept, with their own filing date, so a
   query as of an earlier date returns what was actually known then. Factors
   read originals only; see `usquant.features.library`.
3. **Joint filings.** One accession can carry several reporting owners -- 1,040
   of 36,421 in 2025Q4. Merging owners onto transactions multiplies the rows
   and inflates every share count. One row per transaction is kept, carrying
   the lowest owner CIK and a count of how many there were.
4. **Dates are `31-OCT-2025`.** Parsed with an explicit format; inference on a
   column like this is how a `%d-%m` / `%m-%d` swap gets in.
"""

from __future__ import annotations

import os
import zipfile
from pathlib import Path

import pandas as pd
import requests

from usquant.data import schema
from usquant.data.source import SourceError, coerce, empty
from usquant.data.sources.edgar import (
    DEFAULT_USER_AGENT,
    Quarter,
    quarters_between,
)

BASE_URL = "https://www.sec.gov/files/structureddata/data/insider-transactions-data-sets"

# The only codes that express a view about the price. Everything else is
# compensation mechanics on a schedule set long before.
#
#   P  open-market or private purchase
#   S  open-market or private sale
#
# Deliberately excluded, with counts from 2025Q4 for scale:
#   A  grant, award or other acquisition from the issuer   (8,994)
#   M  exercise or conversion of a derivative              (8,141)
#   F  shares withheld by the issuer to pay tax            (8,096)
#   G  bona fide gift                                      (2,342)
OPEN_MARKET_CODES = frozenset({"P", "S"})

# The dataset begins in 2006q1, but this project's price mirror starts in 2015
# and coverage of the listed universe decays going further back.
DEFAULT_START = "2015-01-01"

SUBMISSION_COLUMNS = [
    "ACCESSION_NUMBER",
    "FILING_DATE",
    "PERIOD_OF_REPORT",
    "DOCUMENT_TYPE",
    "ISSUERCIK",
    "ISSUERTRADINGSYMBOL",
]
TRANSACTION_COLUMNS = [
    "ACCESSION_NUMBER",
    "NONDERIV_TRANS_SK",
    "TRANS_DATE",
    "TRANS_CODE",
    "TRANS_SHARES",
    "TRANS_PRICEPERSHARE",
    "TRANS_ACQUIRED_DISP_CD",
    "DIRECT_INDIRECT_OWNERSHIP",
    "SHRS_OWND_FOLWNG_TRANS",
]
OWNER_COLUMNS = [
    "ACCESSION_NUMBER",
    "RPTOWNERCIK",
    "RPTOWNER_RELATIONSHIP",
]

# Forms that report transactions. Form 3 is an initial statement of holdings
# and reports no trades; it is dropped rather than carried as empty rows.
TRANSACTION_FORMS = ("4", "5")

DATE_FORMAT = "%d-%b-%Y"


def parse_dates(series: pd.Series) -> pd.Series:
    """`31-OCT-2025` to a timestamp, with the format pinned.

    Explicit rather than inferred: pandas reads this format correctly today,
    but a column of ambiguous dates that silently switches interpretation is a
    class of bug that produces plausible output forever.
    """
    return pd.to_datetime(series, format=DATE_FORMAT, errors="coerce")


class InsiderSource:
    """Reads Form 4 transactions from the SEC quarterly insider datasets.

    Args:
        cache_dir: Where downloaded quarter ZIPs are kept.
        start: Earliest quarter to read.
        end: Latest quarter to read. Defaults to today.
        tickers: Issuer CIK to ticker mapping, usually taken from the listing
            register. Resolving through the register rather than through the
            filing's own `ISSUERTRADINGSYMBOL` is the safe path: a ticker is
            reassigned when a company dies and its successor takes the symbol,
            which is precisely the BBBY case `quality.check_ticker_reuse`
            exists to catch. CIK is never reused.
    """

    def __init__(
        self,
        cache_dir: Path,
        *,
        start: pd.Timestamp | str = DEFAULT_START,
        end: pd.Timestamp | str | None = None,
        tickers: pd.Series | None = None,
        user_agent: str | None = None,
        session: requests.Session | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.start = pd.Timestamp(start)
        self.end = pd.Timestamp(end) if end is not None else pd.Timestamp.today()
        self.tickers = tickers if tickers is not None else pd.Series(dtype="object")
        self.user_agent = user_agent or os.environ.get("SEC_USER_AGENT") or DEFAULT_USER_AGENT
        self._session = session or requests.Session()

    # ─── Source protocol ──────────────────────────────────────────────────────

    def fetch(self, table: schema.Table, since: pd.Timestamp | None = None) -> pd.DataFrame:
        if table.key != schema.INSIDER.key:
            raise SourceError(f"InsiderSource does not provide {table.key!r}")

        start = max(self.start, pd.Timestamp(since)) if since is not None else self.start
        frames = [self.parse_quarter(q) for q in quarters_between(start, self.end)]
        frames = [f for f in frames if not f.empty]
        if not frames:
            return empty(schema.INSIDER)

        out = pd.concat(frames, ignore_index=True)
        if since is not None:
            out = out.loc[out["filed"] >= pd.Timestamp(since)]
        return coerce(out, schema.INSIDER)

    # ─── Parsing ──────────────────────────────────────────────────────────────

    def parse_quarter(self, quarter: Quarter) -> pd.DataFrame:
        path = self._ensure_downloaded(quarter)
        with zipfile.ZipFile(path) as archive:
            return self.parse_archive(archive)

    def parse_archive(self, archive: zipfile.ZipFile) -> pd.DataFrame:
        submissions = _read(archive, "SUBMISSION.tsv", SUBMISSION_COLUMNS)
        transactions = _read(archive, "NONDERIV_TRANS.tsv", TRANSACTION_COLUMNS)
        owners = _read(archive, "REPORTINGOWNER.tsv", OWNER_COLUMNS)
        return self._combine(submissions, transactions, owners)

    def _combine(
        self,
        submissions: pd.DataFrame,
        transactions: pd.DataFrame,
        owners: pd.DataFrame,
    ) -> pd.DataFrame:
        if submissions.empty or transactions.empty:
            return pd.DataFrame()

        subs = submissions.copy()
        subs["form"] = subs["DOCUMENT_TYPE"].str.upper().str.strip()
        base_form = subs["form"].str.replace("/A", "", regex=False)
        subs = subs.loc[base_form.isin(TRANSACTION_FORMS)]
        subs["cik"] = subs["ISSUERCIK"].str.zfill(10)
        subs["filed"] = parse_dates(subs["FILING_DATE"])
        subs["period_of_report"] = parse_dates(subs["PERIOD_OF_REPORT"])
        subs = subs.dropna(subset=["filed"])
        if subs.empty:
            return pd.DataFrame()

        # Hazard 3: collapse joint filings to one owner per accession before
        # they can multiply the transaction rows.
        owner = _primary_owner(owners)

        merged = transactions.merge(
            subs[
                [
                    "ACCESSION_NUMBER",
                    "cik",
                    "filed",
                    "period_of_report",
                    "form",
                    "ISSUERTRADINGSYMBOL",
                ]
            ],
            on="ACCESSION_NUMBER",
            how="inner",
        ).merge(owner, on="ACCESSION_NUMBER", how="left")

        if merged.empty:
            return pd.DataFrame()

        out = pd.DataFrame(
            {
                "accession": merged["ACCESSION_NUMBER"],
                "trans_sk": merged["NONDERIV_TRANS_SK"],
                "cik": merged["cik"],
                "ticker": self._resolve_tickers(merged),
                "filed": merged["filed"],
                "period_of_report": merged["period_of_report"],
                "form": merged["form"],
                "owner_cik": merged["owner_cik"].fillna(""),
                "owner_relationship": merged["owner_relationship"].fillna(""),
                "n_owners": merged["n_owners"].fillna(0),
                "trans_date": parse_dates(merged["TRANS_DATE"]),
                "trans_code": merged["TRANS_CODE"].fillna("").str.upper().str.strip(),
                "shares": pd.to_numeric(merged["TRANS_SHARES"], errors="coerce"),
                "price": pd.to_numeric(merged["TRANS_PRICEPERSHARE"], errors="coerce"),
                "acquired_disposed": merged["TRANS_ACQUIRED_DISP_CD"].fillna(""),
                "direct_indirect": merged["DIRECT_INDIRECT_OWNERSHIP"].fillna(""),
                "shares_owned_after": pd.to_numeric(
                    merged["SHRS_OWND_FOLWNG_TRANS"], errors="coerce"
                ),
            }
        )

        # A transaction with no date or no share count cannot be placed or
        # sized. Rare, and worth dropping here rather than defending against in
        # every factor.
        out = out.dropna(subset=["trans_date", "shares"])

        # A filing dated before the trade it reports is corrupt, not merely
        # unusual: a point-in-time join would make the trade visible before it
        # happened. One row in 59,678 in 2025Q4, which is the same order as the
        # seven EDGAR filings dated before their own period end. Dropped here so
        # nothing downstream has to know about it.
        return out.loc[out["filed"] >= out["trans_date"]].reset_index(drop=True)

    def _resolve_tickers(self, merged: pd.DataFrame) -> pd.Series:
        """CIK through the listing register, falling back to the filed symbol."""
        mapped = (
            merged["cik"].map(self.tickers)
            if len(self.tickers)
            else pd.Series(index=merged.index, dtype="object")
        )
        fallback = merged["ISSUERTRADINGSYMBOL"].fillna("").str.strip().str.upper()
        # "NONE" is what the SEC writes for a filer with no listed symbol.
        fallback = fallback.where(fallback != "NONE", "")
        return mapped.fillna(fallback).fillna("")

    # ─── Transport ────────────────────────────────────────────────────────────

    def url_for(self, quarter: Quarter) -> str:
        return f"{BASE_URL}/{quarter}_form345.zip"

    def _ensure_downloaded(self, quarter: Quarter) -> Path:
        path = self.cache_dir / f"{quarter}_form345.zip"
        if path.exists() and path.stat().st_size > 0:
            return path

        url = self.url_for(quarter)
        response = self._session.get(url, headers={"User-Agent": self.user_agent}, timeout=300)
        if response.status_code == 404:
            raise SourceError(
                f"{quarter} is not published at {url}. Insider datasets appear a few weeks "
                f"after quarter end; narrow the date range."
            )
        if not response.ok:
            raise SourceError(f"downloading {url} failed: {response.status_code}")

        # Written under a temporary name so an interrupted download is not
        # mistaken for a complete cache entry on the next run.
        tmp = path.with_suffix(".zip.part")
        tmp.write_bytes(response.content)
        tmp.replace(path)
        return path


def _read(archive: zipfile.ZipFile, member: str, columns: list[str]) -> pd.DataFrame:
    try:
        with archive.open(member) as handle:
            return pd.read_csv(handle, sep="\t", dtype=str, usecols=columns, on_bad_lines="skip")
    except KeyError as exc:
        raise SourceError(
            f"{member} is missing from the insider dataset archive; the SEC may have "
            f"changed its layout. Reconcile against usquant.data.schema before syncing."
        ) from exc
    except ValueError as exc:
        raise SourceError(
            f"{member} does not carry the expected columns {columns}. The SEC may have "
            f"renamed one; reconcile the adapter before syncing."
        ) from exc


def _primary_owner(owners: pd.DataFrame) -> pd.DataFrame:
    """One row per accession: the lowest owner CIK, and how many there were.

    A joint filing reports the same transaction once but lists every owner. Left
    as several rows, the merge onto transactions duplicates each trade and every
    share count downstream is inflated by the number of co-filers. Choosing the
    lowest CIK is arbitrary but deterministic; `n_owners` preserves the fact
    that a choice was made, so a distinct-buyer count can say by how much it
    undercounts.
    """
    if owners.empty:
        return pd.DataFrame(
            columns=["ACCESSION_NUMBER", "owner_cik", "owner_relationship", "n_owners"]
        )

    frame = owners.copy()
    frame["owner_cik"] = frame["RPTOWNERCIK"].fillna("").str.zfill(10)
    frame["owner_relationship"] = frame["RPTOWNER_RELATIONSHIP"].fillna("")
    counts = frame.groupby("ACCESSION_NUMBER").size().rename("n_owners")
    chosen = frame.sort_values(["ACCESSION_NUMBER", "owner_cik"]).drop_duplicates(
        "ACCESSION_NUMBER", keep="first"
    )
    return (
        chosen[["ACCESSION_NUMBER", "owner_cik", "owner_relationship"]]
        .merge(counts, on="ACCESSION_NUMBER", how="left")
        .reset_index(drop=True)
    )
