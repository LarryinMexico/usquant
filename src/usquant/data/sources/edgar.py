"""SEC EDGAR: fundamentals and the listing register.

Free, official, and the primary record rather than a vendor's reading of it.
Crucially for this project, every company that ever filed is present --
including ones that later went bankrupt -- and every filing carries the date it
was actually submitted.

Data comes from the quarterly Financial Statement Data Sets, one ZIP per
calendar quarter:

    https://www.sec.gov/files/dera/data/financial-statement-data-sets/2024q1.zip

Each holds `sub.txt` (one row per filing: accession, CIK, form, period end,
filing date) and `num.txt` (one row per reported number: accession, XBRL tag,
data date, value). Joining them on the accession number gives filing-dated
fundamentals.

Three parsing hazards, each of which silently corrupts the output if missed:

1. **Prior-year comparatives share the filing.** Apple's Q1 2024 report
   contains figures for both 2023-12-31 and 2022-12-31. Taking every row would
   attribute last year's revenue to this quarter. Rows are kept only where
   `ddate` matches the filing's own `period`.
2. **Segment breakdowns share the tag.** The same tag appears once for the
   consolidated entity and again per business segment or subsidiary. Only rows
   with empty `segments` and `coreg` are consolidated totals.
3. **Duration matters.** `qtrs` is 0 for balance-sheet instants, 1 for a single
   quarter, 4 for a full year. A 10-K's revenue is a `qtrs=4` row; a 10-Q's is
   `qtrs=1`. Mixing them makes annual revenue look like quarterly.

Companies also disagree about which tag carries a concept -- Apple reports
revenue as `RevenueFromContractWithCustomerExcludingAssessedTax`, others as
`Revenues` -- so each field resolves through a fallback chain.
"""

from __future__ import annotations

import io
import os
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import requests

from usquant.data import schema
from usquant.data.source import SourceError, coerce, empty

BASE_URL = "https://www.sec.gov/files/dera/data/financial-statement-data-sets"
TICKERS_URL = "https://www.sec.gov/files/company_tickers_exchange.json"

# The SEC asks automated clients to identify themselves and throttles those
# that do not. See https://www.sec.gov/os/webmaster-faq#developers
DEFAULT_USER_AGENT = "usquant research (set SEC_USER_AGENT in .env)"

# Forms that report a period. Amendments are matched by prefix.
PERIODIC_FORMS = ("10-K", "10-Q")

# Stand-in for "still listed as far as we know". A real far-future date rather
# than a null, so date comparisons stay simple everywhere downstream.
OPEN_ENDED = pd.Timestamp("2099-12-31")

# Concept to candidate XBRL tags, most specific first. Filers differ in which
# tag they use, and some use several across years.
TAG_CHAINS: dict[str, tuple[str, ...]] = {
    "revenue": (
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
        "Revenues",
        "SalesRevenueNet",
        "SalesRevenueGoodsNet",
    ),
    "net_income": (
        "NetIncomeLoss",
        "ProfitLoss",
        "NetIncomeLossAvailableToCommonStockholdersBasic",
    ),
    "equity": (
        "StockholdersEquity",
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest",
    ),
    "assets": ("Assets",),
    "liabilities": ("Liabilities",),
    "operating_cash_flow": ("NetCashProvidedByUsedInOperatingActivities",),
    "capex": (
        "PaymentsToAcquirePropertyPlantAndEquipment",
        "PaymentsToAcquireProductiveAssets",
    ),
    "gross_profit": ("GrossProfit",),
    "shares_diluted": (
        "WeightedAverageNumberOfDilutedSharesOutstanding",
        "WeightedAverageNumberOfDilutedSharesOutstandingBasicAndDiluted",
    ),
}

# Balance-sheet concepts are instants (`qtrs == 0`); the rest are durations.
INSTANT_FIELDS = frozenset({"equity", "assets", "liabilities"})

ALL_TAGS = frozenset(tag for chain in TAG_CHAINS.values() for tag in chain)


@dataclass(frozen=True, slots=True)
class Quarter:
    year: int
    quarter: int

    def __str__(self) -> str:
        return f"{self.year}q{self.quarter}"

    @property
    def url(self) -> str:
        return f"{BASE_URL}/{self}.zip"

    @property
    def end(self) -> pd.Timestamp:
        return pd.Timestamp(year=self.year, month=self.quarter * 3, day=1) + pd.offsets.MonthEnd(0)


def quarters_between(start: pd.Timestamp, end: pd.Timestamp) -> list[Quarter]:
    """Calendar quarters covering a date range, oldest first."""
    periods = pd.period_range(pd.Timestamp(start), pd.Timestamp(end), freq="Q")
    return [Quarter(p.year, p.quarter) for p in periods]


class EdgarSource:
    """Reads fundamentals and listings from the SEC quarterly datasets.

    Downloaded ZIPs are cached on disk. They are large -- roughly 120 MB each,
    expanding to about 600 MB -- so `num.txt` is streamed and filtered rather
    than loaded whole.
    """

    def __init__(
        self,
        cache_dir: Path,
        *,
        start: pd.Timestamp | str = "2009-01-01",
        end: pd.Timestamp | str | None = None,
        user_agent: str | None = None,
        session: requests.Session | None = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.start = pd.Timestamp(start)
        self.end = pd.Timestamp(end) if end is not None else pd.Timestamp.today()
        self.user_agent = user_agent or os.environ.get("SEC_USER_AGENT") or DEFAULT_USER_AGENT
        self._session = session or requests.Session()

    # ─── Source protocol ──────────────────────────────────────────────────────

    def fetch(self, table: schema.Table, since: pd.Timestamp | None = None) -> pd.DataFrame:
        if table.key == schema.FUNDAMENTALS.key:
            return self.fetch_fundamentals(since=since)
        if table.key == schema.LISTINGS.key:
            return self.fetch_listings()
        raise SourceError(f"EdgarSource does not provide {table.key!r}")

    # ─── Fundamentals ─────────────────────────────────────────────────────────

    def fetch_fundamentals(self, since: pd.Timestamp | None = None) -> pd.DataFrame:
        """Filing-dated fundamentals across the configured quarters."""
        start = max(self.start, pd.Timestamp(since)) if since is not None else self.start
        frames = [self._parse_quarter(quarter) for quarter in quarters_between(start, self.end)]
        frames = [f for f in frames if not f.empty]
        if not frames:
            return empty(schema.FUNDAMENTALS)

        out = pd.concat(frames, ignore_index=True)
        if since is not None:
            out = out.loc[out["filed"] >= pd.Timestamp(since)]
        return coerce(out, schema.FUNDAMENTALS)

    def _parse_quarter(self, quarter: Quarter) -> pd.DataFrame:
        path = self._ensure_downloaded(quarter)
        with zipfile.ZipFile(path) as archive:
            submissions = self._read_submissions(archive)
            if submissions.empty:
                return pd.DataFrame()
            numbers = self._read_numbers(archive, set(submissions["accession"]))
        return self._combine(submissions, numbers)

    @staticmethod
    def _read_submissions(archive: zipfile.ZipFile) -> pd.DataFrame:
        with archive.open("sub.txt") as handle:
            frame = pd.read_csv(
                handle,
                sep="\t",
                dtype=str,
                usecols=["adsh", "cik", "name", "sic", "form", "period", "fy", "fp", "filed"],
            )

        base_form = frame["form"].str.upper().str.replace("/A", "", regex=False)
        frame = frame.loc[base_form.isin(PERIODIC_FORMS)].copy()

        frame["accession"] = frame["adsh"]
        frame["cik"] = frame["cik"].str.zfill(10)
        frame["period_end"] = pd.to_datetime(frame["period"], format="%Y%m%d", errors="coerce")
        frame["filed"] = pd.to_datetime(frame["filed"], format="%Y%m%d", errors="coerce")
        frame["fiscal_period"] = frame["fp"].fillna("")
        # A filing with no usable period end cannot be placed in time.
        frame = frame.dropna(subset=["period_end", "filed"])

        # A handful of filers mis-state the period in their XBRL, producing a
        # report dated before the period it claims to cover. Roughly seven rows
        # in a quarter of a million, all small filers, but each one is corrupt
        # rather than merely unusual: a point-in-time join would make the
        # figures visible months before the quarter they describe had ended.
        # Dropped here so nothing downstream has to know about them.
        return frame.loc[frame["filed"] >= frame["period_end"]]

    @staticmethod
    def _read_numbers(archive: zipfile.ZipFile, accessions: set[str]) -> pd.DataFrame:
        """Stream num.txt, keeping only consolidated rows for tags we use.

        Roughly 500 MB uncompressed per quarter, of which a fraction of a
        percent survives the filter, so it is read in chunks.
        """
        kept: list[pd.DataFrame] = []
        with archive.open("num.txt") as handle:
            reader = pd.read_csv(
                handle,
                sep="\t",
                dtype=str,
                usecols=["adsh", "tag", "ddate", "qtrs", "uom", "segments", "coreg", "value"],
                chunksize=500_000,
                on_bad_lines="skip",
            )
            for chunk in reader:
                subset = chunk.loc[
                    chunk["adsh"].isin(accessions)
                    & chunk["tag"].isin(ALL_TAGS)
                    # Consolidated entity only: a non-empty segment or coreg is
                    # a breakdown, and summing or picking arbitrarily among them
                    # would silently misstate the total.
                    & chunk["segments"].isna()
                    & chunk["coreg"].isna()
                ]
                if not subset.empty:
                    kept.append(subset)

        if not kept:
            return pd.DataFrame(columns=["adsh", "tag", "ddate", "qtrs", "uom", "value"])

        numbers = pd.concat(kept, ignore_index=True)
        numbers["ddate"] = pd.to_datetime(numbers["ddate"], format="%Y%m%d", errors="coerce")
        numbers["value"] = pd.to_numeric(numbers["value"], errors="coerce")
        numbers["qtrs"] = pd.to_numeric(numbers["qtrs"], errors="coerce")
        return numbers

    @staticmethod
    def _combine(submissions: pd.DataFrame, numbers: pd.DataFrame) -> pd.DataFrame:
        if numbers.empty:
            return pd.DataFrame()

        merged = numbers.merge(
            submissions[["accession", "period_end", "form"]],
            left_on="adsh",
            right_on="accession",
            how="inner",
        )

        # Hazard 1: drop prior-year comparatives carried in the same filing.
        merged = merged.loc[merged["ddate"] == merged["period_end"]]

        # Hazard 3: a full-year filing states flows over four quarters, a
        # quarterly one over a single quarter.
        base_form = merged["form"].str.upper().str.replace("/A", "", regex=False)
        expected_duration = base_form.map({"10-K": 4, "10-Q": 1})

        columns = {}
        for field, chain in TAG_CHAINS.items():
            wanted_qtrs = 0 if field in INSTANT_FIELDS else expected_duration
            rows = merged.loc[merged["tag"].isin(chain) & (merged["qtrs"] == wanted_qtrs)]
            if rows.empty:
                columns[field] = pd.Series(dtype="float64")
                continue

            # Resolve the fallback chain: prefer the earliest tag listed.
            priority = {tag: rank for rank, tag in enumerate(chain)}
            rows = rows.assign(_rank=rows["tag"].map(priority)).sort_values(["adsh", "_rank"])
            columns[field] = rows.drop_duplicates("adsh", keep="first").set_index("adsh")["value"]

        values = pd.DataFrame(columns)
        out = submissions.set_index("accession").join(values, how="left").reset_index()
        out["ticker"] = ""  # resolved later against the listing register
        for field in TAG_CHAINS:
            if field not in out.columns:
                out[field] = pd.NA
        return out

    # ─── Listings ─────────────────────────────────────────────────────────────

    def fetch_listings(self) -> pd.DataFrame:
        """The listing register: every CIK that filed, with its active window.

        The window is derived from filing history rather than from an exchange
        feed, because no free feed covers companies that have since delisted.
        A company whose last 10-K landed in 2021 stopped being investable
        around then; that is a proxy, and an honest one, but it is a proxy.

        Tickers and exchanges are resolved from the SEC's current mapping,
        which by construction only knows about companies that still exist.
        Names it cannot resolve keep an empty ticker and an `UNKNOWN` exchange
        and are marked delisted. They belong in the register precisely because
        they are the survivorship gap -- see `usquant.data.coverage`, whose
        denominator deliberately ignores the exchange field for this reason.
        """
        spans: list[pd.DataFrame] = []
        for quarter in quarters_between(self.start, self.end):
            path = self._ensure_downloaded(quarter)
            with zipfile.ZipFile(path) as archive:
                submissions = self._read_submissions(archive)
            if not submissions.empty:
                spans.append(submissions[["cik", "name", "sic", "filed"]])

        if not spans:
            return empty(schema.LISTINGS)

        history = pd.concat(spans, ignore_index=True)
        register = (
            history.groupby("cik")
            .agg(
                name=("name", "last"),
                industry=("sic", "last"),
                first_date=("filed", "min"),
                last_date=("filed", "max"),
            )
            .reset_index()
        )

        mapping = self._fetch_ticker_map()
        register = register.merge(mapping, on="cik", how="left")

        register["ticker"] = register["ticker"].fillna("")
        register["exchange"] = register["exchange"].fillna("UNKNOWN")
        register["sector"] = ""
        register["category"] = "Domestic Common Stock"

        # A filer whose last periodic report predates the dataset's own end has
        # stopped reporting, which for an operating company means it is gone.
        stale_after = self.end - pd.DateOffset(months=9)
        still_filing = register["last_date"] >= stale_after
        register["is_delisted"] = (~still_filing).map({True: "Y", False: "N"})

        # `last_date` is the last filing seen, which for a company still filing
        # is simply where the downloaded data stops -- not a delisting. Left as
        # is, every active company appears to delist on the dataset's final
        # quarter, and any universe built after that date comes back empty.
        # Active filers get an open-ended window instead.
        register.loc[still_filing, "last_date"] = OPEN_ENDED

        return coerce(register, schema.LISTINGS)

    def _fetch_ticker_map(self) -> pd.DataFrame:
        """Current CIK to ticker and exchange, from the SEC's own mapping."""
        payload = self._get_json(TICKERS_URL)
        frame = pd.DataFrame(payload["data"], columns=payload["fields"])
        frame["cik"] = frame["cik"].astype(str).str.zfill(10)
        return frame[["cik", "ticker", "exchange"]].drop_duplicates("cik")

    # ─── Transport ────────────────────────────────────────────────────────────

    def _ensure_downloaded(self, quarter: Quarter) -> Path:
        path = self.cache_dir / f"{quarter}.zip"
        if path.exists() and path.stat().st_size > 0:
            return path

        response = self._session.get(
            quarter.url, headers={"User-Agent": self.user_agent}, timeout=300
        )
        if response.status_code == 404:
            raise SourceError(
                f"{quarter} is not published at {quarter.url}. Datasets appear a few weeks "
                f"after quarter end; narrow the date range."
            )
        if not response.ok:
            raise SourceError(f"downloading {quarter.url} failed: {response.status_code}")

        # Write via a temporary name so an interrupted download cannot be
        # mistaken for a complete cache entry on the next run.
        tmp = path.with_suffix(".zip.part")
        tmp.write_bytes(response.content)
        tmp.replace(path)
        return path

    def _get_json(self, url: str) -> dict:
        response = self._session.get(url, headers={"User-Agent": self.user_agent}, timeout=60)
        if not response.ok:
            raise SourceError(f"fetching {url} failed: {response.status_code}")
        return response.json()


def read_zip(path: Path) -> Iterator[tuple[str, io.BytesIO]]:
    """Yield the named members of a dataset ZIP. Exposed for inspection."""
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            with archive.open(name) as handle:
                yield name, io.BytesIO(handle.read())
