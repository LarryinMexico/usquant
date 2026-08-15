"""Sharadar data access.

`SharadarClient` is a protocol so the store, the universe builder, and the
quality gate can all be exercised without network access or a subscription.
`FakeSharadarClient` serves in-memory frames; `NasdaqDataLinkClient` talks to
the real API. Both return frames conforming to `usquant.data.schema`.
"""

from __future__ import annotations

import os
from typing import Protocol, runtime_checkable

import pandas as pd

from usquant.data import schema


class SharadarError(RuntimeError):
    """Raised when the upstream API is unusable or returns unexpected data."""


@runtime_checkable
class SharadarClient(Protocol):
    """Fetches whole Sharadar tables, optionally restricted to recent updates."""

    def fetch(self, table: schema.Table, since: pd.Timestamp | None = None) -> pd.DataFrame:
        """Return rows for `table`.

        Args:
            table: Which table to fetch.
            since: If given and the table supports it, return only rows whose
                `lastupdated` is on or after this date. This is what makes
                incremental sync pick up upstream restatements as well as new
                rows -- a date-based filter would miss a corrected figure for
                an old period.

        Returns:
            A frame whose columns are exactly `table.columns`, with dtypes
            coerced accordingly.
        """
        ...


# ─── Normalisation shared by all implementations ──────────────────────────────


def coerce(frame: pd.DataFrame, table: schema.Table) -> pd.DataFrame:
    """Project to the declared columns and coerce dtypes.

    Missing declared columns are an error rather than a silent fill: if
    Sharadar renames or drops a column we depend on, that must surface at sync
    time, not as mysteriously absent factor values months later.
    """
    missing = set(table.columns) - set(frame.columns)
    if missing:
        raise SharadarError(
            f"{table.name} is missing expected columns {sorted(missing)}. "
            f"Upstream schema may have changed; reconcile usquant.data.schema before syncing."
        )

    out = frame.loc[:, list(table.columns)].copy()
    for column, dtype in table.columns.items():
        if dtype == "date":
            out[column] = pd.to_datetime(out[column], errors="coerce")
        elif dtype == "float":
            out[column] = pd.to_numeric(out[column], errors="coerce").astype("float64")
        elif dtype == "int":
            out[column] = pd.to_numeric(out[column], errors="coerce").astype("Int64")
        else:
            out[column] = out[column].astype("string")

    return out.reset_index(drop=True)


def deduplicate(frame: pd.DataFrame, table: schema.Table) -> pd.DataFrame:
    """Collapse to one row per primary key, keeping the most recently updated.

    Sharadar restates: the same (ticker, dimension, datekey) can reappear with
    corrected figures and a newer `lastupdated`. Keeping the latest is correct
    for storage. Note this is a storage concern only -- it does not compromise
    point-in-time correctness, which is enforced at query time by filtering on
    `datekey`, not on `lastupdated`.
    """
    if not table.primary_key:
        return frame
    keys = list(table.primary_key)
    if "lastupdated" in frame.columns:
        frame = frame.sort_values([*keys, "lastupdated"])
    return frame.drop_duplicates(subset=keys, keep="last").reset_index(drop=True)


# ─── Test double ──────────────────────────────────────────────────────────────


class FakeSharadarClient:
    """In-memory client for tests.

    Constructed from raw frames keyed by table name. Applies the same coercion
    and `since` semantics as the real client, so tests exercise the real
    normalisation path rather than a simplified stand-in.
    """

    def __init__(self, frames: dict[str, pd.DataFrame]) -> None:
        self._frames = frames
        self.calls: list[tuple[str, pd.Timestamp | None]] = []

    def fetch(self, table: schema.Table, since: pd.Timestamp | None = None) -> pd.DataFrame:
        self.calls.append((table.name, since))
        raw = self._frames.get(table.name)
        if raw is None:
            return coerce(pd.DataFrame(columns=list(table.columns)), table)

        out = coerce(raw, table)
        if since is not None and table.incremental and "lastupdated" in out.columns:
            out = out.loc[out["lastupdated"] >= since].reset_index(drop=True)
        return out


# ─── Real client ──────────────────────────────────────────────────────────────


class NasdaqDataLinkClient:
    """Fetches from Nasdaq Data Link.

    Requires a Sharadar Core US Equities Bundle subscription. Reads the key
    from the `NASDAQ_DATA_LINK_API_KEY` environment variable unless one is
    passed explicitly.
    """

    def __init__(self, api_key: str | None = None) -> None:
        key = api_key or os.environ.get("NASDAQ_DATA_LINK_API_KEY")
        if not key:
            raise SharadarError(
                "NASDAQ_DATA_LINK_API_KEY is not set. Copy .env.example to .env and add a key "
                "from a Sharadar Core US Equities Bundle subscription. Tests and every offline "
                "code path run without it."
            )
        self._key = key

    def fetch(self, table: schema.Table, since: pd.Timestamp | None = None) -> pd.DataFrame:
        try:
            import nasdaqdatalink
        except ImportError as exc:  # pragma: no cover - dependency is declared
            raise SharadarError(
                "nasdaq-data-link is not installed; run `uv sync --all-extras`"
            ) from exc

        nasdaqdatalink.ApiConfig.api_key = self._key

        filters: dict[str, object] = {}
        if since is not None and table.incremental:
            filters["lastupdated"] = {"gte": since.strftime("%Y-%m-%d")}

        try:
            # paginate=True walks the cursor; these tables run to millions of rows.
            raw = nasdaqdatalink.get_table(table.name, paginate=True, **filters)
        except Exception as exc:
            raise SharadarError(f"fetching {table.name} failed: {exc}") from exc

        if raw is None or len(raw) == 0:
            return coerce(pd.DataFrame(columns=list(table.columns)), table)

        return coerce(raw, table)
