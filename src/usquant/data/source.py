"""Data source protocol and shared normalisation.

A `Source` fetches one canonical table. Implementations live in
`usquant.data.sources`. The protocol exists so the store, the point-in-time
join, the universe and the quality gate can all be exercised without network
access, and so replacing a source -- or paying for a better one later --
touches nothing but an adapter.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import pandas as pd

from usquant.data import schema


class SourceError(RuntimeError):
    """Raised when a source is unusable or returns unexpected data."""


@runtime_checkable
class Source(Protocol):
    """Fetches a canonical table, optionally restricted to recent changes."""

    def fetch(self, table: schema.Table, since: pd.Timestamp | None = None) -> pd.DataFrame:
        """Return rows for `table`, conforming to `table.columns`.

        Args:
            table: Which canonical table to produce.
            since: If given and the table has a version column, return only
                rows changed on or after this date. A source without a version
                concept may ignore it and return everything; the store
                deduplicates.
        """
        ...


def coerce(frame: pd.DataFrame, table: schema.Table) -> pd.DataFrame:
    """Project to the declared columns and coerce dtypes.

    A missing declared column is an error rather than a silent fill. If a
    source renames or drops something we depend on, that has to surface at
    ingest, not as mysteriously absent factor values months later.
    """
    missing = set(table.columns) - set(frame.columns)
    if missing:
        raise SourceError(
            f"table {table.key!r} is missing expected columns {sorted(missing)}. "
            f"The source may have changed shape; reconcile the adapter against "
            f"usquant.data.schema before syncing."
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


def empty(table: schema.Table) -> pd.DataFrame:
    """An empty frame with the right columns and dtypes."""
    return coerce(pd.DataFrame(columns=list(table.columns)), table)


def deduplicate(frame: pd.DataFrame, table: schema.Table) -> pd.DataFrame:
    """Collapse to one row per primary key, keeping the newest version.

    A storage concern only. Point-in-time correctness is enforced at query
    time by filtering on `filed`, never on the version column -- so collapsing
    duplicate *ingests* here cannot hide a restatement, which is a distinct row
    with its own accession number and filing date.
    """
    if not table.primary_key:
        return frame
    keys = list(table.primary_key)
    if table.version_column and table.version_column in frame.columns:
        frame = frame.sort_values([*keys, table.version_column])
    return frame.drop_duplicates(subset=keys, keep="last").reset_index(drop=True)


class FakeSource:
    """In-memory source for tests.

    Applies the same coercion and `since` semantics as a real adapter, so
    tests exercise the production normalisation path rather than a simplified
    stand-in.
    """

    def __init__(self, frames: dict[str, pd.DataFrame]) -> None:
        self._frames = frames
        self.calls: list[tuple[str, pd.Timestamp | None]] = []

    def fetch(self, table: schema.Table, since: pd.Timestamp | None = None) -> pd.DataFrame:
        self.calls.append((table.key, since))
        raw = self._frames.get(table.key)
        if raw is None:
            return empty(table)

        out = coerce(raw, table)
        version = table.version_column
        if since is not None and version and version in out.columns:
            out = out.loc[out[version] >= since].reset_index(drop=True)
        return out
