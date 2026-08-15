"""Local mirror of the canonical tables.

Parquet on disk, queried through DuckDB. Single machine, no service to
operate, and the files are reproducible from their sources so they are never
committed.

Sync is incremental where a table has a version column, which picks up both
new rows and upstream corrections. Storage keeps the newest version of a row;
this does not affect point-in-time correctness, which is enforced at query
time by `filed` (see `usquant.data.pit`).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from usquant.data import schema
from usquant.data.source import Source, coerce, deduplicate, empty


@dataclass(frozen=True, slots=True)
class SyncResult:
    table: str
    rows_fetched: int
    rows_total: int
    since: pd.Timestamp | None

    @property
    def was_full_sync(self) -> bool:
        return self.since is None


class Store:
    """Parquet-backed store for the canonical tables."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    # ─── Layout ───────────────────────────────────────────────────────────────

    def path_for(self, table: schema.Table) -> Path:
        return self.root / f"{table.key}.parquet"

    def _meta_path(self) -> Path:
        return self.root / "sync_state.json"

    # ─── Sync state ───────────────────────────────────────────────────────────

    def _read_state(self) -> dict[str, dict]:
        path = self._meta_path()
        if not path.exists():
            return {}
        return json.loads(path.read_text())

    def _write_state(self, state: dict[str, dict]) -> None:
        # Atomic: a crash mid-write must not leave a truncated state file that
        # makes the next sync think it is further along than it is.
        tmp = self._meta_path().with_suffix(".json.tmp")
        tmp.write_text(json.dumps(state, indent=2, sort_keys=True))
        tmp.replace(self._meta_path())

    def last_synced(self, table: schema.Table) -> pd.Timestamp | None:
        entry = self._read_state().get(table.key)
        if not entry or not entry.get("max_version"):
            return None
        return pd.Timestamp(entry["max_version"])

    # ─── Read ─────────────────────────────────────────────────────────────────

    def read(self, table: schema.Table) -> pd.DataFrame:
        """Return the stored table, or an empty conforming frame if unsynced."""
        path = self.path_for(table)
        if not path.exists():
            return empty(table)
        return coerce(pd.read_parquet(path), table)

    def exists(self, table: schema.Table) -> bool:
        return self.path_for(table).exists()

    # ─── Write ────────────────────────────────────────────────────────────────

    def sync(
        self,
        source: Source,
        table: schema.Table,
        *,
        full: bool = False,
    ) -> SyncResult:
        """Fetch and merge `table` into the store.

        Args:
            source: Where rows come from.
            table: Which table.
            full: Ignore stored sync state and refetch everything. Needed after
                a schema change, or to repair a store of uncertain provenance.

        Returns:
            What was fetched and how large the table now is.
        """
        since = None if (full or not table.incremental) else self.last_synced(table)

        # Overlap by a day. Version stamps have date granularity, so a strict
        # `>= last_seen` boundary can drop rows changed later on the same day
        # as the previous sync.
        if since is not None:
            since = since - pd.Timedelta(days=1)

        fetched = source.fetch(table, since=since)
        fetched = coerce(fetched, table)

        if since is None:
            merged = fetched
        else:
            merged = pd.concat([self.read(table), fetched], ignore_index=True)

        merged = deduplicate(merged, table)
        if table.date_column:
            merged = merged.sort_values(
                [table.date_column, *[k for k in table.primary_key if k != table.date_column]]
            ).reset_index(drop=True)

        merged.to_parquet(self.path_for(table), index=False)

        state = self._read_state()
        state[table.key] = {
            "table": table.key,
            "rows": len(merged),
            "max_version": _max_version(merged, table),
            "synced_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        self._write_state(state)

        return SyncResult(
            table=table.key,
            rows_fetched=len(fetched),
            rows_total=len(merged),
            since=since,
        )

    def write(self, table: schema.Table, frame: pd.DataFrame) -> None:
        """Replace a table outright. For fixtures and repairs, not for sync."""
        out = deduplicate(coerce(frame, table), table)
        out.to_parquet(self.path_for(table), index=False)
        state = self._read_state()
        state[table.key] = {
            "table": table.key,
            "rows": len(out),
            "max_version": _max_version(out, table),
            "synced_at": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        self._write_state(state)

    # ─── Query ────────────────────────────────────────────────────────────────

    def query(self, sql: str) -> pd.DataFrame:
        """Run SQL against the parquet files.

        Each table is exposed as a view under its short key, so
        `SELECT * FROM sep WHERE ticker = 'AAPL'` works without loading
        everything into memory first.
        """
        import duckdb

        conn = duckdb.connect()
        try:
            for key, table in schema.ALL_TABLES.items():
                path = self.path_for(table)
                if path.exists():
                    conn.execute(
                        f"CREATE VIEW {key} AS SELECT * FROM read_parquet('{path.as_posix()}')"
                    )
            return conn.execute(sql).fetch_df()
        finally:
            conn.close()


def _max_version(frame: pd.DataFrame, table: schema.Table) -> str | None:
    """The newest version stamp in a frame, or None if the table has none."""
    version = table.version_column
    if not version or version not in frame.columns or frame.empty:
        return None
    value = frame[version].max()
    return None if pd.isna(value) else pd.Timestamp(value).strftime("%Y-%m-%d")
