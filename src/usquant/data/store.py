"""Local mirror of the Sharadar tables.

Parquet on disk, queried through DuckDB. Single machine, no service to operate,
and the files are reproducible from the API so they are never committed.

Sync is incremental via `lastupdated`, which picks up both new rows and
upstream restatements of old ones. Restated rows replace their predecessors in
storage; this does not affect point-in-time correctness, which is enforced at
query time by `datekey` (see `usquant.data.pit`).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from usquant.data import schema
from usquant.data.client import SharadarClient, coerce, deduplicate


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
    """Parquet-backed store for the Sharadar tables."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    # ─── Layout ───────────────────────────────────────────────────────────────

    def path_for(self, table: schema.Table) -> Path:
        return self.root / f"{_slug(table)}.parquet"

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
        entry = self._read_state().get(_slug(table))
        if not entry or not entry.get("max_lastupdated"):
            return None
        return pd.Timestamp(entry["max_lastupdated"])

    # ─── Read ─────────────────────────────────────────────────────────────────

    def read(self, table: schema.Table) -> pd.DataFrame:
        """Return the stored table, or an empty conforming frame if unsynced."""
        path = self.path_for(table)
        if not path.exists():
            return coerce(pd.DataFrame(columns=list(table.columns)), table)
        return coerce(pd.read_parquet(path), table)

    def exists(self, table: schema.Table) -> bool:
        return self.path_for(table).exists()

    # ─── Write ────────────────────────────────────────────────────────────────

    def sync(
        self,
        client: SharadarClient,
        table: schema.Table,
        *,
        full: bool = False,
    ) -> SyncResult:
        """Fetch and merge `table` into the store.

        Args:
            client: Source of rows.
            table: Which table.
            full: Ignore stored sync state and refetch everything. Needed after
                a schema change, or to repair a store of uncertain provenance.

        Returns:
            What was fetched and how large the table now is.
        """
        since = None if (full or not table.incremental) else self.last_synced(table)

        # Overlap by a day. `lastupdated` has date granularity, so a strict
        # `>= last_seen` boundary can drop rows updated later on the same day
        # as the previous sync.
        if since is not None:
            since = since - pd.Timedelta(days=1)

        fetched = client.fetch(table, since=since)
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
        state[_slug(table)] = {
            "table": table.name,
            "rows": int(len(merged)),
            "max_lastupdated": _max_lastupdated(merged),
            "synced_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        self._write_state(state)

        return SyncResult(
            table=table.name,
            rows_fetched=int(len(fetched)),
            rows_total=int(len(merged)),
            since=since,
        )

    def write(self, table: schema.Table, frame: pd.DataFrame) -> None:
        """Replace a table outright. For fixtures and repairs, not for sync."""
        out = deduplicate(coerce(frame, table), table)
        out.to_parquet(self.path_for(table), index=False)
        state = self._read_state()
        state[_slug(table)] = {
            "table": table.name,
            "rows": int(len(out)),
            "max_lastupdated": _max_lastupdated(out),
            "synced_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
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


def _slug(table: schema.Table) -> str:
    return table.name.split("/")[-1].lower()


def _max_lastupdated(frame: pd.DataFrame) -> str | None:
    if "lastupdated" not in frame.columns or frame.empty:
        return None
    value = frame["lastupdated"].max()
    return None if pd.isna(value) else pd.Timestamp(value).strftime("%Y-%m-%d")
