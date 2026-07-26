"""
Checkpoint Database: permanent progress tracking for the Mass OTC
Historical Data Collector, using the same SQLite pattern as
`ScanResultsDatabase` and `backtesting_engine.ResultsDatabase`.

This is what makes the collector resumable: after every batch of
candles is written to the Historical Data Engine, the checkpoint for
that (pair, timeframe) is updated in the same step. If the process is
killed at any point -- crash, Ctrl-C, power loss -- the next run reads
this database and continues from `cursor_ts` instead of starting over
from "now".
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from typing import Optional

from .collector_models import CollectionCheckpoint, CollectionPhase

_SCHEMA = """
CREATE TABLE IF NOT EXISTS collection_checkpoints (
    pair TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    phase TEXT NOT NULL,
    target_earliest_ts TEXT,
    cursor_ts TEXT,
    top_up_cursor_ts TEXT,
    candles_written_total INTEGER NOT NULL DEFAULT 0,
    candles_corrupted_total INTEGER NOT NULL DEFAULT 0,
    candles_duplicate_total INTEGER NOT NULL DEFAULT 0,
    batches_fetched_total INTEGER NOT NULL DEFAULT 0,
    retries_total INTEGER NOT NULL DEFAULT 0,
    started_at TEXT,
    updated_at TEXT NOT NULL,
    error_message TEXT,
    PRIMARY KEY (pair, timeframe)
);
"""


def _parse_ts(value: Optional[str]) -> Optional[datetime]:
    return datetime.fromisoformat(value) if value else None


class CollectionCheckpointDatabase:
    def __init__(self, path: str = ":memory:"):
        self.path = path
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def save(self, checkpoint: CollectionCheckpoint) -> None:
        checkpoint.updated_at = datetime.now(timezone.utc)
        if checkpoint.started_at is None:
            checkpoint.started_at = checkpoint.updated_at
        row = checkpoint.to_row()
        self._conn.execute(
            """INSERT OR REPLACE INTO collection_checkpoints VALUES
               (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                row["pair"], row["timeframe"], row["phase"],
                row["target_earliest_ts"], row["cursor_ts"], row["top_up_cursor_ts"],
                row["candles_written_total"], row["candles_corrupted_total"],
                row["candles_duplicate_total"], row["batches_fetched_total"],
                row["retries_total"], row["started_at"], row["updated_at"],
                row["error_message"],
            ),
        )
        self._conn.commit()

    def get(self, pair: str, timeframe: str) -> Optional[CollectionCheckpoint]:
        row = self._conn.execute(
            "SELECT * FROM collection_checkpoints WHERE pair = ? AND timeframe = ?",
            (pair, timeframe),
        ).fetchone()
        if row is None:
            return None
        cols = [c[0] for c in self._conn.execute(
            "SELECT * FROM collection_checkpoints LIMIT 0"
        ).description]
        d = dict(zip(cols, row))
        return CollectionCheckpoint(
            pair=d["pair"],
            timeframe=d["timeframe"],
            phase=CollectionPhase(d["phase"]),
            target_earliest_ts=_parse_ts(d["target_earliest_ts"]),
            cursor_ts=_parse_ts(d["cursor_ts"]),
            top_up_cursor_ts=_parse_ts(d["top_up_cursor_ts"]),
            candles_written_total=d["candles_written_total"],
            candles_corrupted_total=d["candles_corrupted_total"],
            candles_duplicate_total=d["candles_duplicate_total"],
            batches_fetched_total=d["batches_fetched_total"],
            retries_total=d["retries_total"],
            started_at=_parse_ts(d["started_at"]),
            updated_at=_parse_ts(d["updated_at"]),
            error_message=d["error_message"],
        )

    def all_checkpoints(self) -> list[CollectionCheckpoint]:
        rows = self._conn.execute("SELECT pair, timeframe FROM collection_checkpoints").fetchall()
        return [self.get(p, tf) for p, tf in rows]

    def jobs_needing_work(
        self, jobs: list[tuple[str, str]]
    ) -> list[tuple[str, str]]:
        """Which (pair, timeframe) jobs from the requested universe are
        not yet COMPLETE or UNSUPPORTED -- what a resumed run should
        still process. A job with no checkpoint at all is new work."""
        pending = []
        for pair, tf in jobs:
            cp = self.get(pair, tf)
            if cp is None or cp.phase not in (CollectionPhase.COMPLETE, CollectionPhase.UNSUPPORTED):
                pending.append((pair, tf))
        return pending