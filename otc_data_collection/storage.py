"""
Scan Results Database: permanent storage for History Scanner results,
using the same SQLite pattern as `backtesting_engine.ResultsDatabase`.

Existing to make scanning resumable: a long scan across dozens of
pairs x several timeframes can be interrupted (network drop, process
restart) without losing already-completed results -- `pairs_needing_scan`
lets a re-run pick up only what's left.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from typing import Optional

import pandas as pd

from .models import ScanResult, ScanStatus

_SCHEMA = """
CREATE TABLE IF NOT EXISTS scan_results (
    active TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    status TEXT NOT NULL,
    earliest_available TEXT,
    estimated_total_candles INTEGER,
    probe_count INTEGER NOT NULL,
    scan_duration_seconds REAL NOT NULL,
    scanned_at TEXT NOT NULL,
    error_message TEXT,
    PRIMARY KEY (active, timeframe)
);
"""


class ScanResultsDatabase:
    def __init__(self, path: str = ":memory:"):
        self.path = path
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def delete_scan_result(self, active: str, timeframe: str) -> None:
        """Removes a cached scan verdict so the next scan is forced
        fresh. Used when deliberately re-checking a pair whose
        UNAVAILABLE verdict may have been wrong at the time (e.g. after
        a fix that unlocks previously-inaccessible assets) -- normal
        scanning should never need this, only an explicit re-check."""
        self._conn.execute(
            "DELETE FROM scan_results WHERE active = ? AND timeframe = ?", (active, timeframe)
        )
        self._conn.commit()

    def save_scan_result(self, result: ScanResult) -> None:
        self._conn.execute(
            """INSERT OR REPLACE INTO scan_results VALUES (?,?,?,?,?,?,?,?,?)""",
            (
                result.active, result.timeframe, result.status.value,
                result.earliest_available.isoformat() if result.earliest_available else None,
                result.estimated_total_candles, result.probe_count,
                result.scan_duration_seconds, result.scanned_at.isoformat(), result.error_message,
            ),
        )
        self._conn.commit()

    def get_scan_result(self, active: str, timeframe: str) -> Optional[dict]:
        row = self._conn.execute(
            "SELECT * FROM scan_results WHERE active = ? AND timeframe = ?", (active, timeframe)
        ).fetchone()
        if row is None:
            return None
        cols = [c[0] for c in self._conn.execute("SELECT * FROM scan_results LIMIT 0").description]
        return dict(zip(cols, row))

    def all_results(self) -> pd.DataFrame:
        return pd.read_sql_query("SELECT * FROM scan_results", self._conn)

    def pairs_needing_scan(
        self, actives: list[str], timeframes: list[str], max_age: Optional[timedelta] = None,
    ) -> list[tuple[str, str]]:
        existing = self.all_results()
        needed = []
        for active in actives:
            for tf in timeframes:
                match = existing[(existing["active"] == active) & (existing["timeframe"] == tf)] if not existing.empty else existing
                if match.empty:
                    needed.append((active, tf))
                    continue
                if max_age is not None:
                    scanned_at = pd.to_datetime(match.iloc[0]["scanned_at"])
                    if scanned_at.tz_localize(None) < (datetime.now(timezone.utc) - max_age).replace(tzinfo=None):
                        needed.append((active, tf))
        return needed

    def summary(self) -> pd.DataFrame:
        df = self.all_results()
        if df.empty:
            return df
        return df.groupby("status").size().reset_index(name="count")