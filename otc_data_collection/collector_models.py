"""
Core data models for the Mass OTC Historical Data Collector.

Separate from `models.py` (which belongs to the History Scanner) --
this file is about tracking the *download* itself: how far a
(pair, timeframe) backfill has gotten, so an interrupted run can
resume without re-fetching or re-scanning anything it already has.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional


class CollectionPhase(str, Enum):
    """Lifecycle of a single (pair, timeframe) collection job."""
    PENDING = "PENDING"  # not started yet
    SCANNING = "SCANNING"  # discovering the earliest-available boundary
    BACKFILLING = "BACKFILLING"  # paginating backward toward the boundary
    TOPPING_UP = "TOPPING_UP"  # catching up from last stored candle to "now"
    COMPLETE = "COMPLETE"  # reached the earliest boundary and is caught up to now
    UNSUPPORTED = "UNSUPPORTED"  # scanner reported no data at all for this pair/timeframe
    ERROR = "ERROR"  # gave up after exhausting retries; needs a re-run to resume


@dataclass
class CollectionCheckpoint:
    """Persisted progress for one (pair, timeframe) pair. `cursor_ts`
    is the oldest timestamp fetched so far during the backward
    backfill pass -- on resume, the collector starts from here instead
    of "now", so already-downloaded history is never re-fetched."""
    pair: str
    timeframe: str
    phase: CollectionPhase
    target_earliest_ts: Optional[datetime] = None
    cursor_ts: Optional[datetime] = None  # backfill leg: oldest timestamp fetched so far
    top_up_cursor_ts: Optional[datetime] = None  # top-up leg: separate cursor so it never clobbers the backfill resume point
    candles_written_total: int = 0
    candles_corrupted_total: int = 0
    candles_duplicate_total: int = 0
    batches_fetched_total: int = 0
    retries_total: int = 0
    started_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None
    error_message: Optional[str] = None

    def to_row(self) -> dict:
        return {
            "pair": self.pair,
            "timeframe": self.timeframe,
            "phase": self.phase.value,
            "target_earliest_ts": self.target_earliest_ts.isoformat() if self.target_earliest_ts else None,
            "cursor_ts": self.cursor_ts.isoformat() if self.cursor_ts else None,
            "top_up_cursor_ts": self.top_up_cursor_ts.isoformat() if self.top_up_cursor_ts else None,
            "candles_written_total": self.candles_written_total,
            "candles_corrupted_total": self.candles_corrupted_total,
            "candles_duplicate_total": self.candles_duplicate_total,
            "batches_fetched_total": self.batches_fetched_total,
            "retries_total": self.retries_total,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
            "error_message": self.error_message,
        }


@dataclass
class CollectionProgressEvent:
    """Passed to an `on_progress` callback after each fetched batch, so
    a caller (CLI, dashboard, logger) can report progress without the
    collector knowing anything about how it's displayed."""
    pair: str
    timeframe: str
    phase: CollectionPhase
    batch_candles: int
    candles_written_total: int
    cursor_ts: Optional[datetime]
    target_earliest_ts: Optional[datetime]