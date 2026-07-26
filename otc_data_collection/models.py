"""
Core data models for the OTC Data Collection System's History Scanner.

The Scanner's only job is to answer: "for this pair and timeframe, how
far back does IQ Option actually have data, and how many candles would
a full download realistically contain?" -- cheaply, without
downloading the full history just to measure it.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from typing import Optional


class ScanStatus(str, Enum):
    AVAILABLE = "AVAILABLE"        # earliest boundary found precisely
    LOWER_BOUND_ONLY = "LOWER_BOUND_ONLY"  # data exists at least this far back; true earliest wasn't reached within the probe range
    UNAVAILABLE = "UNAVAILABLE"    # no data at all for this pair/timeframe (delisted, unsupported, wrong name)
    ERROR = "ERROR"                 # scan could not complete (connection failure, etc.)


@dataclass(frozen=True)
class ScanResult:
    active: str  # IQ Option's asset identifier, e.g. "EURUSD-OTC"
    timeframe: str  # platform Timeframe value, e.g. "M1"
    status: ScanStatus
    earliest_available: Optional[datetime]
    estimated_total_candles: Optional[int]
    probe_count: int
    scan_duration_seconds: float
    scanned_at: datetime
    error_message: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "active": self.active, "timeframe": self.timeframe, "status": self.status.value,
            "earliest_available": self.earliest_available.isoformat() if self.earliest_available else None,
            "estimated_total_candles": self.estimated_total_candles,
            "probe_count": self.probe_count, "scan_duration_seconds": self.scan_duration_seconds,
            "scanned_at": self.scanned_at.isoformat(), "error_message": self.error_message,
        }