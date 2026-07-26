"""
Core data models for the Filter Engine.

A filter never generates a signal -- it only looks at a Signal (from
the Strategy Engine) plus market data, and decides PASS or FAIL. The
result is always a structured `FilterResult`, never a bare boolean, so
the eventual rejection report ("Signal Rejected / Reason / Confidence /
Explanation") can be built without any string-parsing.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Any


class FilterOutcome(str, Enum):
    PASS = "PASS"
    FAIL = "FAIL"


@dataclass(frozen=True)
class FilterResult:
    """The structured output of a single filter's evaluation."""

    filter_name: str
    filter_version: str
    outcome: FilterOutcome
    reason: str  # short, single-line summary (e.g. "ADX above threshold")
    score: float  # 0-100: how confident the FILTER is in its own PASS/FAIL decision
    confidence_contribution: float  # signed points applied to the signal's confidence (+/-)
    explanation: list[str] = field(default_factory=list)  # detailed bullet-point reasons
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))

    def __post_init__(self):
        if not (0.0 <= self.score <= 100.0):
            raise ValueError(f"score must be in [0, 100], got {self.score}")

    def to_dict(self) -> dict:
        return {
            "filter_name": self.filter_name,
            "filter_version": self.filter_version,
            "outcome": self.outcome.value,
            "reason": self.reason,
            "score": self.score,
            "confidence_contribution": self.confidence_contribution,
            "explanation": list(self.explanation),
            "timestamp": self.timestamp.isoformat(),
        }


@dataclass(frozen=True)
class FilterMetadata:
    name: str
    version: str
    description: str
    default_params: dict[str, Any]
    required_indicators: list[dict]
    dependencies: list[str]
    supported_timeframes: list[str]
    supported_pairs: list[str]

    def to_dict(self) -> dict:
        return asdict(self)
