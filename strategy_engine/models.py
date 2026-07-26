"""
Core data models for the Strategy Engine.

A `Signal` is the ONLY thing a strategy produces. It's a structured
object (not a bare string) so downstream modules -- the Filter Engine,
the Trade Simulator, the Trade Database -- can consume it without any
string-parsing, and so every signal is self-documenting: what fired,
how confident, and why.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Any


class SignalDirection(str, Enum):
    BUY = "BUY"
    SELL = "SELL"
    NO_SIGNAL = "NO_SIGNAL"


class StrategyCategory(str, Enum):
    TREND = "TREND"
    REVERSAL = "REVERSAL"
    BREAKOUT = "BREAKOUT"
    SCALPING = "SCALPING"
    MOMENTUM = "MOMENTUM"
    OTHER = "OTHER"


@dataclass(frozen=True)
class ConfidenceComponent:
    """One named contribution to a signal's confidence score. Every
    component records whether it actually fired, so `explain_signal`
    can report only the reasons that mattered, not the ones that were
    merely checked and didn't apply."""

    name: str
    points: float
    reason: str
    triggered: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Signal:
    """The structured output of every strategy. This -- not a bare
    "BUY"/"SELL" string -- is what the Filter Engine, Trade Simulator,
    and Trade Database consume."""

    direction: SignalDirection
    confidence: float  # 0-100
    reasons: list[str]
    strategy_name: str
    strategy_version: str
    pair: str
    timeframe: str
    timestamp: datetime
    confidence_breakdown: list[ConfidenceComponent] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        if not (0.0 <= self.confidence <= 100.0):
            raise ValueError(f"confidence must be in [0, 100], got {self.confidence}")
        if self.direction == SignalDirection.NO_SIGNAL and self.confidence != 0.0:
            # A NO_SIGNAL with a nonzero confidence is a contradiction --
            # there's no direction to be confident *about*.
            raise ValueError("NO_SIGNAL must carry confidence=0.0")

    def to_dict(self) -> dict:
        """Flat, JSON-friendly representation -- this is what the
        eventual Trade Database record will be built from."""
        return {
            "direction": self.direction.value,
            "confidence": self.confidence,
            "reasons": list(self.reasons),
            "strategy_name": self.strategy_name,
            "strategy_version": self.strategy_version,
            "pair": self.pair,
            "timeframe": self.timeframe,
            "timestamp": self.timestamp.isoformat(),
            "confidence_breakdown": [c.to_dict() for c in self.confidence_breakdown],
            "params": dict(self.params),
        }


@dataclass(frozen=True)
class StrategyMetadata:
    """Everything the platform needs to know about a strategy without
    instantiating it with specific parameters or running it -- used for
    catalog/introspection (e.g. "which strategies exist, what do they
    need, what pairs/sessions are they meant for")."""

    name: str
    version: str
    description: str
    author: str
    category: StrategyCategory
    required_indicators: list[dict]
    default_params: dict[str, Any]
    supported_timeframes: list[str]
    supported_expiries: list[str]
    min_history_required: int
    typical_trade_frequency: str
    recommended_sessions: list[str]
    supported_pairs: list[str]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["category"] = self.category.value
        return d
