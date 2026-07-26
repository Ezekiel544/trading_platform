"""
Core data models for the Paper Trading Engine.

Closed virtual trades convert directly into `backtesting_engine.TradeRecord`
-- the same model backtests produce -- so every downstream module
(Analytics Engine, Trade Explorer, Replay) works on paper trades with
zero new code. `OpenVirtualTrade` only exists for the in-flight period
between signal generation and trade resolution, which TradeRecord has
no representation for (it requires an exit price/time that doesn't
exist yet).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Optional


class VirtualTradeStatus(str, Enum):
    PENDING_ENTRY = "PENDING_ENTRY"  # signal accepted, waiting for the next candle to open the position
    OPEN = "OPEN"                     # position open, waiting for expiry
    CLOSED = "CLOSED"                  # resolved -- converted to a TradeRecord


class AlertType(str, Enum):
    NEW_TRADE_OPENED = "NEW_TRADE_OPENED"
    TRADE_CLOSED = "TRADE_CLOSED"
    WINNING_STREAK = "WINNING_STREAK"
    LOSING_STREAK = "LOSING_STREAK"
    STRATEGY_HEALTH_CHANGE = "STRATEGY_HEALTH_CHANGE"
    PERFORMANCE_DRIFT = "PERFORMANCE_DRIFT"
    FILTER_FAILURE = "FILTER_FAILURE"
    STRATEGY_DISABLED = "STRATEGY_DISABLED"


class ValidationStatus(str, Enum):
    VALIDATED = "VALIDATED"
    DRIFT_WARNING = "DRIFT_WARNING"
    DRIFT_CRITICAL = "DRIFT_CRITICAL"
    INSUFFICIENT_DATA = "INSUFFICIENT_DATA"


@dataclass
class Alert:
    alert_type: AlertType
    strategy_name: Optional[str]
    pair: Optional[str]
    message: str
    timestamp: datetime
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "alert_type": self.alert_type.value, "strategy_name": self.strategy_name,
            "pair": self.pair, "message": self.message,
            "timestamp": self.timestamp.isoformat(), "data": self.data,
        }


@dataclass
class OpenVirtualTrade:
    """A signal that has been accepted and is awaiting entry or
    expiry -- not yet a completed TradeRecord."""

    trade_id: str
    strategy_name: str
    strategy_version: str
    filter_configuration: list[str]
    pair: str
    timeframe: str
    direction: str
    signal_timestamp: datetime
    confidence: float
    confidence_breakdown: list[dict]
    filter_results: list[dict]
    indicators_at_entry: dict[str, float]
    expiry_candles: int
    params: dict[str, Any]

    status: VirtualTradeStatus = VirtualTradeStatus.PENDING_ENTRY
    entry_time: Optional[datetime] = None
    entry_price: Optional[float] = None
    candles_remaining: Optional[int] = None
    market_session: Optional[str] = None
    market_state: Optional[str] = None
    volatility: Optional[float] = None
    trend_strength: Optional[float] = None

    def to_dict(self) -> dict:
        d = dict(self.__dict__)
        d["status"] = self.status.value
        d["signal_timestamp"] = self.signal_timestamp.isoformat()
        d["entry_time"] = self.entry_time.isoformat() if self.entry_time else None
        return d
