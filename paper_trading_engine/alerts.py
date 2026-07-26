"""
Alert system: pluggable channels so future integrations (Telegram,
Discord, Email, etc.) implement the same `AlertChannel` interface
without touching anything that generates alerts. `LogAlertChannel` is
the only channel shipped today (prints/records in-memory); it's a
stand-in exactly like `ReplayLiveCandleSource` stands in for a real
broker feed -- the interface is what matters, not this one
implementation.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Optional

from .models import Alert, AlertType


class AlertChannel(ABC):
    @abstractmethod
    def send(self, alert: Alert) -> None:
        raise NotImplementedError


class LogAlertChannel(AlertChannel):
    """Records alerts in memory (and optionally prints them) -- the
    default channel. A Telegram/Discord/Email channel implements
    `send()` the same way, formatting `alert` for its own transport."""

    def __init__(self, verbose: bool = False):
        self.verbose = verbose
        self.history: list[Alert] = []

    def send(self, alert: Alert) -> None:
        self.history.append(alert)
        if self.verbose:
            print(f"[{alert.timestamp.isoformat()}] {alert.alert_type.value}: {alert.message}")


class AlertManager:
    def __init__(self, channels: Optional[list[AlertChannel]] = None):
        self.channels = channels or [LogAlertChannel()]

    def add_channel(self, channel: AlertChannel) -> None:
        self.channels.append(channel)

    def emit(self, alert_type: AlertType, message: str, strategy_name: Optional[str] = None, pair: Optional[str] = None, **data) -> Alert:
        alert = Alert(
            alert_type=alert_type, strategy_name=strategy_name, pair=pair, message=message,
            timestamp=datetime.now(timezone.utc), data=data,
        )
        for channel in self.channels:
            channel.send(alert)
        return alert

    def new_trade_opened(self, strategy_name: str, pair: str, direction: str, confidence: float) -> Alert:
        return self.emit(
            AlertType.NEW_TRADE_OPENED,
            f"{strategy_name} opened a {direction} trade on {pair} (confidence {confidence:.0f}%)",
            strategy_name=strategy_name, pair=pair, direction=direction, confidence=confidence,
        )

    def trade_closed(self, strategy_name: str, pair: str, outcome: str) -> Alert:
        return self.emit(
            AlertType.TRADE_CLOSED, f"{strategy_name} trade on {pair} closed: {outcome}",
            strategy_name=strategy_name, pair=pair, outcome=outcome,
        )

    def winning_streak(self, strategy_name: str, pair: str, streak_length: int) -> Alert:
        return self.emit(
            AlertType.WINNING_STREAK, f"{strategy_name} on {pair} is on a {streak_length}-trade winning streak",
            strategy_name=strategy_name, pair=pair, streak_length=streak_length,
        )

    def losing_streak(self, strategy_name: str, pair: str, streak_length: int) -> Alert:
        return self.emit(
            AlertType.LOSING_STREAK, f"{strategy_name} on {pair} is on a {streak_length}-trade losing streak",
            strategy_name=strategy_name, pair=pair, streak_length=streak_length,
        )

    def strategy_health_change(self, strategy_name: str, old_health: str, new_health: str) -> Alert:
        return self.emit(
            AlertType.STRATEGY_HEALTH_CHANGE, f"{strategy_name} health changed: {old_health} -> {new_health}",
            strategy_name=strategy_name, old_health=old_health, new_health=new_health,
        )

    def performance_drift(self, strategy_name: str, backtest_wr: float, paper_wr: float, status: str) -> Alert:
        return self.emit(
            AlertType.PERFORMANCE_DRIFT,
            f"{strategy_name} performance drift: backtest {backtest_wr:.1%} vs paper {paper_wr:.1%} -> {status}",
            strategy_name=strategy_name, backtest_win_rate=backtest_wr, paper_win_rate=paper_wr, status=status,
        )

    def filter_failure(self, filter_name: str, reason: str) -> Alert:
        return self.emit(AlertType.FILTER_FAILURE, f"Filter {filter_name} failed: {reason}", filter_name=filter_name, reason=reason)

    def strategy_disabled(self, strategy_name: str, reason: str) -> Alert:
        return self.emit(AlertType.STRATEGY_DISABLED, f"{strategy_name} disabled: {reason}", strategy_name=strategy_name)
