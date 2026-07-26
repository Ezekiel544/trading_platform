"""Tests for the pluggable alert system."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from paper_trading_engine.alerts import AlertManager, LogAlertChannel, AlertChannel
from paper_trading_engine.models import AlertType


def test_log_channel_records_alerts():
    channel = LogAlertChannel()
    manager = AlertManager(channels=[channel])
    manager.new_trade_opened("MACD_CROSS", "EURUSD", "BUY", 80.0)
    assert len(channel.history) == 1
    assert channel.history[0].alert_type == AlertType.NEW_TRADE_OPENED


def test_multiple_channels_all_receive_alerts():
    channel_a, channel_b = LogAlertChannel(), LogAlertChannel()
    manager = AlertManager(channels=[channel_a, channel_b])
    manager.trade_closed("MACD_CROSS", "EURUSD", "WIN")
    assert len(channel_a.history) == 1
    assert len(channel_b.history) == 1


def test_custom_channel_interface_is_pluggable():
    """A future Telegram/Discord/Email channel just implements
    AlertChannel.send() -- proving the interface works with a
    non-LogAlertChannel implementation."""
    received = []

    class CollectorChannel(AlertChannel):
        def send(self, alert):
            received.append(alert.message)

    manager = AlertManager(channels=[CollectorChannel()])
    manager.strategy_disabled("MACD_CROSS", "critical health")
    assert len(received) == 1
    assert "MACD_CROSS" in received[0]


def test_all_alert_types_are_emittable():
    channel = LogAlertChannel()
    manager = AlertManager(channels=[channel])
    manager.new_trade_opened("S", "P", "BUY", 80.0)
    manager.trade_closed("S", "P", "WIN")
    manager.winning_streak("S", "P", 5)
    manager.losing_streak("S", "P", 4)
    manager.strategy_health_change("S", "GOOD", "WEAKENING")
    manager.performance_drift("S", 0.7, 0.5, "DRIFT_WARNING")
    manager.filter_failure("ATR_FILTER", "insufficient history")
    manager.strategy_disabled("S", "critical health")

    emitted_types = {a.alert_type for a in channel.history}
    assert emitted_types == set(AlertType)


def test_add_channel_after_construction():
    manager = AlertManager(channels=[])
    channel = LogAlertChannel()
    manager.add_channel(channel)
    manager.trade_closed("S", "P", "LOSS")
    assert len(channel.history) == 1
