"""Tests for WalkForwardRunner: train/validate/forward-test splitting."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backtesting_engine.walk_forward import WalkForwardRunner
from backtesting_engine.engine import BacktestEngine

from .helpers import make_candles


@pytest.fixture
def candles():
    return make_candles(1200, seed=8, trend=0.00001)


def test_produces_three_windows_by_default(candles):
    runner = WalkForwardRunner(BacktestEngine())
    report = runner.run(candles, "MACD_CROSS", filter_names=[], expiry_candles=5)
    labels = [w.label for w in report.windows]
    assert labels == ["train", "validate", "forward_test"]


def test_windows_are_non_overlapping_and_chronological(candles):
    runner = WalkForwardRunner(BacktestEngine())
    report = runner.run(candles, "MACD_CROSS", filter_names=[], expiry_candles=5)
    for w in report.windows:
        assert w.start_index < w.end_index
    for a, b in zip(report.windows, report.windows[1:]):
        assert a.end_index == b.start_index


def test_window_fractions_respected(candles):
    runner = WalkForwardRunner(BacktestEngine())
    report = runner.run(candles, "MACD_CROSS", train_frac=0.6, validate_frac=0.2, filter_names=[], expiry_candles=5)
    train = next(w for w in report.windows if w.label == "train")
    assert train.end_index == int(len(candles) * 0.6)


def test_summary_returns_dataframe_with_metrics(candles):
    runner = WalkForwardRunner(BacktestEngine())
    report = runner.run(candles, "MACD_CROSS", filter_names=[], expiry_candles=5)
    df = report.summary()
    assert set(["label", "start", "end", "trades", "win_rate"]).issubset(df.columns)
    assert len(df) == len(report.windows)


def test_is_stable_true_when_no_data():
    from backtesting_engine.walk_forward import WalkForwardReport
    report = WalkForwardReport(windows=[])
    assert report.is_stable() is True


def test_is_stable_detects_large_drop():
    from backtesting_engine.walk_forward import WalkForwardReport, WalkForwardWindow
    from backtesting_engine.metrics import PerformanceMetrics

    def fake_metrics(win_rate, trades):
        return PerformanceMetrics(
            total_trades=trades, wins=int(trades * win_rate), losses=trades - int(trades * win_rate),
            ties=0, win_rate=win_rate, win_loss_ratio=1.0, longest_win_streak=1, longest_loss_streak=1,
            average_confidence=80.0, trades_per_day=1.0, accepted_signals=trades, rejected_signals=0,
            filter_rejection_counts={}, trades_per_hour={}, trades_per_pair={}, trades_per_session={},
            trades_per_weekday={}, win_rate_per_hour={}, win_rate_per_session={}, win_rate_per_pair={},
        )

    train_window = WalkForwardWindow(label="train", start_index=0, end_index=100, result=None, metrics=fake_metrics(0.9, 50))
    forward_window = WalkForwardWindow(label="forward_test", start_index=100, end_index=200, result=None, metrics=fake_metrics(0.5, 50))
    report = WalkForwardReport(windows=[train_window, forward_window])
    assert report.is_stable(max_win_rate_drop=0.1) is False
    assert report.is_stable(max_win_rate_drop=0.5) is True
