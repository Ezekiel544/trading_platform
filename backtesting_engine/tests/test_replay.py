"""Tests for ReplayEngine: replay frame accuracy for the debugging
dashboard."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backtesting_engine.engine import BacktestEngine
from backtesting_engine.replay import ReplayEngine

from .helpers import make_candles


@pytest.fixture
def candles():
    return make_candles(600, seed=11, trend=0.00001)


@pytest.fixture
def trades(candles):
    engine = BacktestEngine()
    result = engine.run(candles, "MACD_CROSS", expiry_candles=5, filter_names=["ATR_FILTER"], record_to_db=False)
    assert result.trades, "test fixture produced no trades -- adjust seed/trend"
    return result.trades


def test_frame_contains_signal_entry_exit_events_in_order(candles, trades):
    replay = ReplayEngine(candles)
    frame = replay.build_frame(trades[0])
    labels = [e.label for e in frame.events]
    assert labels[0].startswith("Signal:")
    assert labels[1] == "Trade Open"
    assert labels[2].startswith("Trade ")

    times = [e.time for e in frame.events]
    assert times == sorted(times)


def test_frame_candle_window_spans_entry_through_exit(candles, trades):
    trade = trades[0]
    replay = ReplayEngine(candles, lookback=10, lookahead_buffer=2)
    frame = replay.build_frame(trade)

    frame_timestamps = [c["timestamp"] for c in frame.candles]
    assert trade.entry_time.isoformat() in frame_timestamps
    assert trade.exit_time.isoformat() in frame_timestamps


def test_frame_reasons_match_triggered_confidence_components(candles, trades):
    trade = trades[0]
    replay = ReplayEngine(candles)
    frame = replay.build_frame(trade)
    expected = [c["reason"] for c in trade.confidence_breakdown if c["triggered"] and c["points"] > 0]
    assert frame.reasons == expected


def test_frame_carries_filter_results_and_indicators(candles, trades):
    trade = trades[0]
    replay = ReplayEngine(candles)
    frame = replay.build_frame(trade)
    assert frame.filter_results == trade.filter_results
    assert frame.indicators_at_entry == trade.indicators_at_entry


def test_build_frames_are_sorted_chronologically(candles, trades):
    replay = ReplayEngine(candles)
    frames = replay.build_frames(trades)
    signal_times = [f.events[0].time for f in frames]
    assert signal_times == sorted(signal_times)


def test_to_json_produces_valid_json_matching_dashboard_schema(candles, trades):
    replay = ReplayEngine(candles)
    json_str = replay.to_json(trades[:5])
    data = json.loads(json_str)
    assert len(data) == min(5, len(trades))
    for frame in data:
        for key in ("trade_id", "strategy_name", "pair", "timeframe", "direction",
                     "outcome", "confidence", "reasons", "filter_results",
                     "indicators_at_entry", "candles", "events"):
            assert key in frame
