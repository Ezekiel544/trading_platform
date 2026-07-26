"""
The most important tests in this module: proving the BacktestEngine
never lets a strategy or filter see future candles.

Two independent proofs are used:
1. Truncation equivalence: running the SAME strategy on a truncated
   dataset must produce IDENTICAL trades (up to the truncation point)
   as running it on the full dataset -- if future data were leaking in,
   truncating it would change earlier decisions.
2. Direct instrumentation: monkeypatching the Strategy Engine to record
   exactly what candle window it was called with at every step, then
   asserting that window's last timestamp/row-count never exceeds what
   should be "known" at that point.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import strategy_engine.engine as strategy_engine_module
from backtesting_engine.engine import BacktestEngine
from backtesting_engine.models import TradeOutcome

from .helpers import make_candles


@pytest.fixture
def candles():
    return make_candles(900, seed=5, trend=0.00001)


def test_truncated_dataset_produces_identical_early_trades(candles):
    """The core proof: trades fully resolved within the first half of
    the dataset must come out byte-identical whether the engine only
    ever sees that first half, or sees the whole thing. If the engine
    were leaking future candles into its decisions, shortening the
    dataset would change those earlier decisions."""
    engine = BacktestEngine()

    full_result = engine.run(candles, "MACD_CROSS", expiry_candles=5, filter_names=[], record_to_db=False)

    truncate_at = 450
    truncated_candles = candles.iloc[:truncate_at].reset_index(drop=True)
    truncated_result = engine.run(truncated_candles, "MACD_CROSS", expiry_candles=5, filter_names=[], record_to_db=False)

    cutoff_ts = candles.iloc[truncate_at - 1]["timestamp"]
    full_comparable = [t for t in full_result.trades if t.exit_time <= cutoff_ts]
    truncated_comparable = [t for t in truncated_result.trades if t.exit_time <= cutoff_ts]

    assert len(full_comparable) > 0, "test fixture produced no comparable trades -- weaken filters or lengthen data"
    assert len(full_comparable) == len(truncated_comparable)

    for t_full, t_trunc in zip(full_comparable, truncated_comparable):
        assert t_full.signal_timestamp == t_trunc.signal_timestamp
        assert t_full.direction == t_trunc.direction
        assert t_full.entry_price == t_trunc.entry_price
        assert t_full.exit_price == t_trunc.exit_price
        assert t_full.outcome == t_trunc.outcome
        assert t_full.confidence == t_trunc.confidence
        assert t_full.indicators_at_entry == t_trunc.indicators_at_entry


def test_strategy_engine_never_receives_rows_beyond_current_step(candles, monkeypatch):
    """Direct instrumentation: wrap StrategyEngine.run to record the
    exact candle window it was called with at every step, and verify
    the window's last timestamp always matches a real, already-passed
    candle -- never anything from later in the dataset."""
    seen_windows = []
    original_run = strategy_engine_module.StrategyEngine.run

    def spy_run(self, strategy_name, candles_arg, **kwargs):
        seen_windows.append(candles_arg.copy())
        return original_run(self, strategy_name, candles_arg, **kwargs)

    monkeypatch.setattr(strategy_engine_module.StrategyEngine, "run", spy_run)

    engine = BacktestEngine()
    engine.run(candles.iloc[:300].reset_index(drop=True), "MACD_CROSS", expiry_candles=5, filter_names=[], record_to_db=False)

    assert len(seen_windows) > 0
    full_timestamps = list(candles["timestamp"])

    for window in seen_windows:
        last_ts = window["timestamp"].iloc[-1]
        expected_index = full_timestamps.index(last_ts)
        assert len(window) == expected_index + 1
        pd.testing.assert_series_equal(
            window["timestamp"].reset_index(drop=True),
            pd.Series(full_timestamps[: expected_index + 1], name="timestamp"),
        )


def test_window_length_strictly_increases_across_steps(candles, monkeypatch):
    seen_lengths = []
    original_run = strategy_engine_module.StrategyEngine.run

    def spy_run(self, strategy_name, candles_arg, **kwargs):
        seen_lengths.append(len(candles_arg))
        return original_run(self, strategy_name, candles_arg, **kwargs)

    monkeypatch.setattr(strategy_engine_module.StrategyEngine, "run", spy_run)

    engine = BacktestEngine()
    engine.run(candles.iloc[:400].reset_index(drop=True), "MACD_CROSS", expiry_candles=5, filter_names=[], record_to_db=False)

    assert seen_lengths == sorted(seen_lengths)
    assert len(set(seen_lengths)) == len(seen_lengths)


def test_every_trade_outcome_matches_direct_simulator_check(candles):
    engine = BacktestEngine()
    result = engine.run(candles, "MACD_CROSS", expiry_candles=5, filter_names=[], record_to_db=False)
    assert len(result.trades) > 0

    for trade in result.trades:
        if trade.direction == "BUY":
            expected = TradeOutcome.WIN if trade.exit_price > trade.entry_price else (
                TradeOutcome.LOSS if trade.exit_price < trade.entry_price else TradeOutcome.TIE
            )
        else:
            expected = TradeOutcome.WIN if trade.exit_price < trade.entry_price else (
                TradeOutcome.LOSS if trade.exit_price > trade.entry_price else TradeOutcome.TIE
            )
        assert trade.outcome == expected


def test_expiry_candles_recorded_matches_requested(candles):
    engine = BacktestEngine()
    result = engine.run(candles, "MACD_CROSS", expiry_candles=7, filter_names=[], record_to_db=False)
    assert all(t.expiry_candles == 7 for t in result.trades)


def test_non_overlapping_trades_never_overlap_in_time(candles):
    engine = BacktestEngine()
    result = engine.run(candles, "MACD_CROSS", expiry_candles=5, filter_names=[], allow_overlapping_trades=False, record_to_db=False)
    trades = sorted(result.trades, key=lambda t: t.entry_time)
    for a, b in zip(trades, trades[1:]):
        assert b.entry_time >= a.exit_time


def test_allow_overlapping_trades_can_produce_more_trades(candles):
    engine = BacktestEngine()
    non_overlap = engine.run(candles, "MACD_CROSS", expiry_candles=5, filter_names=[], allow_overlapping_trades=False, record_to_db=False)
    overlap = engine.run(candles, "MACD_CROSS", expiry_candles=5, filter_names=[], allow_overlapping_trades=True, record_to_db=False)
    assert len(overlap.trades) >= len(non_overlap.trades)


def test_trade_record_has_all_required_fields(candles):
    engine = BacktestEngine()
    result = engine.run(candles, "MACD_CROSS", expiry_candles=5, filter_names=["ATR_FILTER"], record_to_db=False)
    assert result.trades
    t = result.trades[0]
    for field in (
        "trade_id", "run_id", "strategy_name", "strategy_version", "filter_configuration",
        "pair", "timeframe", "signal_timestamp", "entry_time", "entry_price", "expiry_candles",
        "exit_time", "exit_price", "direction", "outcome", "confidence", "confidence_breakdown",
        "filter_results", "indicators_at_entry", "market_session", "weekday", "hour",
        "market_state", "volatility", "trend_strength", "params",
    ):
        assert hasattr(t, field)


def test_rejected_signals_are_counted_but_produce_no_trade(candles):
    engine = BacktestEngine()
    result = engine.run(candles, "MACD_CROSS", expiry_candles=5, filter_names=["STRONG_TREND_SKIP"], record_to_db=False)
    assert result.rejected_signals >= 0
    assert result.accepted_signals == len(result.trades)
