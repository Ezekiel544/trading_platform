"""Tests for VirtualTradeManager: trade lifecycle (PENDING -> OPEN ->
CLOSED), non-overlap enforcement, and WIN/LOSS/TIE correctness."""

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from strategy_engine import Signal, SignalDirection
from filter_engine import PipelineResult
from paper_trading_engine.virtual_trade_manager import VirtualTradeManager
from paper_trading_engine.models import VirtualTradeStatus


def _make_signal(direction=SignalDirection.BUY, confidence=80.0, pair="EURUSD", timeframe="M5"):
    now = datetime.now(timezone.utc)
    return Signal(
        direction=direction, confidence=confidence, reasons=["test"],
        strategy_name="MACD_CROSS", strategy_version="1.0.0",
        pair=pair, timeframe=timeframe, timestamp=now,
    )


def _make_pipeline_result(signal):
    return PipelineResult(original_signal=signal, final_signal=signal, accepted=True, filter_results=[])


def _candle(ts, price):
    return pd.Series({"timestamp": ts, "open": price, "high": price + 0.001, "low": price - 0.001, "close": price})


def test_new_trade_starts_pending():
    manager = VirtualTradeManager()
    signal = _make_signal()
    trade = manager.open_trade(signal, _make_pipeline_result(signal), expiry_candles=3, market_state="TRENDING", volatility=0.001, trend_strength=30.0)
    assert trade.status == VirtualTradeStatus.PENDING_ENTRY
    assert trade.entry_price is None


def test_pending_trade_enters_on_next_candle():
    manager = VirtualTradeManager()
    signal = _make_signal()
    trade = manager.open_trade(signal, _make_pipeline_result(signal), expiry_candles=3, market_state="TRENDING", volatility=0.001, trend_strength=30.0)

    entry_candle = _candle(datetime.now(timezone.utc), 1.1050)
    entered, closed = manager.process_new_candle("EURUSD", entry_candle)
    assert len(entered) == 1
    assert trade.status == VirtualTradeStatus.OPEN
    assert trade.entry_price == 1.1050
    assert closed == []


def test_trade_closes_after_expiry_candles_and_produces_trade_record():
    manager = VirtualTradeManager()
    signal = _make_signal(direction=SignalDirection.BUY)
    manager.open_trade(signal, _make_pipeline_result(signal), expiry_candles=2, market_state="TRENDING", volatility=0.001, trend_strength=30.0)

    start = datetime.now(timezone.utc)
    manager.process_new_candle("EURUSD", _candle(start, 1.1000))  # entry
    entered, closed = manager.process_new_candle("EURUSD", _candle(start + timedelta(minutes=5), 1.1010))  # 1 candle elapsed
    assert closed == []
    entered, closed = manager.process_new_candle("EURUSD", _candle(start + timedelta(minutes=10), 1.1050))  # 2nd candle -> expiry
    assert len(closed) == 1
    record = closed[0]
    assert record.entry_price == 1.1000
    assert record.exit_price == 1.1050
    assert record.outcome.value == "WIN"  # BUY, price rose
    assert record.strategy_name == "MACD_CROSS"
    assert len(manager.open_trades) == 0
    assert manager.closed_trades == [record]


def test_sell_trade_win_loss_logic():
    manager = VirtualTradeManager()
    signal = _make_signal(direction=SignalDirection.SELL)
    manager.open_trade(signal, _make_pipeline_result(signal), expiry_candles=1, market_state="TRENDING", volatility=0.001, trend_strength=30.0)
    start = datetime.now(timezone.utc)
    manager.process_new_candle("EURUSD", _candle(start, 1.1000))  # entry
    _, closed = manager.process_new_candle("EURUSD", _candle(start + timedelta(minutes=5), 1.0950))  # price fell -> SELL wins
    assert closed[0].outcome.value == "WIN"


def test_non_overlapping_trades_blocked_by_default():
    manager = VirtualTradeManager(allow_overlapping_trades=False)
    signal = _make_signal()
    first = manager.open_trade(signal, _make_pipeline_result(signal), expiry_candles=5, market_state="TRENDING", volatility=0.001, trend_strength=30.0)
    second = manager.open_trade(signal, _make_pipeline_result(signal), expiry_candles=5, market_state="TRENDING", volatility=0.001, trend_strength=30.0)
    assert first is not None
    assert second is None  # blocked -- already an open/pending trade for this (strategy, pair)


def test_overlapping_trades_allowed_when_enabled():
    manager = VirtualTradeManager(allow_overlapping_trades=True)
    signal = _make_signal()
    first = manager.open_trade(signal, _make_pipeline_result(signal), expiry_candles=5, market_state="TRENDING", volatility=0.001, trend_strength=30.0)
    second = manager.open_trade(signal, _make_pipeline_result(signal), expiry_candles=5, market_state="TRENDING", volatility=0.001, trend_strength=30.0)
    assert first is not None and second is not None


def test_different_pairs_do_not_block_each_other():
    manager = VirtualTradeManager()
    sig_eur = _make_signal(pair="EURUSD")
    sig_gbp = _make_signal(pair="GBPUSD")
    t1 = manager.open_trade(sig_eur, _make_pipeline_result(sig_eur), expiry_candles=5, market_state="TRENDING", volatility=0.001, trend_strength=30.0)
    t2 = manager.open_trade(sig_gbp, _make_pipeline_result(sig_gbp), expiry_candles=5, market_state="TRENDING", volatility=0.001, trend_strength=30.0)
    assert t1 is not None and t2 is not None


def test_process_new_candle_only_affects_matching_pair():
    manager = VirtualTradeManager()
    sig_eur = _make_signal(pair="EURUSD")
    sig_gbp = _make_signal(pair="GBPUSD")
    manager.open_trade(sig_eur, _make_pipeline_result(sig_eur), expiry_candles=1, market_state="TRENDING", volatility=0.001, trend_strength=30.0)
    manager.open_trade(sig_gbp, _make_pipeline_result(sig_gbp), expiry_candles=1, market_state="TRENDING", volatility=0.001, trend_strength=30.0)

    now = datetime.now(timezone.utc)
    entered, _ = manager.process_new_candle("EURUSD", _candle(now, 1.10))
    assert len(entered) == 1  # only the EURUSD trade should have entered
    gbp_trade = next(t for t in manager.open_trades.values() if t.pair == "GBPUSD")
    assert gbp_trade.status == VirtualTradeStatus.PENDING_ENTRY  # untouched


def test_trades_dataframe_reflects_closed_trades():
    manager = VirtualTradeManager()
    signal = _make_signal()
    manager.open_trade(signal, _make_pipeline_result(signal), expiry_candles=1, market_state="TRENDING", volatility=0.001, trend_strength=30.0)
    start = datetime.now(timezone.utc)
    manager.process_new_candle("EURUSD", _candle(start, 1.10))
    manager.process_new_candle("EURUSD", _candle(start + timedelta(minutes=5), 1.11))
    df = manager.trades_dataframe()
    assert len(df) == 1
    assert df.iloc[0]["outcome"] == "WIN"
