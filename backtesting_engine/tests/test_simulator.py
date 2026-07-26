"""Tests for TradeSimulator: entry/exit price determination, expiry
handling, and WIN/LOSS/TIE outcome logic."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from strategy_engine import SignalDirection
from backtesting_engine.simulator import TradeSimulator
from backtesting_engine.models import TradeOutcome

from .helpers import make_candles


@pytest.fixture
def simulator():
    return TradeSimulator()


def test_entry_is_next_candle_open_not_signal_candle_close(simulator):
    candles = make_candles(50)
    signal_index = 20
    trade = simulator.simulate(candles, signal_index, SignalDirection.BUY, expiry_candles=5)
    assert trade.entry_price == candles.iloc[signal_index + 1]["open"]
    assert trade.entry_time == candles.iloc[signal_index + 1]["timestamp"]


def test_exit_is_close_of_candle_after_expiry(simulator):
    candles = make_candles(50)
    signal_index = 20
    expiry = 5
    trade = simulator.simulate(candles, signal_index, SignalDirection.BUY, expiry_candles=expiry)
    expected_exit_index = signal_index + 1 + expiry
    assert trade.exit_price == candles.iloc[expected_exit_index]["close"]
    assert trade.exit_time == candles.iloc[expected_exit_index]["timestamp"]


def test_returns_none_when_insufficient_future_data(simulator):
    candles = make_candles(50)
    trade = simulator.simulate(candles, signal_index=48, direction=SignalDirection.BUY, expiry_candles=5)
    assert trade is None


def test_buy_win_when_price_rises():
    candles = make_candles(10)
    candles.loc[3, "open"] = 1.1000
    candles.loc[8, "close"] = 1.1050
    sim = TradeSimulator()
    trade = sim.simulate(candles, signal_index=2, direction=SignalDirection.BUY, expiry_candles=5)
    assert trade.outcome == TradeOutcome.WIN


def test_buy_loss_when_price_falls():
    candles = make_candles(10)
    candles.loc[3, "open"] = 1.1000
    candles.loc[8, "close"] = 1.0950
    sim = TradeSimulator()
    trade = sim.simulate(candles, signal_index=2, direction=SignalDirection.BUY, expiry_candles=5)
    assert trade.outcome == TradeOutcome.LOSS


def test_sell_win_when_price_falls():
    candles = make_candles(10)
    candles.loc[3, "open"] = 1.1000
    candles.loc[8, "close"] = 1.0950
    sim = TradeSimulator()
    trade = sim.simulate(candles, signal_index=2, direction=SignalDirection.SELL, expiry_candles=5)
    assert trade.outcome == TradeOutcome.WIN


def test_sell_loss_when_price_rises():
    candles = make_candles(10)
    candles.loc[3, "open"] = 1.1000
    candles.loc[8, "close"] = 1.1050
    sim = TradeSimulator()
    trade = sim.simulate(candles, signal_index=2, direction=SignalDirection.SELL, expiry_candles=5)
    assert trade.outcome == TradeOutcome.LOSS


def test_tie_when_entry_equals_exit_price():
    candles = make_candles(10)
    candles.loc[3, "open"] = 1.1000
    candles.loc[8, "close"] = 1.1000
    sim = TradeSimulator()
    trade = sim.simulate(candles, signal_index=2, direction=SignalDirection.BUY, expiry_candles=5)
    assert trade.outcome == TradeOutcome.TIE


def test_different_expiry_periods_change_exit_candle():
    candles = make_candles(100)
    sim = TradeSimulator()
    t1 = sim.simulate(candles, signal_index=10, direction=SignalDirection.BUY, expiry_candles=1)
    t5 = sim.simulate(candles, signal_index=10, direction=SignalDirection.BUY, expiry_candles=5)
    t15 = sim.simulate(candles, signal_index=10, direction=SignalDirection.BUY, expiry_candles=15)
    assert t1.exit_time < t5.exit_time < t15.exit_time
