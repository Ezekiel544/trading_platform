"""Tests for the StrategyEngine facade: auto-computing indicators,
running all strategies, and graceful handling of strategies whose
requirements aren't met."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from indicator_engine import IndicatorEngine
from strategy_engine import StrategyEngine, SignalDirection, list_strategies
from strategy_engine.validation import StrategyInputError

from .helpers import make_candles


@pytest.fixture
def engine():
    return StrategyEngine(indicator_engine=IndicatorEngine())


def test_run_auto_computes_indicators(engine):
    candles = make_candles(400)
    sig = engine.run("BB_REVERSAL", candles)
    assert sig.direction in (SignalDirection.BUY, SignalDirection.SELL, SignalDirection.NO_SIGNAL)


def test_run_accepts_precomputed_indicators(engine):
    candles = make_candles(400)
    strategy = engine._instantiate("BB_REVERSAL", {})
    precomputed = engine.indicator_engine.compute_many(candles, strategy.required_indicators)
    sig = engine.run("BB_REVERSAL", candles, indicators=precomputed)
    assert sig.strategy_name == "BB_REVERSAL"


def test_run_all_returns_a_signal_per_strategy(engine):
    candles = make_candles(500)
    signals = engine.run_all(candles)
    names = {s.strategy_name for s in signals}
    assert names == set(list_strategies())


def test_run_all_skips_strategies_with_insufficient_history_by_default(engine):
    candles = make_candles(10)  # too short for everything
    signals = engine.run_all(candles)  # should not raise
    assert signals == []


def test_run_all_raises_when_skip_on_error_false(engine):
    candles = make_candles(10)
    with pytest.raises(StrategyInputError):
        engine.run_all(candles, skip_on_error=False)


def test_run_all_with_subset_of_strategies(engine):
    candles = make_candles(400)
    signals = engine.run_all(candles, strategy_names=["BB_REVERSAL", "MACD_CROSS"])
    names = {s.strategy_name for s in signals}
    assert names == {"BB_REVERSAL", "MACD_CROSS"}


def test_pair_and_timeframe_inferred_from_candles_when_not_given(engine):
    candles = make_candles(400, pair="USDJPY", timeframe="H1")
    sig = engine.run("MACD_CROSS", candles)
    assert sig.pair == "USDJPY"
    assert sig.timeframe == "H1"


def test_strategy_params_are_forwarded(engine):
    candles = make_candles(400)
    sig = engine.run("BB_REVERSAL", candles, rsi_overbought=90, rsi_oversold=10)
    assert sig.params["rsi_overbought"] == 90
    assert sig.params["rsi_oversold"] == 10
