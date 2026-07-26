"""Tests for ParameterSweep: grid generation and ranked results."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backtesting_engine.optimization import ParameterSweep
from backtesting_engine.engine import BacktestEngine

from .helpers import make_candles


def test_grid_produces_full_cartesian_product():
    combos = ParameterSweep.grid({"a": [1, 2], "b": [10, 20, 30]})
    assert len(combos) == 6
    assert {"a": 1, "b": 10} in combos
    assert {"a": 2, "b": 30} in combos


def test_grid_single_param():
    combos = ParameterSweep.grid({"a": [1, 2, 3]})
    assert combos == [{"a": 1}, {"a": 2}, {"a": 3}]


@pytest.fixture
def candles():
    return make_candles(700, seed=10, trend=0.00001)


def test_run_produces_one_entry_per_grid_combo(candles):
    sweep = ParameterSweep(BacktestEngine())
    entries = sweep.run(candles, "MACD_CROSS", {"macd_fast_period": [8, 12]}, filter_names=[])
    assert len(entries) == 2
    assert {e.params["macd_fast_period"] for e in entries} == {8, 12}


def test_rank_sorts_by_win_rate_descending(candles):
    sweep = ParameterSweep(BacktestEngine())
    entries = sweep.run(candles, "MACD_CROSS", {"macd_fast_period": [8, 12]}, filter_names=[])
    ranked = sweep.rank(entries)
    assert list(ranked["win_rate"]) == sorted(ranked["win_rate"], reverse=True)


def test_rank_respects_min_trades_floor(candles):
    sweep = ParameterSweep(BacktestEngine())
    entries = sweep.run(candles, "MACD_CROSS", {"macd_fast_period": [8, 12]}, filter_names=[])
    ranked_strict = sweep.rank(entries, min_trades=10_000)
    assert ranked_strict.empty
