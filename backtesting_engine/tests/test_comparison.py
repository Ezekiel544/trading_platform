"""Tests for MultiStrategyComparison: running several strategies on the
same dataset and ranking them."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backtesting_engine.comparison import MultiStrategyComparison
from backtesting_engine.engine import BacktestEngine

from .helpers import make_candles


@pytest.fixture
def candles():
    return make_candles(900, seed=9, trend=0.00001)


def test_run_produces_one_entry_per_config(candles):
    comp = MultiStrategyComparison(BacktestEngine())
    entries = comp.run(
        candles,
        {"Strategy A": {"strategy_name": "MACD_CROSS"}, "Strategy B": {"strategy_name": "TREND_FOLLOW"}},
        filter_names=[],
    )
    labels = {e.label for e in entries}
    assert labels == {"Strategy A", "Strategy B"}


def test_rank_sorts_descending_by_win_rate(candles):
    comp = MultiStrategyComparison(BacktestEngine())
    entries = comp.run(
        candles,
        {"Strategy A": {"strategy_name": "MACD_CROSS"}, "Strategy B": {"strategy_name": "TREND_FOLLOW"}},
        filter_names=[],
    )
    ranked = comp.rank(entries)
    win_rates = ranked["win_rate"].tolist()
    assert win_rates == sorted(win_rates, reverse=True)
    assert list(ranked["rank"]) == list(range(1, len(ranked) + 1))


def test_rank_includes_expected_columns(candles):
    comp = MultiStrategyComparison(BacktestEngine())
    entries = comp.run(candles, {"A": {"strategy_name": "MACD_CROSS"}}, filter_names=[])
    ranked = comp.rank(entries)
    for col in ("rank", "label", "strategy_name", "trades", "win_rate", "longest_win_streak", "longest_loss_streak"):
        assert col in ranked.columns


def test_same_strategy_different_params_are_distinct_entries(candles):
    comp = MultiStrategyComparison(BacktestEngine())
    entries = comp.run(
        candles,
        {
            "Fast MACD": {"strategy_name": "MACD_CROSS", "strategy_params": {"macd_fast_period": 5, "macd_slow_period": 15}},
            "Slow MACD": {"strategy_name": "MACD_CROSS", "strategy_params": {"macd_fast_period": 12, "macd_slow_period": 26}},
        },
        filter_names=[],
    )
    assert len(entries) == 2
    assert entries[0].result.run_id != entries[1].result.run_id
