"""Integration tests for ParameterOptimizer against the real
BacktestEngine -- fewer, larger tests since each involves real backtests."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from optimizer import ParameterOptimizer, GridSearch, RandomSearch, robust_score_objective, win_rate_objective
from backtesting_engine.engine import BacktestEngine

from .helpers import make_candles


@pytest.fixture(scope="module")
def candles():
    return make_candles(600, seed=6, trend=0.00001)


def test_grid_optimize_end_to_end(candles):
    opt = ParameterOptimizer(BacktestEngine(), objective=win_rate_objective)
    report = opt.optimize(
        candles, "MACD_CROSS", {"macd_fast_period": [8, 12]}, search_strategy=GridSearch(),
        budget=10, filter_names=[],
    )
    assert len(report.results) == 2
    assert report.best is not None
    ranked = report.ranked()
    assert list(ranked["rank"]) == [1, 2]


def test_random_optimize_end_to_end(candles):
    opt = ParameterOptimizer(BacktestEngine(), objective=robust_score_objective(min_trades=3))
    report = opt.optimize(
        candles, "MACD_CROSS",
        {"macd_fast_period": range(6, 16, 2), "macd_slow_period": range(20, 28, 2)},
        search_strategy=RandomSearch(seed=2), budget=6, filter_names=[],
    )
    assert len(report.results) == 6
    assert report.best is not None
    assert report.best.result is not None


def test_invalid_param_combos_are_scored_worst_not_crashed(candles):
    """MACD requires fast_period < slow_period -- a space that
    overlaps both ranges WILL generate invalid combos; the optimizer
    must not crash, and invalid combos must rank last."""
    opt = ParameterOptimizer(BacktestEngine(), objective=robust_score_objective(min_trades=2))
    space = {"macd_fast_period": range(15, 30, 3), "macd_slow_period": range(10, 25, 3)}
    report = opt.optimize(
        candles, "MACD_CROSS", space, search_strategy=RandomSearch(seed=3), budget=10, filter_names=[],
    )
    assert len(report.results) == 10
    invalid = [r for r in report.results if r.result is None]
    assert len(invalid) > 0, "test fixture assumption broke: expected some invalid fast>=slow combos"
    ranked = report.ranked()
    # every invalid row must be strictly below every valid row in the ranking
    valid_ranks = ranked[~ranked["invalid_params"]]["rank"]
    invalid_ranks = ranked[ranked["invalid_params"]]["rank"]
    if len(valid_ranks) and len(invalid_ranks):
        assert valid_ranks.max() < invalid_ranks.min()


def test_best_excludes_invalid_combos(candles):
    opt = ParameterOptimizer(BacktestEngine(), objective=robust_score_objective(min_trades=2))
    space = {"macd_fast_period": range(15, 30, 3), "macd_slow_period": range(10, 25, 3)}
    report = opt.optimize(
        candles, "MACD_CROSS", space, search_strategy=RandomSearch(seed=3), budget=10, filter_names=[],
    )
    assert report.best.result is not None
    assert report.best.score != float("-inf")


def test_optimizer_applies_filters(candles):
    opt = ParameterOptimizer(BacktestEngine(), objective=win_rate_objective)
    with_filter = opt.optimize(
        candles, "MACD_CROSS", {"macd_fast_period": [12]}, search_strategy=GridSearch(),
        budget=1, filter_names=["ATR_FILTER"],
    )
    without_filter = opt.optimize(
        candles, "MACD_CROSS", {"macd_fast_period": [12]}, search_strategy=GridSearch(),
        budget=1, filter_names=[],
    )
    # filtered run's trade count should never exceed the unfiltered one
    assert with_filter.results[0].result.trades_dataframe.shape[0] <= without_filter.results[0].result.trades_dataframe.shape[0]
