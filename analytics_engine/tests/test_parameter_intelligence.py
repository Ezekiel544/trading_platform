"""Tests for ParameterIntelligenceEngine: per-parameter leaderboards
from an optimization sweep's ranked results."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analytics_engine.parameter_intelligence import ParameterIntelligenceEngine


def _ranked_df():
    rows = [
        {"rank": 1, "params": {"rsi_period": 14, "atr_period": 10}, "score": 0.70, "trades": 50, "win_rate": 0.70},
        {"rank": 2, "params": {"rsi_period": 14, "atr_period": 14}, "score": 0.65, "trades": 60, "win_rate": 0.65},
        {"rank": 3, "params": {"rsi_period": 21, "atr_period": 10}, "score": 0.55, "trades": 40, "win_rate": 0.55},
        {"rank": 4, "params": {"rsi_period": 21, "atr_period": 14}, "score": 0.50, "trades": 45, "win_rate": 0.50},
    ]
    return pd.DataFrame(rows)


def test_analyze_produces_a_leaderboard_per_param_name():
    engine = ParameterIntelligenceEngine()
    boards = engine.analyze(_ranked_df())
    assert set(boards.keys()) == {"rsi_period", "atr_period"}


def test_best_value_identifies_higher_scoring_param():
    engine = ParameterIntelligenceEngine()
    boards = engine.analyze(_ranked_df())
    assert engine.best_value(boards, "rsi_period") == 14  # rsi=14 combos average higher score than rsi=21
    assert engine.best_value(boards, "atr_period") == 10


def test_consistently_outperforming_range_returns_top_n():
    engine = ParameterIntelligenceEngine()
    boards = engine.analyze(_ranked_df())
    top = engine.consistently_outperforming_range(boards, "rsi_period", top_n=2)
    assert top == [14, 21]


def test_empty_ranked_returns_no_leaderboards():
    engine = ParameterIntelligenceEngine()
    assert engine.analyze(pd.DataFrame(columns=["params", "score", "trades", "win_rate"])) == {}


def test_min_trades_filter_excludes_low_sample_combos():
    engine = ParameterIntelligenceEngine()
    boards = engine.analyze(_ranked_df(), min_trades=45)
    # only combos with trades>=45 survive: rank1(50), rank2(60), rank4(45) -- rank3(40) dropped
    all_rsi_values = boards["rsi_period"]["rsi_period"].tolist()
    assert set(all_rsi_values) == {14, 21}
