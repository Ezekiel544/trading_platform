"""Tests for FilterIntelligenceEngine: real-outcome filter evaluation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analytics_engine.filter_intelligence import FilterIntelligenceEngine

from .helpers import make_trades_df


def test_recommends_keep_when_filter_improves_both_metrics():
    with_filter = make_trades_df(n=40, outcomes=["WIN"] * 30 + ["LOSS"] * 10)
    without_filter = make_trades_df(n=40, outcomes=["WIN"] * 20 + ["LOSS"] * 20)
    result = FilterIntelligenceEngine().evaluate(with_filter, without_filter)
    assert result["win_rate_improvement"] > 0
    assert result["profitability_improvement"] > 0
    assert "KEEP" in result["recommendation"]


def test_recommends_disable_when_filter_hurts_both_metrics():
    with_filter = make_trades_df(n=40, outcomes=["WIN"] * 10 + ["LOSS"] * 30)
    without_filter = make_trades_df(n=40, outcomes=["WIN"] * 30 + ["LOSS"] * 10)
    result = FilterIntelligenceEngine().evaluate(with_filter, without_filter)
    assert result["win_rate_improvement"] < 0
    assert "DISABLE" in result["recommendation"]


def test_flags_too_few_trades_for_reliable_conclusion():
    with_filter = make_trades_df(n=3, outcomes=["WIN", "WIN", "WIN"])
    without_filter = make_trades_df(n=100, outcomes=["WIN"] * 50 + ["LOSS"] * 50)
    result = FilterIntelligenceEngine().evaluate(with_filter, without_filter)
    assert "REVIEW" in result["recommendation"]


def test_losing_trades_reduced_is_computed():
    with_filter = make_trades_df(n=20, outcomes=["WIN"] * 15 + ["LOSS"] * 5)
    without_filter = make_trades_df(n=20, outcomes=["WIN"] * 10 + ["LOSS"] * 10)
    result = FilterIntelligenceEngine().evaluate(with_filter, without_filter)
    assert result["losing_trades_reduced"] == 5
