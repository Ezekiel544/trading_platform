"""Tests for StrategyRankingEngine: multi-factor composite ranking."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analytics_engine.ranking import StrategyRankingEngine, RankingWeights

from .helpers import make_trades_df


def test_rank_orders_by_composite_score_descending():
    strong = make_trades_df(n=60, outcomes=["WIN"] * 45 + ["LOSS"] * 15, strategy_name="STRONG")
    weak = make_trades_df(n=60, outcomes=["WIN"] * 15 + ["LOSS"] * 45, strategy_name="WEAK")
    combined = pd.concat([strong, weak], ignore_index=True)

    ranker = StrategyRankingEngine()
    ranked = ranker.rank(combined)
    assert ranked[0].name == "STRONG"
    assert ranked[0].composite_score > ranked[1].composite_score


def test_weights_are_normalized():
    weights = RankingWeights(recent_performance=1, long_term_performance=1, consistency=1,
                              drawdown=1, trade_frequency=1, confidence_accuracy=1, robustness=1)
    normalized = weights.normalized()
    assert sum(normalized.values()) == pytest.approx(1.0)


def test_empty_trades_returns_empty_ranking():
    assert StrategyRankingEngine().rank(pd.DataFrame()) == []


def test_confidence_accuracy_rewards_calibrated_confidence():
    """A strategy whose wins have higher confidence than its losses
    should score better on confidence_accuracy than one with no such
    correlation."""
    n = 20
    rows = []
    from datetime import datetime, timedelta, timezone
    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    for i in range(n):
        outcome = "WIN" if i % 2 == 0 else "LOSS"
        confidence = 90.0 if outcome == "WIN" else 40.0  # well-calibrated
        rows.append({
            "trade_id": f"t{i}", "strategy_name": "CALIBRATED", "pair": "EURUSD",
            "entry_time": start + timedelta(days=i), "outcome": outcome, "confidence": confidence,
        })
    calibrated_df = pd.DataFrame(rows)

    score = StrategyRankingEngine._confidence_accuracy(calibrated_df)
    assert score > 0.5


def test_composite_components_sum_correctly():
    df = make_trades_df(n=30)
    ranker = StrategyRankingEngine()
    ranked = ranker.rank(df)
    entry = ranked[0]
    w = ranker.weights.normalized()
    expected = sum(entry.components[k] * w[k] for k in entry.components)
    assert entry.composite_score == pytest.approx(expected, abs=1e-3)


def test_to_dataframe_has_rank_column():
    df = make_trades_df(n=30)
    ranker = StrategyRankingEngine()
    ranked = ranker.rank(df)
    result = ranker.to_dataframe(ranked)
    assert list(result["rank"]) == list(range(1, len(result) + 1))
