"""Tests for StrategyIntelligenceEngine: rolling win rates, trend,
health classification, and deterioration flagging."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analytics_engine.strategy_intelligence import StrategyIntelligenceEngine
from analytics_engine.models import StrategyHealth, PerformanceTrend

from .helpers import make_trades_df


def test_lifetime_win_rate_matches_simple_calculation():
    df = make_trades_df(n=10, outcomes=["WIN"] * 7 + ["LOSS"] * 3)
    engine = StrategyIntelligenceEngine()
    report = engine.analyze(df, "MACD_CROSS")
    assert report.lifetime_win_rate == pytest.approx(0.7)


def test_excellent_health_for_high_stable_win_rate():
    # Losses evenly spaced (1 every 15 trades) so no trailing window
    # sees a disproportionate share of them -- an overall strong,
    # consistent track record.
    outcomes = ["LOSS" if i % 15 == 7 else "WIN" for i in range(90)]
    df = make_trades_df(n=90, outcomes=outcomes)
    engine = StrategyIntelligenceEngine()
    report = engine.analyze(df, "MACD_CROSS")
    assert report.lifetime_win_rate > 0.85
    assert report.health in (StrategyHealth.EXCELLENT, StrategyHealth.GOOD, StrategyHealth.STABLE)
    assert report.flagged_for_deterioration is False


def test_critical_health_for_declining_low_win_rate():
    # Precisely constructed so the trailing 7-day window is strictly
    # worse than the trailing 30-day window, which is itself worse than
    # the earliest trades -- an unambiguous, ongoing decline, with a
    # lifetime win rate low enough to cross the CRITICAL threshold.
    outcomes = (
        ["WIN"] * 12 + ["LOSS"] * 18       # days 0-29 (outside both trailing windows)
        + ["WIN"] * 9 + ["LOSS"] * 14        # days 30-52 (inside the 30d window only)
        + ["LOSS"] * 7                         # days 53-59 (inside the 7d window)
    )
    df = make_trades_df(n=60, outcomes=outcomes)
    engine = StrategyIntelligenceEngine()
    report = engine.analyze(df, "MACD_CROSS")
    assert report.win_rate_7d == 0.0
    assert report.win_rate_30d == pytest.approx(9 / 30)
    assert report.trend == PerformanceTrend.DECLINING
    assert report.health == StrategyHealth.CRITICAL
    assert report.flagged_for_deterioration is True


def test_improving_trend_detected():
    outcomes = (
        ["LOSS"] * 18 + ["WIN"] * 12
        + ["LOSS"] * 14 + ["WIN"] * 9
        + ["WIN"] * 7
    )
    df = make_trades_df(n=60, outcomes=outcomes)
    engine = StrategyIntelligenceEngine()
    report = engine.analyze(df, "MACD_CROSS")
    assert report.win_rate_7d == 1.0
    assert report.trend == PerformanceTrend.IMPROVING
    assert report.flagged_for_deterioration is False


def test_analyze_all_covers_every_strategy_present():
    a = make_trades_df(n=10, strategy_name="MACD_CROSS")
    b = make_trades_df(n=10, strategy_name="TREND_FOLLOW")
    import pandas as pd
    combined = pd.concat([a, b], ignore_index=True)
    engine = StrategyIntelligenceEngine()
    reports = engine.analyze_all(combined)
    assert set(reports.keys()) == {"MACD_CROSS", "TREND_FOLLOW"}


def test_stability_score_in_valid_range():
    df = make_trades_df(n=60)
    engine = StrategyIntelligenceEngine()
    report = engine.analyze(df, "MACD_CROSS")
    assert 0.0 <= report.stability_score <= 1.0
    assert 0.0 <= report.robustness_score <= 1.0


def test_insufficient_trades_defaults_to_stable_health():
    df = make_trades_df(n=2, outcomes=["LOSS", "LOSS"])
    engine = StrategyIntelligenceEngine()
    report = engine.analyze(df, "MACD_CROSS")
    assert report.health == StrategyHealth.STABLE  # too little data to call it CRITICAL
