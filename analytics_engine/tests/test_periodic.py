"""Tests for daily/weekly/monthly analytics reports."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analytics_engine.periodic import daily_analytics, weekly_analytics, monthly_analytics

from .helpers import make_trades_df


def test_daily_analytics_basic_fields():
    df = make_trades_df(n=6, outcomes=["WIN", "WIN", "LOSS", "WIN", "LOSS", "WIN"])
    target_date = df["entry_time"].iloc[0].date()
    report = daily_analytics(df, date=target_date, accepted_signals=10, rejected_signals=3)
    assert report.total_trades == 1  # one trade per day in this fixture
    assert report.accepted_signals == 10
    assert report.rejected_signals == 3
    assert report.profitability != 0 or report.total_trades == 0


def test_daily_analytics_empty_date_returns_zero_trades():
    df = make_trades_df(n=4)
    far_future = df["entry_time"].max().date().replace(year=2099)
    report = daily_analytics(df, date=far_future)
    assert report.total_trades == 0


def test_daily_analytics_most_common_rejection_reason():
    df = make_trades_df(n=2)
    reasons = pd.DataFrame({"reason": ["ATR too low", "ATR too low", "Wrong session"], "count": [5, 5, 2]})
    # duplicate rows collapse via sort -- simulate realistic aggregated counts instead
    reasons = pd.DataFrame({"reason": ["ATR too low", "Wrong session"], "count": [10, 2]})
    report = daily_analytics(df, date=df["entry_time"].iloc[0].date(), rejection_reasons=reasons)
    assert report.most_common_rejection_reason == "ATR too low"


def test_weekly_analytics_has_expected_fields():
    df = make_trades_df(n=14)
    rows = weekly_analytics(df)
    assert len(rows) >= 1
    for field in ("iso_year", "iso_week", "trades", "win_rate", "profitability",
                  "strategy_ranking", "pair_ranking", "session_ranking", "trend_vs_prior_week"):
        assert field in rows[0]


def test_weekly_analytics_empty_returns_empty_list():
    assert weekly_analytics(pd.DataFrame()) == []


def test_monthly_analytics_has_expected_fields():
    df = make_trades_df(n=40)
    rows = monthly_analytics(df)
    assert len(rows) >= 1
    for field in ("year_month", "trades", "win_rate", "profitability",
                  "strategy_ranking", "pair_ranking", "session_ranking",
                  "market_behavior_summary", "trend_vs_prior_month"):
        assert field in rows[0]


def test_monthly_analytics_includes_market_behavior_when_regime_present():
    df = make_trades_df(n=10)
    df["market_regime"] = ["TRENDING"] * 5 + ["RANGING"] * 5
    rows = monthly_analytics(df)
    assert rows[0]["market_behavior_summary"] is not None
    assert "TRENDING" in rows[0]["market_behavior_summary"]


def test_monthly_analytics_empty_returns_empty_list():
    assert monthly_analytics(pd.DataFrame()) == []
