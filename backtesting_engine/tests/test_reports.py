"""Tests for daily/weekly/monthly report generation."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backtesting_engine.reports import daily_report, weekly_report, monthly_report


def _trades_df():
    start = datetime(2024, 1, 1, 9, tzinfo=timezone.utc)
    rows = []
    outcomes = ["WIN", "WIN", "LOSS", "WIN", "LOSS", "LOSS", "WIN", "WIN"]
    pairs = ["EURUSD", "GBPUSD"] * 4
    hours = [9, 14, 9, 14, 9, 14, 9, 14]
    for i, (o, p, h) in enumerate(zip(outcomes, pairs, hours)):
        entry = start + timedelta(days=i, hours=(h - 9))
        rows.append({
            "entry_time": entry, "outcome": o, "confidence": 80.0, "hour": h,
            "pair": p, "market_session": "LONDON" if h == 9 else "NEW_YORK",
            "weekday": entry.weekday(), "strategy_name": "MACD_CROSS",
        })
    return pd.DataFrame(rows)


def test_daily_report_empty_returns_zero_trades():
    r = daily_report(pd.DataFrame())
    assert r["trades"] == 0


def test_daily_report_all_days_groups_by_date():
    df = _trades_df()
    r = daily_report(df)
    assert "daily_reports" in r
    assert len(r["daily_reports"]) == 8


def test_daily_report_single_date():
    df = _trades_df()
    target_date = df["entry_time"].iloc[0].date()
    r = daily_report(df, date=target_date)
    assert r["trades"] == 1
    assert "win_rate" in r
    assert "best_hour" in r and "worst_hour" in r
    assert "best_pair" in r and "worst_pair" in r
    assert "longest_win_streak" in r and "longest_loss_streak" in r


def test_daily_report_missing_date_returns_zero():
    df = _trades_df()
    far_future = df["entry_time"].max().date() + timedelta(days=365)
    r = daily_report(df, date=far_future)
    assert r["trades"] == 0


def test_weekly_report_has_expected_fields():
    df = _trades_df()
    rows = weekly_report(df)
    assert len(rows) >= 1
    row = rows[0]
    for field in ("iso_year", "iso_week", "trades", "win_rate", "best_pair", "best_session", "best_strategy"):
        assert field in row


def test_weekly_report_empty_returns_empty_list():
    assert weekly_report(pd.DataFrame()) == []


def test_monthly_report_has_rankings_and_trend():
    df = _trades_df()
    rows = monthly_report(df)
    assert len(rows) >= 1
    row = rows[0]
    assert "pair_ranking" in row and isinstance(row["pair_ranking"], list)
    assert "session_ranking" in row
    assert "trend_vs_prior_month" in row


def test_monthly_report_first_month_has_no_trend():
    df = _trades_df()
    rows = monthly_report(df)
    assert rows[0]["trend_vs_prior_month"] is None


def test_monthly_report_empty_returns_empty_list():
    assert monthly_report(pd.DataFrame()) == []
