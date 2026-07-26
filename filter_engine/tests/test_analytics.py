"""Tests for FilterAnalytics: decision recording and stats reporting."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from filter_engine import FilterAnalytics, FilterOutcome
from filter_engine.models import FilterResult

from .helpers import make_candles, make_signal


def _result(name, outcome, reason="reason", ts=None):
    return FilterResult(
        filter_name=name, filter_version="1.0.0", outcome=outcome, reason=reason,
        score=80.0, confidence_contribution=5.0 if outcome == FilterOutcome.PASS else -10.0,
        explanation=[reason],
        timestamp=ts or datetime.now(timezone.utc),
    )


def test_record_and_to_dataframe():
    analytics = FilterAnalytics()
    candles = make_candles(50)
    signal = make_signal(candles)
    analytics.record(signal, _result("TREND_FILTER", FilterOutcome.PASS))
    analytics.record(signal, _result("ATR_FILTER", FilterOutcome.FAIL))

    df = analytics.to_dataframe()
    assert len(df) == 2
    assert set(df["filter_name"]) == {"TREND_FILTER", "ATR_FILTER"}


def test_all_stats_counts_pass_and_reject():
    analytics = FilterAnalytics()
    candles = make_candles(50)
    signal = make_signal(candles)
    for _ in range(3):
        analytics.record(signal, _result("TREND_FILTER", FilterOutcome.PASS))
    analytics.record(signal, _result("TREND_FILTER", FilterOutcome.FAIL))

    stats = analytics.all_stats()
    row = stats[stats["filter_name"] == "TREND_FILTER"].iloc[0]
    assert row["passed"] == 3
    assert row["rejected"] == 1
    assert row["pass_rate"] == 0.75


def test_daily_stats_filters_by_signal_timestamp_date():
    analytics = FilterAnalytics()
    candles = make_candles(50)

    today_signal = make_signal(candles)
    yesterday_signal = make_signal(candles)
    object.__setattr__(yesterday_signal, "timestamp", today_signal.timestamp - timedelta(days=1))

    analytics.record(today_signal, _result("TREND_FILTER", FilterOutcome.PASS, ts=today_signal.timestamp))
    analytics.record(yesterday_signal, _result("TREND_FILTER", FilterOutcome.FAIL, ts=yesterday_signal.timestamp))

    stats_today = analytics.daily_stats(date=today_signal.timestamp)
    row = stats_today[stats_today["filter_name"] == "TREND_FILTER"].iloc[0]
    assert row["passed"] == 1
    assert row["rejected"] == 0


def test_empty_analytics_returns_empty_frames():
    analytics = FilterAnalytics()
    assert analytics.all_stats().empty
    assert analytics.daily_stats().empty
    assert analytics.to_dataframe().empty


def test_rejection_reasons_breakdown():
    analytics = FilterAnalytics()
    candles = make_candles(50)
    signal = make_signal(candles)
    analytics.record(signal, _result("ATR_FILTER", FilterOutcome.FAIL, reason="ATR too low"))
    analytics.record(signal, _result("ATR_FILTER", FilterOutcome.FAIL, reason="ATR too low"))
    analytics.record(signal, _result("ATR_FILTER", FilterOutcome.FAIL, reason="ATR too high"))
    analytics.record(signal, _result("ATR_FILTER", FilterOutcome.PASS, reason="ATR fine"))

    breakdown = analytics.rejection_reasons("ATR_FILTER")
    low = breakdown[breakdown["reason"] == "ATR too low"].iloc[0]
    assert low["count"] == 2


def test_clear_resets_records():
    analytics = FilterAnalytics()
    candles = make_candles(50)
    signal = make_signal(candles)
    analytics.record(signal, _result("TREND_FILTER", FilterOutcome.PASS))
    analytics.clear()
    assert analytics.to_dataframe().empty
