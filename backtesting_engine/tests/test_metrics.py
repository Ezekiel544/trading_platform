"""Tests for compute_metrics: win rate, streaks, profitability, and
per-hour/session/pair/weekday breakdowns -- using hand-built trade
DataFrames so the expected numbers are known exactly."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backtesting_engine.metrics import compute_metrics


def _trades_df(outcomes, hours=None, pairs=None, sessions=None, confidences=None):
    n = len(outcomes)
    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    return pd.DataFrame({
        "entry_time": [start + timedelta(hours=i) for i in range(n)],
        "outcome": outcomes,
        "confidence": confidences or [80.0] * n,
        "hour": hours or [9] * n,
        "pair": pairs or ["EURUSD"] * n,
        "market_session": sessions or ["LONDON"] * n,
        "weekday": [0] * n,
    })


def test_empty_trades_returns_zeroed_metrics():
    m = compute_metrics(pd.DataFrame())
    assert m.total_trades == 0
    assert m.win_rate == 0.0
    assert m.profitability(0.85) == 0.0


def test_win_rate_excludes_ties_from_denominator():
    df = _trades_df(["WIN", "WIN", "LOSS", "TIE"])
    m = compute_metrics(df)
    assert m.wins == 2
    assert m.losses == 1
    assert m.ties == 1
    assert m.win_rate == pytest.approx(2 / 3)


def test_win_loss_ratio():
    df = _trades_df(["WIN", "WIN", "WIN", "LOSS"])
    m = compute_metrics(df)
    assert m.win_loss_ratio == pytest.approx(3.0)


def test_win_loss_ratio_is_infinite_with_no_losses():
    df = _trades_df(["WIN", "WIN"])
    m = compute_metrics(df)
    assert m.win_loss_ratio == float("inf")


def test_longest_win_and_loss_streaks():
    df = _trades_df(["WIN", "WIN", "WIN", "LOSS", "WIN", "LOSS", "LOSS", "LOSS", "LOSS"])
    m = compute_metrics(df)
    assert m.longest_win_streak == 3
    assert m.longest_loss_streak == 4


def test_average_confidence():
    df = _trades_df(["WIN", "LOSS"], confidences=[70.0, 90.0])
    m = compute_metrics(df)
    assert m.average_confidence == pytest.approx(80.0)


def test_trades_per_and_win_rate_per_hour():
    df = _trades_df(["WIN", "LOSS", "WIN", "WIN"], hours=[9, 9, 14, 14])
    m = compute_metrics(df)
    assert m.trades_per_hour[9] == 2
    assert m.trades_per_hour[14] == 2
    assert m.win_rate_per_hour[9] == pytest.approx(0.5)
    assert m.win_rate_per_hour[14] == pytest.approx(1.0)


def test_trades_per_pair_and_session():
    df = _trades_df(
        ["WIN", "LOSS", "WIN"],
        pairs=["EURUSD", "EURUSD", "GBPUSD"],
        sessions=["LONDON", "LONDON", "NEW_YORK"],
    )
    m = compute_metrics(df)
    assert m.trades_per_pair["EURUSD"] == 2
    assert m.trades_per_pair["GBPUSD"] == 1
    assert m.trades_per_session["NEW_YORK"] == 1


def test_profitability_under_payout():
    df = _trades_df(["WIN", "WIN", "LOSS"])
    m = compute_metrics(df)
    assert m.profitability(0.85, stake=1.0) == pytest.approx(2 * 0.85 - 1)


def test_profitability_treats_tie_as_refund():
    df = _trades_df(["WIN", "TIE"])
    m = compute_metrics(df)
    assert m.profitability(0.85, stake=1.0) == pytest.approx(1 * 0.85)


def test_filter_rejection_counts_passed_through():
    df = _trades_df(["WIN"])
    m = compute_metrics(df, accepted_signals=10, rejected_signals=5, filter_rejection_counts={"ATR_FILTER": 3})
    assert m.accepted_signals == 10
    assert m.rejected_signals == 5
    assert m.filter_rejection_counts == {"ATR_FILTER": 3}


def test_trades_per_day_is_reasonable():
    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    df = pd.DataFrame({
        "entry_time": [start, start + timedelta(days=1), start + timedelta(days=2)],
        "outcome": ["WIN", "WIN", "LOSS"], "confidence": [80, 80, 80],
        "hour": [9, 9, 9], "pair": ["EURUSD"] * 3, "market_session": ["LONDON"] * 3, "weekday": [0, 1, 2],
    })
    m = compute_metrics(df)
    assert m.trades_per_day == pytest.approx(1.5, rel=0.1)
