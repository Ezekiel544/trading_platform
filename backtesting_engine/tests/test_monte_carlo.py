"""Tests for MonteCarloSimulator: bootstrap resampling, win-rate CI,
loss-streak distribution, and ruin probability."""

from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backtesting_engine.monte_carlo import MonteCarloSimulator


def _trades_df(outcomes):
    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    return pd.DataFrame({
        "entry_time": [start + timedelta(hours=i) for i in range(len(outcomes))],
        "outcome": outcomes,
    })


def test_empty_trades_returns_zeroed_report():
    report = MonteCarloSimulator().run(pd.DataFrame(columns=["outcome"]))
    assert report.n_trades == 0
    assert report.win_rate_mean == 0.0


def test_all_wins_gives_perfect_win_rate_and_no_ruin():
    df = _trades_df(["WIN"] * 50)
    report = MonteCarloSimulator(seed=1).run(df, n_simulations=200, payout_pct=0.85, ruin_threshold=-10)
    assert report.win_rate_mean == pytest.approx(1.0)
    assert report.probability_of_ruin == pytest.approx(0.0)


def test_all_losses_gives_zero_win_rate_and_certain_ruin():
    df = _trades_df(["LOSS"] * 50)
    report = MonteCarloSimulator(seed=1).run(df, n_simulations=200, payout_pct=0.85, ruin_threshold=-10, stake=1.0)
    assert report.win_rate_mean == pytest.approx(0.0)
    assert report.probability_of_ruin == pytest.approx(1.0)


def test_ties_are_excluded_from_resampling():
    df = _trades_df(["WIN", "WIN", "TIE", "TIE", "TIE"])
    report = MonteCarloSimulator(seed=1).run(df, n_simulations=100)
    assert report.n_trades == 2


def test_win_rate_ci_has_genuine_variance_for_mixed_outcomes():
    """Regression test for a real bug: permutation-only resampling
    (reordering without replacement) can never change the aggregate win
    rate, producing a degenerate (zero-width) confidence interval.
    Bootstrap resampling WITH replacement must show actual spread."""
    df = _trades_df(["WIN", "LOSS"] * 25)
    report = MonteCarloSimulator(seed=2).run(df, n_simulations=2000)
    assert report.win_rate_ci_high > report.win_rate_ci_low


def test_deterministic_with_fixed_seed():
    df = _trades_df(["WIN", "LOSS", "WIN", "WIN", "LOSS"] * 10)
    r1 = MonteCarloSimulator(seed=7).run(df, n_simulations=300)
    r2 = MonteCarloSimulator(seed=7).run(df, n_simulations=300)
    assert r1.win_rate_mean == r2.win_rate_mean
    assert r1.max_loss_streak_mean == r2.max_loss_streak_mean


def test_max_loss_streak_p95_gte_mean():
    df = _trades_df(["WIN", "LOSS"] * 30)
    report = MonteCarloSimulator(seed=3).run(df, n_simulations=500)
    assert report.max_loss_streak_p95 >= report.max_loss_streak_mean
