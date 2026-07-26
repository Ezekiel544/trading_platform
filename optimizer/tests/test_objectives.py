"""Tests for objective functions."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from optimizer.objectives import win_rate_objective, profitability_objective, robust_score_objective


class _FakeResult:
    def __init__(self, outcomes, accepted=None, rejected=0):
        from datetime import datetime, timedelta, timezone
        start = datetime(2024, 1, 1, tzinfo=timezone.utc)
        self.trades_dataframe = pd.DataFrame({
            "entry_time": [start + timedelta(hours=i) for i in range(len(outcomes))],
            "outcome": outcomes, "confidence": [80.0] * len(outcomes),
            "hour": [9] * len(outcomes), "pair": ["EURUSD"] * len(outcomes),
            "market_session": ["LONDON"] * len(outcomes), "weekday": [0] * len(outcomes),
        })
        self.accepted_signals = accepted if accepted is not None else len(outcomes)
        self.rejected_signals = rejected


def test_win_rate_objective():
    result = _FakeResult(["WIN", "WIN", "LOSS"])
    assert win_rate_objective(result) == pytest.approx(2 / 3)


def test_profitability_objective():
    result = _FakeResult(["WIN", "WIN", "LOSS"])
    obj = profitability_objective(payout_pct=0.85)
    assert obj(result) == pytest.approx(2 * 0.85 - 1)


def test_robust_score_penalizes_loss_streaks():
    steady = _FakeResult(["WIN", "LOSS", "WIN", "LOSS"] * 10)  # 40 trades, alternating
    streaky = _FakeResult(["WIN"] * 20 + ["LOSS"] * 20)  # same win rate, one huge loss streak
    obj = robust_score_objective(min_trades=5, loss_streak_penalty=0.05)
    assert obj(steady) > obj(streaky)


def test_robust_score_penalizes_too_few_trades():
    few = _FakeResult(["WIN", "WIN"])
    many = _FakeResult(["WIN", "LOSS"] * 15)  # lower win rate but well above the floor
    obj = robust_score_objective(min_trades=20, loss_streak_penalty=0.0, low_trade_penalty=1.0)
    assert obj(few) < obj(many)


def test_robust_score_returns_sentinel_for_zero_trades():
    empty = _FakeResult([])
    obj = robust_score_objective()
    assert obj(empty) == -1.0
