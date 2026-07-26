"""
Objective functions: turn a BacktestResult into a single scalar score
to maximize. Raw win rate is available, but it rewards a lucky 3-trade
100%-win-rate config over a robust 300-trade 65%-win-rate one -- the
composite `robust_score` is the recommended default for real
optimization runs.
"""

from __future__ import annotations

from typing import Callable

from backtesting_engine.engine import BacktestResult
from backtesting_engine.metrics import compute_metrics

Objective = Callable[[BacktestResult], float]


def win_rate_objective(result: BacktestResult) -> float:
    metrics = compute_metrics(result.trades_dataframe, result.accepted_signals, result.rejected_signals)
    return metrics.win_rate


def profitability_objective(payout_pct: float = 0.85, stake: float = 1.0) -> Objective:
    def objective(result: BacktestResult) -> float:
        metrics = compute_metrics(result.trades_dataframe, result.accepted_signals, result.rejected_signals)
        return metrics.profitability(payout_pct, stake)
    return objective


def robust_score_objective(
    min_trades: int = 20,
    loss_streak_penalty: float = 0.01,
    low_trade_penalty: float = 0.5,
) -> Objective:
    """win_rate, penalized for long loss streaks and for not clearing a
    minimum trade-count floor (statistical significance). Recommended
    default for real optimization runs -- pure win_rate is easy to game
    with a tiny, lucky sample."""

    def objective(result: BacktestResult) -> float:
        metrics = compute_metrics(result.trades_dataframe, result.accepted_signals, result.rejected_signals)
        if metrics.total_trades == 0:
            return -1.0
        score = metrics.win_rate - loss_streak_penalty * metrics.longest_loss_streak
        if metrics.total_trades < min_trades:
            score -= low_trade_penalty * (min_trades - metrics.total_trades) / min_trades
        return score

    return objective
