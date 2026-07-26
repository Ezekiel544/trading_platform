"""
Performance metrics: every number the spec calls out, computed from a
DataFrame of trades (or a BacktestResult). Pure functions over trade
data -- no dependency on how the trades were produced, so the same
metrics work for a live BacktestResult, a database query, or a
Monte-Carlo-resampled trade order.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd


@dataclass
class PerformanceMetrics:
    total_trades: int
    wins: int
    losses: int
    ties: int
    win_rate: float  # wins / (wins + losses), ties excluded from the denominator
    win_loss_ratio: float  # wins / losses (inf if losses == 0)
    longest_win_streak: int
    longest_loss_streak: int
    average_confidence: float
    trades_per_day: float
    accepted_signals: int
    rejected_signals: int
    filter_rejection_counts: dict[str, int]
    trades_per_hour: dict[int, int]
    trades_per_pair: dict[str, int]
    trades_per_session: dict[str, int]
    trades_per_weekday: dict[int, int]
    win_rate_per_hour: dict[int, float]
    win_rate_per_session: dict[str, float]
    win_rate_per_pair: dict[str, float]

    def profitability(self, payout_pct: float, stake: float = 1.0) -> float:
        """Net P&L across all trades under a given broker payout
        percentage. TIE assumes a refund (net 0)."""
        return self.wins * stake * payout_pct - self.losses * stake

    def to_dict(self) -> dict:
        return {
            "total_trades": self.total_trades, "wins": self.wins, "losses": self.losses,
            "ties": self.ties, "win_rate": self.win_rate, "win_loss_ratio": self.win_loss_ratio,
            "longest_win_streak": self.longest_win_streak, "longest_loss_streak": self.longest_loss_streak,
            "average_confidence": self.average_confidence, "trades_per_day": self.trades_per_day,
            "accepted_signals": self.accepted_signals, "rejected_signals": self.rejected_signals,
            "filter_rejection_counts": self.filter_rejection_counts,
            "trades_per_hour": self.trades_per_hour, "trades_per_pair": self.trades_per_pair,
            "trades_per_session": self.trades_per_session, "trades_per_weekday": self.trades_per_weekday,
            "win_rate_per_hour": self.win_rate_per_hour, "win_rate_per_session": self.win_rate_per_session,
            "win_rate_per_pair": self.win_rate_per_pair,
        }


def _longest_streak(outcomes: pd.Series, target: str) -> int:
    longest = current = 0
    for o in outcomes:
        if o == target:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def _win_rate_by(df: pd.DataFrame, group_col: str) -> dict:
    decided = df[df["outcome"] != "TIE"]
    if decided.empty:
        return {}
    rates = decided.groupby(group_col)["outcome"].apply(lambda s: (s == "WIN").mean())
    return rates.to_dict()


def compute_metrics(
    trades_df: pd.DataFrame,
    accepted_signals: int = 0,
    rejected_signals: int = 0,
    filter_rejection_counts: Optional[dict[str, int]] = None,
) -> PerformanceMetrics:
    """`trades_df` must have the same columns as
    `BacktestResult.trades_dataframe` / `ResultsDatabase.trades_dataframe`,
    sorted ascending by `entry_time` (streaks depend on order)."""
    filter_rejection_counts = filter_rejection_counts or {}

    if trades_df.empty:
        return PerformanceMetrics(
            total_trades=0, wins=0, losses=0, ties=0, win_rate=0.0, win_loss_ratio=0.0,
            longest_win_streak=0, longest_loss_streak=0, average_confidence=0.0, trades_per_day=0.0,
            accepted_signals=accepted_signals, rejected_signals=rejected_signals,
            filter_rejection_counts=filter_rejection_counts,
            trades_per_hour={}, trades_per_pair={}, trades_per_session={}, trades_per_weekday={},
            win_rate_per_hour={}, win_rate_per_session={}, win_rate_per_pair={},
        )

    df = trades_df.sort_values("entry_time").reset_index(drop=True)
    outcomes = df["outcome"]

    wins = int((outcomes == "WIN").sum())
    losses = int((outcomes == "LOSS").sum())
    ties = int((outcomes == "TIE").sum())
    decided = wins + losses
    win_rate = wins / decided if decided else 0.0
    win_loss_ratio = (wins / losses) if losses else float("inf")

    span_days = max((df["entry_time"].max() - df["entry_time"].min()).total_seconds() / 86400, 1e-9)
    trades_per_day = len(df) / span_days

    return PerformanceMetrics(
        total_trades=len(df), wins=wins, losses=losses, ties=ties,
        win_rate=win_rate, win_loss_ratio=win_loss_ratio,
        longest_win_streak=_longest_streak(outcomes, "WIN"),
        longest_loss_streak=_longest_streak(outcomes, "LOSS"),
        average_confidence=float(df["confidence"].mean()),
        trades_per_day=trades_per_day,
        accepted_signals=accepted_signals, rejected_signals=rejected_signals,
        filter_rejection_counts=filter_rejection_counts,
        trades_per_hour=df["hour"].value_counts().to_dict(),
        trades_per_pair=df["pair"].value_counts().to_dict(),
        trades_per_session=df["market_session"].value_counts().to_dict(),
        trades_per_weekday=df["weekday"].value_counts().to_dict(),
        win_rate_per_hour=_win_rate_by(df, "hour"),
        win_rate_per_session=_win_rate_by(df, "market_session"),
        win_rate_per_pair=_win_rate_by(df, "pair"),
    )
