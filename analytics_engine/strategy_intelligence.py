"""
Strategy Intelligence: continuously monitors every strategy's rolling
performance, classifies its health, and flags deterioration -- the
part of the "brain" that notices a strategy going stale before it
bleeds losses for weeks.

All scoring here is rule-based and explained in each docstring; nothing
is a black-box ML model. Thresholds are constructor parameters, not
hardcoded magic numbers, so they're tunable per deployment.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from .models import StrategyIntelligenceReport, StrategyHealth, PerformanceTrend


def _win_rate(df: pd.DataFrame) -> float:
    decided = df[df["outcome"] != "TIE"]
    if decided.empty:
        return 0.0
    return float((decided["outcome"] == "WIN").mean())


def _average_streak_length(outcomes: pd.Series, target: str) -> float:
    """Mean length of consecutive runs of `target` (e.g. average
    winning streak length, not the longest one)."""
    lengths = []
    current = 0
    for o in outcomes:
        if o == target:
            current += 1
        else:
            if current > 0:
                lengths.append(current)
            current = 0
    if current > 0:
        lengths.append(current)
    return float(np.mean(lengths)) if lengths else 0.0


@dataclass
class StrategyIntelligenceThresholds:
    excellent_win_rate: float = 0.65
    good_win_rate: float = 0.58
    stable_win_rate: float = 0.52
    weakening_win_rate: float = 0.45
    trend_margin: float = 0.05  # how much 7d win rate must differ from 30d to count as trending
    min_trades_for_confidence: int = 20


class StrategyIntelligenceEngine:
    def __init__(self, thresholds: Optional[StrategyIntelligenceThresholds] = None):
        self.thresholds = thresholds or StrategyIntelligenceThresholds()

    def analyze(self, trades_df: pd.DataFrame, strategy_name: str, as_of: Optional[pd.Timestamp] = None) -> StrategyIntelligenceReport:
        df = trades_df[trades_df["strategy_name"] == strategy_name].copy()
        df["entry_time"] = pd.to_datetime(df["entry_time"])
        df = df.sort_values("entry_time")

        as_of = pd.Timestamp(as_of) if as_of is not None else (df["entry_time"].max() if not df.empty else pd.Timestamp.now(tz="UTC"))

        def window(days: Optional[int]) -> pd.DataFrame:
            if days is None:
                return df
            cutoff = as_of - pd.Timedelta(days=days)
            return df[(df["entry_time"] > cutoff) & (df["entry_time"] <= as_of)]

        lifetime = df
        w30, w14, w7 = window(30), window(14), window(7)
        today = df[df["entry_time"].dt.date == as_of.date()]

        lifetime_wr = _win_rate(lifetime)
        wr30, wr14, wr7, wr_today = _win_rate(w30), _win_rate(w14), _win_rate(w7), _win_rate(today)

        avg_confidence = float(lifetime["confidence"].mean()) if not lifetime.empty else 0.0
        span_days = max((lifetime["entry_time"].max() - lifetime["entry_time"].min()).total_seconds() / 86400, 1e-9) if len(lifetime) > 1 else 1.0
        avg_trades_per_day = len(lifetime) / span_days if not lifetime.empty else 0.0

        avg_win_streak = _average_streak_length(lifetime["outcome"], "WIN") if not lifetime.empty else 0.0
        avg_loss_streak = _average_streak_length(lifetime["outcome"], "LOSS") if not lifetime.empty else 0.0

        trend = self._classify_trend(wr7, wr30)
        stability = self._stability_score(lifetime)
        robustness = self._robustness_score(lifetime, avg_loss_streak)
        health = self._classify_health(lifetime_wr, trend, stability, len(lifetime))
        flagged = health in (StrategyHealth.WEAKENING, StrategyHealth.CRITICAL) and trend == PerformanceTrend.DECLINING

        return StrategyIntelligenceReport(
            strategy_name=strategy_name, lifetime_win_rate=lifetime_wr,
            win_rate_30d=wr30, win_rate_14d=wr14, win_rate_7d=wr7, win_rate_today=wr_today,
            average_confidence=avg_confidence, average_trades_per_day=avg_trades_per_day,
            average_winning_streak=avg_win_streak, average_losing_streak=avg_loss_streak,
            trend=trend, stability_score=stability, robustness_score=robustness,
            health=health, flagged_for_deterioration=flagged,
        )

    def analyze_all(self, trades_df: pd.DataFrame, as_of: Optional[pd.Timestamp] = None) -> dict[str, StrategyIntelligenceReport]:
        names = trades_df["strategy_name"].unique() if not trades_df.empty else []
        return {name: self.analyze(trades_df, name, as_of) for name in names}

    # -- scoring ------------------------------------------------------------

    def _classify_trend(self, recent_wr: float, longer_wr: float) -> PerformanceTrend:
        diff = recent_wr - longer_wr
        if diff > self.thresholds.trend_margin:
            return PerformanceTrend.IMPROVING
        if diff < -self.thresholds.trend_margin:
            return PerformanceTrend.DECLINING
        return PerformanceTrend.STABLE

    def _stability_score(self, df: pd.DataFrame) -> float:
        """1.0 = win rate is nearly identical week over week; 0.0 =
        wildly inconsistent. Computed as 1 minus the (capped) standard
        deviation of weekly win rates."""
        if df.empty:
            return 0.0
        weekly = df.copy()
        weekly["iso_week"] = weekly["entry_time"].dt.isocalendar().week
        weekly_wr = weekly.groupby("iso_week").apply(_win_rate, include_groups=False)
        if len(weekly_wr) < 2:
            return 0.5  # not enough data to judge consistency either way
        std = float(weekly_wr.std())
        return float(max(0.0, 1.0 - min(std, 1.0) / 0.5))  # std of 0.5+ maps to 0 stability

    def _robustness_score(self, df: pd.DataFrame, avg_loss_streak: float) -> float:
        """Rewards enough trades to trust the numbers and a manageable
        average losing streak; penalizes both a thin sample and deep
        drawdowns."""
        if df.empty:
            return 0.0
        sample_factor = min(1.0, len(df) / self.thresholds.min_trades_for_confidence)
        drawdown_factor = max(0.0, 1.0 - avg_loss_streak / 10.0)
        return round(sample_factor * drawdown_factor, 4)

    def _classify_health(self, lifetime_wr: float, trend: PerformanceTrend, stability: float, n_trades: int) -> StrategyHealth:
        """Order matters: a strategy performing well overall isn't
        WEAKENING just because a single recent trade nudged its 7-day
        window below its 30-day window by a hair over the trend
        margin -- WEAKENING/CRITICAL require the win rate itself to
        actually be mediocre-or-worse while declining, not just any
        declining trend regardless of how strong the strategy still is."""
        t = self.thresholds
        if n_trades < 5:
            return StrategyHealth.STABLE  # not enough data to judge either way
        if lifetime_wr >= t.excellent_win_rate and trend != PerformanceTrend.DECLINING:
            return StrategyHealth.EXCELLENT
        if lifetime_wr >= t.good_win_rate and trend != PerformanceTrend.DECLINING:
            return StrategyHealth.GOOD
        if trend == PerformanceTrend.DECLINING and lifetime_wr < t.weakening_win_rate:
            return StrategyHealth.CRITICAL
        if trend == PerformanceTrend.DECLINING and lifetime_wr < t.good_win_rate:
            return StrategyHealth.WEAKENING
        if lifetime_wr < t.stable_win_rate:
            return StrategyHealth.WEAKENING
        return StrategyHealth.STABLE
