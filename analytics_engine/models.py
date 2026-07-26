"""
Core data models for the Analytics Engine -- the "brain" of the
platform. Every sub-intelligence (strategy, filter, parameter, pair,
session, hour, market regime) produces a plain dataclass here so
reports are structured, serializable, and consistent across the whole
module, not ad-hoc dicts with different shapes per analysis.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from typing import Any, Optional


class MarketRegime(str, Enum):
    TRENDING = "TRENDING"
    RANGING = "RANGING"
    BREAKOUT = "BREAKOUT"
    HIGH_VOLATILITY = "HIGH_VOLATILITY"
    LOW_VOLATILITY = "LOW_VOLATILITY"
    CHOPPY = "CHOPPY"
    CONSOLIDATION = "CONSOLIDATION"


class StrategyHealth(str, Enum):
    EXCELLENT = "EXCELLENT"
    GOOD = "GOOD"
    STABLE = "STABLE"
    WEAKENING = "WEAKENING"
    CRITICAL = "CRITICAL"


class PerformanceTrend(str, Enum):
    IMPROVING = "IMPROVING"
    STABLE = "STABLE"
    DECLINING = "DECLINING"


@dataclass
class DailyAnalyticsReport:
    date: str
    total_trades: int
    accepted_signals: int
    rejected_signals: int
    wins: int
    losses: int
    win_rate: float
    profitability: float
    longest_win_streak: int
    longest_loss_streak: int
    average_confidence: float
    average_trade_duration_minutes: float
    average_volatility: float
    average_trend_strength: float
    best_strategy: Optional[str]
    worst_strategy: Optional[str]
    best_pair: Optional[str]
    worst_pair: Optional[str]
    best_hour: Optional[int]
    worst_hour: Optional[int]
    best_session: Optional[str]
    worst_session: Optional[str]
    most_common_rejection_reason: Optional[str]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class StrategyIntelligenceReport:
    strategy_name: str
    lifetime_win_rate: float
    win_rate_30d: float
    win_rate_14d: float
    win_rate_7d: float
    win_rate_today: float
    average_confidence: float
    average_trades_per_day: float
    average_winning_streak: float
    average_losing_streak: float
    trend: PerformanceTrend
    stability_score: float
    robustness_score: float
    health: StrategyHealth
    flagged_for_deterioration: bool

    def to_dict(self) -> dict:
        d = asdict(self)
        d["trend"] = self.trend.value
        d["health"] = self.health.value
        return d


@dataclass
class RankingEntry:
    name: str
    composite_score: float
    components: dict[str, float]

    def to_dict(self) -> dict:
        return asdict(self)
