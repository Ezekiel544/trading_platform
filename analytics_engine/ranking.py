"""
Strategy Ranking Engine: ranks strategies using multiple weighted
factors instead of raw win rate alone -- a strategy with a slightly
lower win rate but much better consistency and robustness can (and
should) outrank one that just got lucky.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from .models import RankingEntry
from .strategy_intelligence import StrategyIntelligenceEngine


@dataclass
class RankingWeights:
    recent_performance: float = 0.25
    long_term_performance: float = 0.20
    consistency: float = 0.15
    drawdown: float = 0.15
    trade_frequency: float = 0.10
    confidence_accuracy: float = 0.05
    robustness: float = 0.10

    def normalized(self) -> dict[str, float]:
        total = sum(vars(self).values())
        return {k: v / total for k, v in vars(self).items()}


class StrategyRankingEngine:
    def __init__(self, weights: RankingWeights = None, intelligence_engine: StrategyIntelligenceEngine = None):
        self.weights = weights or RankingWeights()
        self.intelligence = intelligence_engine or StrategyIntelligenceEngine()

    def rank(self, trades_df: pd.DataFrame) -> list[RankingEntry]:
        if trades_df.empty:
            return []

        reports = self.intelligence.analyze_all(trades_df)
        w = self.weights.normalized()

        entries = []
        for name, report in reports.items():
            df = trades_df[trades_df["strategy_name"] == name]
            confidence_accuracy = self._confidence_accuracy(df)
            trade_frequency_score = min(1.0, report.average_trades_per_day / 5.0)  # normalize against a "5/day" reference

            components = {
                "recent_performance": report.win_rate_7d,
                "long_term_performance": report.lifetime_win_rate,
                "consistency": report.stability_score,
                "drawdown": max(0.0, 1.0 - report.average_losing_streak / 10.0),
                "trade_frequency": trade_frequency_score,
                "confidence_accuracy": confidence_accuracy,
                "robustness": report.robustness_score,
            }
            composite = sum(components[k] * w[k] for k in components)
            entries.append(RankingEntry(name=name, composite_score=round(composite, 4), components=components))

        return sorted(entries, key=lambda e: e.composite_score, reverse=True)

    @staticmethod
    def _confidence_accuracy(df: pd.DataFrame) -> float:
        """How well-calibrated is this strategy's confidence score?
        Compares average confidence on WINS vs LOSSES -- a strategy
        whose high-confidence signals actually win more should score
        higher than one whose confidence is uncorrelated with outcome."""
        decided = df[df["outcome"] != "TIE"]
        if len(decided) < 4 or decided["outcome"].nunique() < 2:
            return 0.5
        win_conf = decided[decided["outcome"] == "WIN"]["confidence"].mean()
        loss_conf = decided[decided["outcome"] == "LOSS"]["confidence"].mean()
        diff = (win_conf - loss_conf) / 100.0
        return float(max(0.0, min(1.0, 0.5 + diff)))

    def to_dataframe(self, entries: list[RankingEntry]) -> pd.DataFrame:
        rows = [{"rank": i + 1, "strategy_name": e.name, "composite_score": e.composite_score, **e.components}
                for i, e in enumerate(entries)]
        return pd.DataFrame(rows)
