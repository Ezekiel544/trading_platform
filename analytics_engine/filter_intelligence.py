"""
Filter Intelligence: evaluates every filter using REAL trade outcomes
from completed backtests (the Filter Engine's own A/B testing could
only take a pluggable outcome_lookup because it has no outcomes of its
own -- the Backtesting Engine now supplies exactly that). Answers:
which filters improve win rate/profitability, which reject the most
losing trades, and which should be disabled.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd

from filter_engine import FilterAnalytics


class FilterIntelligenceEngine:
    def evaluate(
        self,
        trades_with_filter: pd.DataFrame,
        trades_without_filter: pd.DataFrame,
        filter_analytics: Optional[FilterAnalytics] = None,
        filter_name: Optional[str] = None,
    ) -> dict:
        """Compares two completed backtests of the SAME strategy/data --
        one run with a filter in the pipeline, one without -- and
        reports the filter's actual impact. This is the real-outcomes
        counterpart to filter_engine.ABTestRunner.compare_with_outcomes,
        which had to accept a synthetic outcome_lookup because it had
        no backtester to draw real results from."""
        from backtesting_engine.metrics import compute_metrics

        with_m = compute_metrics(trades_with_filter)
        without_m = compute_metrics(trades_without_filter)

        result = {
            "filter_name": filter_name,
            "win_rate_with": with_m.win_rate, "win_rate_without": without_m.win_rate,
            "win_rate_improvement": with_m.win_rate - without_m.win_rate,
            "profitability_with": with_m.profitability(0.85), "profitability_without": without_m.profitability(0.85),
            "profitability_improvement": with_m.profitability(0.85) - without_m.profitability(0.85),
            "trades_with": with_m.total_trades, "trades_without": without_m.total_trades,
            "losing_trades_reduced": without_m.losses - with_m.losses,
        }

        if filter_analytics is not None and filter_name is not None:
            stats = filter_analytics.all_stats()
            row = stats[stats["filter_name"] == filter_name]
            if not row.empty:
                result["pass_rate"] = float(row.iloc[0]["passed"] / (row.iloc[0]["passed"] + row.iloc[0]["rejected"]))
                result["reject_rate"] = 1.0 - result["pass_rate"]

        result["recommendation"] = self._recommend(result)
        return result

    @staticmethod
    def _recommend(result: dict) -> str:
        # Statistical reliability comes first: a tiny sample can look
        # great or terrible by pure chance, so it must not produce a
        # confident KEEP/DISABLE recommendation no matter how the
        # numbers happen to fall.
        if result["trades_with"] < max(5, result["trades_without"] * 0.1):
            return "REVIEW -- rejects too many trades to draw a reliable conclusion"
        if result["win_rate_improvement"] > 0.01 and result["profitability_improvement"] > 0:
            return "KEEP -- improves both win rate and profitability"
        if result["win_rate_improvement"] < -0.01 and result["profitability_improvement"] < 0:
            return "DISABLE -- hurts both win rate and profitability"
        return "REVIEW -- mixed or marginal impact"

    def daily_filter_ranking(self, filter_analytics: FilterAnalytics, date=None) -> pd.DataFrame:
        """Pass/reject counts and rates per filter for one day (or all
        time if `date` is None) -- the daily filter leaderboard."""
        stats = filter_analytics.daily_stats(date) if date is not None else filter_analytics.all_stats()
        return stats.sort_values("pass_rate").reset_index(drop=True)
