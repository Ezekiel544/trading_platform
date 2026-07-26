"""
Multi-strategy comparison: runs several strategies (or the same
strategy with different configurations) on the SAME dataset and
produces a ranked leaderboard -- "Strategy A 74% / Strategy B 78% /
Strategy C 69%", automatically sorted.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import pandas as pd

from .engine import BacktestEngine, BacktestResult
from .metrics import compute_metrics


@dataclass
class ComparisonEntry:
    label: str
    strategy_name: str
    result: BacktestResult


class MultiStrategyComparison:
    def __init__(self, backtest_engine: Optional[BacktestEngine] = None):
        self.engine = backtest_engine or BacktestEngine()

    def run(
        self,
        candles: pd.DataFrame,
        configs: dict[str, dict[str, Any]],
        filter_names: Optional[list[str]] = None,
        expiry_candles: int = 5,
        **shared_run_kwargs,
    ) -> list[ComparisonEntry]:
        """
        `configs`: {label: {"strategy_name": ..., "strategy_params": {...}}}
        e.g. {"Strategy A": {"strategy_name": "MACD_CROSS"},
              "Strategy B": {"strategy_name": "TREND_FOLLOW", "strategy_params": {"adx_threshold": 15}}}
        """
        entries = []
        for label, config in configs.items():
            result = self.engine.run(
                candles, config["strategy_name"],
                strategy_params=config.get("strategy_params"),
                filter_names=config.get("filter_names", filter_names),
                filter_params=config.get("filter_params"),
                expiry_candles=config.get("expiry_candles", expiry_candles),
                record_to_db=False,
                **shared_run_kwargs,
            )
            entries.append(ComparisonEntry(label=label, strategy_name=config["strategy_name"], result=result))
        return entries

    @staticmethod
    def rank(entries: list[ComparisonEntry]) -> pd.DataFrame:
        rows = []
        for e in entries:
            metrics = compute_metrics(e.result.trades_dataframe, e.result.accepted_signals, e.result.rejected_signals)
            rows.append({
                "label": e.label, "strategy_name": e.strategy_name,
                "trades": metrics.total_trades, "win_rate": metrics.win_rate,
                "longest_win_streak": metrics.longest_win_streak,
                "longest_loss_streak": metrics.longest_loss_streak,
                "average_confidence": metrics.average_confidence,
            })
        df = pd.DataFrame(rows).sort_values("win_rate", ascending=False).reset_index(drop=True)
        df.insert(0, "rank", range(1, len(df) + 1))
        return df
