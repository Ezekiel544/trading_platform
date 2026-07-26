"""
Optimization support: run one strategy across many parameter sets
(a grid search) and rank the results -- the piece that will later
connect directly to a dedicated Parameter Optimizer.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any, Optional

import pandas as pd

from .engine import BacktestEngine, BacktestResult
from .metrics import compute_metrics


@dataclass
class SweepEntry:
    params: dict[str, Any]
    result: BacktestResult


class ParameterSweep:
    def __init__(self, backtest_engine: Optional[BacktestEngine] = None):
        self.engine = backtest_engine or BacktestEngine()

    @staticmethod
    def grid(param_grid: dict[str, list[Any]]) -> list[dict[str, Any]]:
        """Turns {"rsi_period": [10, 14, 20], "atr_period": [10, 14]}
        into every combination of param values."""
        keys = list(param_grid.keys())
        combos = itertools.product(*param_grid.values())
        return [dict(zip(keys, combo)) for combo in combos]

    def run(
        self,
        candles: pd.DataFrame,
        strategy_name: str,
        param_grid: dict[str, list[Any]],
        filter_names: Optional[list[str]] = None,
        expiry_candles: int = 5,
        **shared_run_kwargs,
    ) -> list[SweepEntry]:
        entries = []
        for params in self.grid(param_grid):
            result = self.engine.run(
                candles, strategy_name, strategy_params=params,
                filter_names=filter_names, expiry_candles=expiry_candles,
                record_to_db=False, **shared_run_kwargs,
            )
            entries.append(SweepEntry(params=params, result=result))
        return entries

    @staticmethod
    def rank(entries: list[SweepEntry], min_trades: int = 1) -> pd.DataFrame:
        """Ranked by win rate, with a minimum trade-count floor so a
        3-trade 100%-win-rate fluke doesn't outrank a robust
        200-trade 65%-win-rate configuration."""
        rows = []
        for e in entries:
            metrics = compute_metrics(e.result.trades_dataframe, e.result.accepted_signals, e.result.rejected_signals)
            rows.append({
                "params": e.params, "trades": metrics.total_trades, "win_rate": metrics.win_rate,
                "longest_loss_streak": metrics.longest_loss_streak, "average_confidence": metrics.average_confidence,
            })
        df = pd.DataFrame(rows)
        df = df[df["trades"] >= min_trades].sort_values("win_rate", ascending=False).reset_index(drop=True)
        df.insert(0, "rank", range(1, len(df) + 1))
        return df
