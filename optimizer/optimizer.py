"""
ParameterOptimizer: the entry point. Ties a search strategy (grid,
random, genetic) to the Backtesting Engine and an objective function,
runs within a fixed budget of backtests, and returns a ranked report.

This is what backtesting_engine.ParameterSweep's docstring promised
would "connect directly to a dedicated Parameter Optimizer" -- that
connection is this module. ParameterSweep still exists for simple,
small, exhaustive grid searches; this module adds smarter search over
larger/continuous spaces and pluggable objectives.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import pandas as pd

from backtesting_engine.engine import BacktestEngine

from .objectives import Objective, robust_score_objective
from .search_strategies import EvalResult, SearchStrategy, GridSearch
from .space import ParamSpace


@dataclass
class OptimizationReport:
    results: list[EvalResult]

    @property
    def best(self) -> Optional[EvalResult]:
        valid = [r for r in self.results if r.result is not None]
        if not valid:
            return None
        return max(valid, key=lambda r: r.score)

    def ranked(self) -> pd.DataFrame:
        from backtesting_engine.metrics import compute_metrics

        rows = []
        for r in sorted(self.results, key=lambda r: r.score, reverse=True):
            if r.result is None:
                rows.append({
                    "params": r.params, "score": r.score, "trades": 0,
                    "win_rate": None, "longest_loss_streak": None, "invalid_params": True,
                })
                continue
            metrics = compute_metrics(r.result.trades_dataframe, r.result.accepted_signals, r.result.rejected_signals)
            rows.append({
                "params": r.params, "score": r.score, "trades": metrics.total_trades,
                "win_rate": metrics.win_rate, "longest_loss_streak": metrics.longest_loss_streak,
                "invalid_params": False,
            })
        df = pd.DataFrame(rows)
        if not df.empty:
            df.insert(0, "rank", range(1, len(df) + 1))
        return df


class ParameterOptimizer:
    def __init__(self, backtest_engine: Optional[BacktestEngine] = None, objective: Optional[Objective] = None):
        self.engine = backtest_engine or BacktestEngine()
        self.objective = objective or robust_score_objective()

    def optimize(
        self,
        candles: pd.DataFrame,
        strategy_name: str,
        param_space: ParamSpace,
        search_strategy: Optional[SearchStrategy] = None,
        budget: int = 30,
        filter_names: Optional[list[str]] = None,
        expiry_candles: int = 5,
        **shared_run_kwargs,
    ) -> OptimizationReport:
        search_strategy = search_strategy or GridSearch()

        def evaluate(params: dict[str, Any]) -> EvalResult:
            try:
                result = self.engine.run(
                    candles, strategy_name, strategy_params=params,
                    filter_names=filter_names, expiry_candles=expiry_candles,
                    record_to_db=False, **shared_run_kwargs,
                )
                score = self.objective(result)
                return EvalResult(params=params, score=score, result=result)
            except (ValueError, KeyError) as e:
                # Some parameter combinations are structurally invalid
                # (e.g. MACD requires fast_period < slow_period, PSAR
                # requires step <= max_step) -- a search strategy
                # sampling the space freely can generate these. Score
                # them as the worst possible outcome and keep searching
                # rather than letting one bad combo crash the whole run.
                return EvalResult(params=params, score=float("-inf"), result=None)

        results = search_strategy.run(param_space, evaluate, budget)
        return OptimizationReport(results=results)
