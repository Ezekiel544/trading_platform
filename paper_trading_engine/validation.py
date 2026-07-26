"""
Strategy Validation: continuously compares live paper-trading
performance against the historical backtest that qualified the
strategy in the first place. Drifting significantly from what the
backtest predicted is exactly the signal that a strategy stopped
working (regime change, overfit parameters, etc.) -- this is the
final gate before any future live-execution module would consider a
strategy trustworthy.

Reuses `backtesting_engine.compute_metrics` for both sides of the
comparison -- no separate metric computation is implemented here.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from backtesting_engine.metrics import compute_metrics

from .models import ValidationStatus


@dataclass
class ValidationReport:
    strategy_name: str
    backtest_win_rate: float
    paper_win_rate: float
    difference: float
    status: ValidationStatus
    paper_trade_count: int

    def to_dict(self) -> dict:
        d = self.__dict__.copy()
        d["status"] = self.status.value
        return d


class StrategyValidator:
    def __init__(self, warning_threshold: float = 0.05, critical_threshold: float = 0.12, min_paper_trades: int = 20):
        self.warning_threshold = warning_threshold
        self.critical_threshold = critical_threshold
        self.min_paper_trades = min_paper_trades

    def validate(self, strategy_name: str, backtest_trades: pd.DataFrame, paper_trades: pd.DataFrame) -> ValidationReport:
        paper_for_strategy = paper_trades[paper_trades["strategy_name"] == strategy_name] if not paper_trades.empty else paper_trades
        backtest_metrics = compute_metrics(backtest_trades)
        paper_metrics = compute_metrics(paper_for_strategy)

        if paper_metrics.total_trades < self.min_paper_trades:
            return ValidationReport(
                strategy_name=strategy_name, backtest_win_rate=backtest_metrics.win_rate,
                paper_win_rate=paper_metrics.win_rate, difference=0.0,
                status=ValidationStatus.INSUFFICIENT_DATA, paper_trade_count=paper_metrics.total_trades,
            )

        diff = backtest_metrics.win_rate - paper_metrics.win_rate
        if abs(diff) >= self.critical_threshold:
            status = ValidationStatus.DRIFT_CRITICAL
        elif abs(diff) >= self.warning_threshold:
            status = ValidationStatus.DRIFT_WARNING
        else:
            status = ValidationStatus.VALIDATED

        return ValidationReport(
            strategy_name=strategy_name, backtest_win_rate=backtest_metrics.win_rate,
            paper_win_rate=paper_metrics.win_rate, difference=diff, status=status,
            paper_trade_count=paper_metrics.total_trades,
        )
