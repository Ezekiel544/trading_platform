"""
Reversal Confirmation Filter: for reversal-style signals, requires RSI
to actually be turning back from its extreme (not still accelerating
toward it) -- extra confirmation that the reversal is real, not just a
strategy calling the top/bottom too early.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from strategy_engine import Signal, SignalDirection

from filter_engine.base import Filter
from filter_engine.models import FilterOutcome, FilterResult


class ReversalConfirmationFilter(Filter):
    name = "REVERSAL_CONFIRMATION_FILTER"
    version = "1.0.0"
    description = "Requires RSI momentum to be turning back from its extreme before confirming a reversal signal."

    default_params: dict[str, Any] = {
        "rsi_period": 14,
        "pass_score": 65.0,
        "fail_score": 70.0,
        "pass_contribution": 5.0,
        "fail_contribution": -12.0,
    }
    min_history_required = 75

    @property
    def required_indicators(self) -> list[dict]:
        return [{"indicator": "RSI", "period": self.params["rsi_period"]}]

    def evaluate(self, candles: pd.DataFrame, indicators: pd.DataFrame, signal: Signal) -> FilterResult:
        p = self.params
        rsi_col = f"rsi_{p['rsi_period']}"
        rsi_now = indicators[rsi_col].iloc[-1]
        rsi_prev = indicators[rsi_col].iloc[-2]

        if signal.direction == SignalDirection.SELL:
            turning = rsi_now < rsi_prev  # cooling off from an overbought extreme
        elif signal.direction == SignalDirection.BUY:
            turning = rsi_now > rsi_prev  # recovering from an oversold extreme
        else:
            turning = True

        return FilterResult(
            filter_name=self.name, filter_version=self.version,
            outcome=FilterOutcome.PASS if turning else FilterOutcome.FAIL,
            reason="RSI momentum confirms the turn" if turning else "RSI still accelerating, reversal not confirmed",
            score=p["pass_score"] if turning else p["fail_score"],
            confidence_contribution=p["pass_contribution"] if turning else p["fail_contribution"],
            explanation=[f"RSI now {rsi_now:.1f}, previous {rsi_prev:.1f}"],
        )
