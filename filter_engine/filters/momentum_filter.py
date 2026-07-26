"""
Momentum Filter: confirms raw price momentum agrees with the signal's
direction (positive momentum for BUY, negative for SELL).
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from strategy_engine import Signal, SignalDirection

from filter_engine.base import Filter
from filter_engine.models import FilterOutcome, FilterResult


class MomentumFilter(Filter):
    name = "MOMENTUM_FILTER"
    version = "1.0.0"
    description = "Confirms raw price momentum agrees with the signal direction."

    default_params: dict[str, Any] = {
        "period": 10,
        "pass_score": 60.0,
        "fail_score": 65.0,
        "pass_contribution": 4.0,
        "fail_contribution": -10.0,
    }
    min_history_required = 15

    @property
    def required_indicators(self) -> list[dict]:
        return [{"indicator": "MOMENTUM", "period": self.params["period"]}]

    def evaluate(self, candles: pd.DataFrame, indicators: pd.DataFrame, signal: Signal) -> FilterResult:
        p = self.params
        momentum = indicators[f"momentum_{p['period']}"].iloc[-1]

        if signal.direction == SignalDirection.BUY:
            confirmed = momentum > 0
        elif signal.direction == SignalDirection.SELL:
            confirmed = momentum < 0
        else:
            confirmed = True

        return FilterResult(
            filter_name=self.name, filter_version=self.version,
            outcome=FilterOutcome.PASS if confirmed else FilterOutcome.FAIL,
            reason="Momentum confirms signal direction" if confirmed else "Momentum contradicts signal direction",
            score=p["pass_score"] if confirmed else p["fail_score"],
            confidence_contribution=p["pass_contribution"] if confirmed else p["fail_contribution"],
            explanation=[f"Momentum({p['period']}) = {momentum:.6f}"],
        )
