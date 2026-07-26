"""
ATR Filter: a simple single-sided volatility gate -- rejects signals
when ATR is below a minimum threshold (not enough movement potential
for the trade to reasonably reach a target). Distinct from
VolatilityFilter, which enforces a two-sided band.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from strategy_engine import Signal

from filter_engine.base import Filter
from filter_engine.models import FilterOutcome, FilterResult


class ATRFilter(Filter):
    name = "ATR_FILTER"
    version = "1.0.0"
    description = "Rejects signals when ATR is below a minimum threshold."

    default_params: dict[str, Any] = {
        "atr_period": 14,
        "min_atr": 0.00025,
        "pass_score": 65.0,
        "fail_score": 70.0,
        "pass_contribution": 3.0,
        "fail_contribution": -10.0,
    }
    min_history_required = 100

    @property
    def required_indicators(self) -> list[dict]:
        return [{"indicator": "ATR", "period": self.params["atr_period"]}]

    def evaluate(self, candles: pd.DataFrame, indicators: pd.DataFrame, signal: Signal) -> FilterResult:
        p = self.params
        atr = indicators[f"atr_{p['atr_period']}"].iloc[-1]
        confirm = atr >= p["min_atr"]

        return FilterResult(
            filter_name=self.name, filter_version=self.version,
            outcome=FilterOutcome.PASS if confirm else FilterOutcome.FAIL,
            reason="ATR above threshold" if confirm else "ATR below threshold",
            score=p["pass_score"] if confirm else p["fail_score"],
            confidence_contribution=p["pass_contribution"] if confirm else p["fail_contribution"],
            explanation=[f"ATR = {atr:.6f}, threshold = {p['min_atr']}"],
        )
