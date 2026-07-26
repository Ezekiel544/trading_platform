"""
Volatility Filter: rejects signals when volatility (ATR) is outside an
acceptable band -- too quiet (nothing will move) or too wild (unstable,
noisy, hard to manage risk).
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from strategy_engine import Signal

from filter_engine.base import Filter
from filter_engine.models import FilterOutcome, FilterResult


class VolatilityFilter(Filter):
    name = "VOLATILITY_FILTER"
    version = "1.0.0"
    description = "Rejects signals when ATR is outside an acceptable min/max band."

    default_params: dict[str, Any] = {
        "atr_period": 14,
        "min_atr": 0.0002,
        "max_atr": 0.0060,
        "pass_score": 70.0,
        "fail_score": 75.0,
        "pass_contribution": 3.0,
        "fail_contribution": -15.0,
    }
    min_history_required = 100

    @property
    def required_indicators(self) -> list[dict]:
        return [{"indicator": "ATR", "period": self.params["atr_period"]}]

    def evaluate(self, candles: pd.DataFrame, indicators: pd.DataFrame, signal: Signal) -> FilterResult:
        p = self.params
        atr = indicators[f"atr_{p['atr_period']}"].iloc[-1]

        too_quiet = atr < p["min_atr"]
        too_wild = atr > p["max_atr"]

        if too_quiet or too_wild:
            reason = "ATR below minimum threshold" if too_quiet else "ATR above maximum threshold"
            return FilterResult(
                filter_name=self.name, filter_version=self.version, outcome=FilterOutcome.FAIL,
                reason=reason, score=p["fail_score"], confidence_contribution=p["fail_contribution"],
                explanation=[f"ATR = {atr:.6f} (allowed range: {p['min_atr']}-{p['max_atr']})"],
            )

        return FilterResult(
            filter_name=self.name, filter_version=self.version, outcome=FilterOutcome.PASS,
            reason="ATR within acceptable range", score=p["pass_score"],
            confidence_contribution=p["pass_contribution"],
            explanation=[f"ATR = {atr:.6f} within {p['min_atr']}-{p['max_atr']}"],
        )
