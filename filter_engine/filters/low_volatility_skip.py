"""
Low Volatility Skip: rejects signals when current ATR is low RELATIVE
TO its own recent average -- a contracting-volatility regime where a
trade is less likely to reach target before an expiry, even if ATR in
absolute terms looks fine on another pair/timeframe.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from strategy_engine import Signal

from filter_engine.base import Filter
from filter_engine.models import FilterOutcome, FilterResult


class LowVolatilitySkip(Filter):
    name = "LOW_VOLATILITY_SKIP"
    version = "1.0.0"
    description = "Rejects signals when ATR has contracted well below its own recent average."

    default_params: dict[str, Any] = {
        "atr_period": 14,
        "lookback": 50,
        "min_ratio": 0.6,  # current ATR must be at least this fraction of its recent average
        "pass_score": 65.0,
        "fail_score": 75.0,
        "pass_contribution": 3.0,
        "fail_contribution": -12.0,
    }
    min_history_required = 130

    @property
    def required_indicators(self) -> list[dict]:
        return [{"indicator": "ATR", "period": self.params["atr_period"]}]

    def evaluate(self, candles: pd.DataFrame, indicators: pd.DataFrame, signal: Signal) -> FilterResult:
        p = self.params
        atr_col = f"atr_{p['atr_period']}"
        atr_series = indicators[atr_col].iloc[-p["lookback"]:]
        current_atr = atr_series.iloc[-1]
        avg_atr = atr_series.mean()
        ratio = current_atr / avg_atr if avg_atr else 1.0

        contracted = ratio < p["min_ratio"]

        return FilterResult(
            filter_name=self.name, filter_version=self.version,
            outcome=FilterOutcome.FAIL if contracted else FilterOutcome.PASS,
            reason="Volatility has contracted well below its recent average" if contracted else "Volatility is not unusually contracted",
            score=p["fail_score"] if contracted else p["pass_score"],
            confidence_contribution=p["fail_contribution"] if contracted else p["pass_contribution"],
            explanation=[f"Current/average ATR ratio = {ratio:.2f} (minimum {p['min_ratio']})"],
        )
