"""
Consecutive Candle Filter: requires a minimum number of consecutive
candles closing in the signal's direction before accepting -- guards
against a single noisy candle triggering a signal with no real
follow-through yet.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from strategy_engine import Signal, SignalDirection

from filter_engine.base import Filter
from filter_engine.models import FilterOutcome, FilterResult


class ConsecutiveCandleFilter(Filter):
    name = "CONSECUTIVE_CANDLE_FILTER"
    version = "1.0.0"
    description = "Requires N consecutive candles closing in the signal's direction."

    default_params: dict[str, Any] = {
        "required_candles": 2,
        "pass_score": 55.0,
        "fail_score": 60.0,
        "pass_contribution": 2.0,
        "fail_contribution": -8.0,
    }
    min_history_required = 10

    def evaluate(self, candles: pd.DataFrame, indicators: pd.DataFrame, signal: Signal) -> FilterResult:
        p = self.params
        n = p["required_candles"]
        recent = candles.iloc[-n:]

        if signal.direction == SignalDirection.BUY:
            confirmed = (recent["close"] > recent["open"]).all()
        elif signal.direction == SignalDirection.SELL:
            confirmed = (recent["close"] < recent["open"]).all()
        else:
            confirmed = True

        return FilterResult(
            filter_name=self.name, filter_version=self.version,
            outcome=FilterOutcome.PASS if confirmed else FilterOutcome.FAIL,
            reason=f"{n} consecutive candles confirm direction" if confirmed else "Insufficient consecutive confirmation candles",
            score=p["pass_score"] if confirmed else p["fail_score"],
            confidence_contribution=p["pass_contribution"] if confirmed else p["fail_contribution"],
            explanation=[f"Last {n} candles required to close in signal direction: {'yes' if confirmed else 'no'}"],
        )
