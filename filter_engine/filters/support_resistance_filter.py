"""
Support & Resistance Filter: rejects a signal if it's entering right
into a nearby opposing level -- a BUY with resistance immediately
overhead, or a SELL with support immediately below, leaves little room
for the trade to work before hitting a wall.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from strategy_engine import Signal, SignalDirection

from filter_engine.base import Filter
from filter_engine.models import FilterOutcome, FilterResult


class SupportResistanceFilter(Filter):
    name = "SUPPORT_RESISTANCE_FILTER"
    version = "1.0.0"
    description = "Rejects signals with too little room before a nearby opposing support/resistance level."

    default_params: dict[str, Any] = {
        "sr_period": 50,
        "min_room_pct": 0.0015,
        "pass_score": 65.0,
        "fail_score": 72.0,
        "pass_contribution": 4.0,
        "fail_contribution": -15.0,
    }
    min_history_required = 55

    @property
    def required_indicators(self) -> list[dict]:
        return [{"indicator": "DONCHIAN", "period": self.params["sr_period"]}]

    def evaluate(self, candles: pd.DataFrame, indicators: pd.DataFrame, signal: Signal) -> FilterResult:
        p = self.params
        upper = indicators[f"donchian_upper_{p['sr_period']}"].iloc[-1]
        lower = indicators[f"donchian_lower_{p['sr_period']}"].iloc[-1]
        close = candles["close"].iloc[-1]

        if signal.direction == SignalDirection.BUY:
            room_pct = (upper - close) / close
        elif signal.direction == SignalDirection.SELL:
            room_pct = (close - lower) / close
        else:
            room_pct = float("inf")

        enough_room = room_pct >= p["min_room_pct"]

        return FilterResult(
            filter_name=self.name, filter_version=self.version,
            outcome=FilterOutcome.PASS if enough_room else FilterOutcome.FAIL,
            reason="Sufficient room before opposing level" if enough_room else "Too close to opposing support/resistance",
            score=p["pass_score"] if enough_room else p["fail_score"],
            confidence_contribution=p["pass_contribution"] if enough_room else p["fail_contribution"],
            explanation=[f"Room to opposing level: {room_pct:.4%}, minimum required: {p['min_room_pct']:.4%}"],
        )
