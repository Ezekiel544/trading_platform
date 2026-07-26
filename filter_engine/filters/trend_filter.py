"""
Trend Filter: rejects signals that fight a clearly established trend
(fast EMA vs. slow EMA, confirmed by ADX). A BUY in a strong downtrend
or a SELL in a strong uptrend is rejected; anything else passes.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from strategy_engine import Signal, SignalDirection

from filter_engine.base import Filter
from filter_engine.models import FilterOutcome, FilterResult


class TrendFilter(Filter):
    name = "TREND_FILTER"
    version = "1.0.0"
    description = "Rejects signals that oppose a clearly established EMA/ADX trend."

    default_params: dict[str, Any] = {
        "ema_fast_period": 20,
        "ema_slow_period": 50,
        "adx_period": 14,
        "adx_trend_threshold": 20,
        "pass_score": 80.0,
        "fail_score": 85.0,
        "pass_contribution": 5.0,
        "fail_contribution": -20.0,
    }
    min_history_required = 260

    @property
    def required_indicators(self) -> list[dict]:
        p = self.params
        return [
            {"indicator": "EMA", "period": p["ema_fast_period"]},
            {"indicator": "EMA", "period": p["ema_slow_period"]},
            {"indicator": "ADX", "period": p["adx_period"]},
        ]

    def evaluate(self, candles: pd.DataFrame, indicators: pd.DataFrame, signal: Signal) -> FilterResult:
        p = self.params
        ema_fast = indicators[f"ema_{p['ema_fast_period']}"].iloc[-1]
        ema_slow = indicators[f"ema_{p['ema_slow_period']}"].iloc[-1]
        adx = indicators[f"adx_{p['adx_period']}"].iloc[-1]

        strong_trend = adx > p["adx_trend_threshold"]
        uptrend = ema_fast > ema_slow
        downtrend = ema_fast < ema_slow

        opposes_trend = (
            (signal.direction == SignalDirection.BUY and downtrend and strong_trend)
            or (signal.direction == SignalDirection.SELL and uptrend and strong_trend)
        )

        if opposes_trend:
            return FilterResult(
                filter_name=self.name, filter_version=self.version, outcome=FilterOutcome.FAIL,
                reason="Signal opposes established trend",
                score=p["fail_score"], confidence_contribution=p["fail_contribution"],
                explanation=[
                    f"ADX confirms trend strength ({adx:.1f})",
                    f"EMA trend is {'up' if uptrend else 'down'}, signal is {signal.direction.value}",
                ],
            )

        return FilterResult(
            filter_name=self.name, filter_version=self.version, outcome=FilterOutcome.PASS,
            reason="Signal aligns with trend (or trend is not strong enough to matter)",
            score=p["pass_score"], confidence_contribution=p["pass_contribution"],
            explanation=[f"ADX {adx:.1f}", f"EMA fast/slow: {ema_fast:.5f}/{ema_slow:.5f}"],
        )
