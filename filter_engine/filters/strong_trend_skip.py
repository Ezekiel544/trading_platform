"""
Strong Trend Skip: rejects a signal that goes AGAINST an extremely
strong, established trend -- e.g. a reversal SELL called in the middle
of a powerful uptrend. When ADX is very high and EMA slope is steep,
the expected probability of a reversal actually playing out is low
enough that fighting the trend isn't worth it, regardless of what the
originating strategy saw.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from strategy_engine import Signal, SignalDirection

from filter_engine.base import Filter
from filter_engine.models import FilterOutcome, FilterResult


class StrongTrendSkip(Filter):
    name = "STRONG_TREND_SKIP"
    version = "1.0.0"
    description = "Rejects counter-trend signals when ADX and EMA slope indicate an extremely strong, one-directional trend."

    default_params: dict[str, Any] = {
        "ema_period": 20,
        "adx_period": 14,
        "adx_extreme_threshold": 40,
        "ema_slope_lookback": 5,
        "min_slope_pct": 0.0025,
        "pass_score": 60.0,
        "fail_score": 92.0,
        "pass_contribution": 2.0,
        "fail_contribution": -30.0,
    }
    min_history_required = 90

    @property
    def required_indicators(self) -> list[dict]:
        p = self.params
        return [
            {"indicator": "EMA", "period": p["ema_period"]},
            {"indicator": "ADX", "period": p["adx_period"]},
        ]

    def evaluate(self, candles: pd.DataFrame, indicators: pd.DataFrame, signal: Signal) -> FilterResult:
        p = self.params
        ema_col = f"ema_{p['ema_period']}"
        adx_col = f"adx_{p['adx_period']}"

        adx = indicators[adx_col].iloc[-1]
        ema_now = indicators[ema_col].iloc[-1]
        ema_prev = indicators[ema_col].iloc[-1 - p["ema_slope_lookback"]]
        slope_pct = (ema_now - ema_prev) / ema_prev

        extreme_adx = adx > p["adx_extreme_threshold"]
        strong_up = slope_pct > p["min_slope_pct"]
        strong_down = slope_pct < -p["min_slope_pct"]

        counter_trend = (
            (signal.direction == SignalDirection.SELL and extreme_adx and strong_up)
            or (signal.direction == SignalDirection.BUY and extreme_adx and strong_down)
        )

        if counter_trend:
            return FilterResult(
                filter_name=self.name, filter_version=self.version, outcome=FilterOutcome.FAIL,
                reason="Strong Trend Skip",
                score=p["fail_score"], confidence_contribution=p["fail_contribution"],
                explanation=[
                    f"ADX above threshold ({adx:.1f} > {p['adx_extreme_threshold']})",
                    "EMA slope too strong",
                    "Market moving in one direction",
                    "Expected reversal probability too low",
                ],
            )

        return FilterResult(
            filter_name=self.name, filter_version=self.version, outcome=FilterOutcome.PASS,
            reason="No extreme counter-trend condition detected", score=p["pass_score"],
            confidence_contribution=p["pass_contribution"],
            explanation=[f"ADX {adx:.1f}, EMA slope {slope_pct:.4%}"],
        )
