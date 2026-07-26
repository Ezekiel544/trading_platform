"""
EMA Pullback V1

Trend-following strategy: confirms an established trend (fast EMA vs.
slow EMA, ADX strength), waits for price to pull back to the fast EMA,
and signals continuation once price closes back in the trend direction
with RSI still on the trend's side (not yet reversed).
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from strategy_engine.base import Strategy
from strategy_engine.confidence import ConfidenceScorer
from strategy_engine.models import ConfidenceComponent, Signal, SignalDirection, StrategyCategory


class EMAPullback(Strategy):
    name = "EMA_PULLBACK"
    version = "1.0.0"
    description = (
        "Trend-continuation strategy: buys/sells pullbacks to the fast "
        "EMA within an established, ADX-confirmed trend."
    )
    author = "Trading Research Platform"
    category = StrategyCategory.TREND

    default_params: dict[str, Any] = {
        "ema_fast_period": 20,
        "ema_slow_period": 50,
        "adx_period": 14,
        "adx_trend_threshold": 25,
        "rsi_period": 14,
        "pullback_tolerance_pct": 0.0015,  # how close price must get to the fast EMA
        "confidence_weights": {
            "trend_confirmed": 30,
            "pullback_touch": 25,
            "momentum_resume": 25,
            "rsi_confirm": 20,
        },
    }
    supported_timeframes = ["M5", "M15", "M30", "H1", "H4"]
    supported_expiries = ["15m", "30m"]
    typical_trade_frequency = "medium"
    recommended_sessions = ["LONDON", "NEW_YORK"]
    supported_pairs = ["*"]

    @property
    def required_indicators(self) -> list[dict]:
        p = self.params
        return [
            {"indicator": "EMA", "period": p["ema_fast_period"]},
            {"indicator": "EMA", "period": p["ema_slow_period"]},
            {"indicator": "ADX", "period": p["adx_period"]},
            {"indicator": "RSI", "period": p["rsi_period"]},
        ]

    @property
    def min_history_required(self) -> int:
        p = self.params
        return max(p["ema_slow_period"] * 3, p["adx_period"] * 5, p["rsi_period"] * 5) + 5

    def generate_signal(self, candles: pd.DataFrame, indicators: pd.DataFrame) -> Signal:
        p = self.params
        ema_fast_col = f"ema_{p['ema_fast_period']}"
        ema_slow_col = f"ema_{p['ema_slow_period']}"
        adx_col = f"adx_{p['adx_period']}"
        rsi_col = f"rsi_{p['rsi_period']}"

        c_latest = candles.iloc[-1]
        i_latest = indicators.iloc[-1]

        ema_fast = i_latest[ema_fast_col]
        ema_slow = i_latest[ema_slow_col]
        adx_value = i_latest[adx_col]
        rsi_value = i_latest[rsi_col]

        uptrend = ema_fast > ema_slow
        downtrend = ema_fast < ema_slow
        trend_strong = adx_value > p["adx_trend_threshold"]

        distance_to_fast_ema = abs(c_latest["low"] - ema_fast) / ema_fast if uptrend else abs(c_latest["high"] - ema_fast) / ema_fast
        touched_fast_ema = distance_to_fast_ema <= p["pullback_tolerance_pct"]

        resumed_up = c_latest["close"] > ema_fast and c_latest["close"] > c_latest["open"]
        resumed_down = c_latest["close"] < ema_fast and c_latest["close"] < c_latest["open"]

        rsi_supports_up = rsi_value > 45
        rsi_supports_down = rsi_value < 55

        if uptrend and trend_strong and touched_fast_ema and resumed_up:
            direction = SignalDirection.BUY
            scorer = ConfidenceScorer(self.confidence_weights)
            scorer.add("trend_confirmed", trend_strong, f"ADX confirms trend strength ({adx_value:.1f})")
            scorer.add("pullback_touch", touched_fast_ema, "Price pulled back to fast EMA")
            scorer.add("momentum_resume", resumed_up, "Price closed back above fast EMA")
            scorer.add("rsi_confirm", rsi_supports_up, f"RSI supports uptrend ({rsi_value:.1f})")
        elif downtrend and trend_strong and touched_fast_ema and resumed_down:
            direction = SignalDirection.SELL
            scorer = ConfidenceScorer(self.confidence_weights)
            scorer.add("trend_confirmed", trend_strong, f"ADX confirms trend strength ({adx_value:.1f})")
            scorer.add("pullback_touch", touched_fast_ema, "Price pulled back to fast EMA")
            scorer.add("momentum_resume", resumed_down, "Price closed back below fast EMA")
            scorer.add("rsi_confirm", rsi_supports_down, f"RSI supports downtrend ({rsi_value:.1f})")
        else:
            return self.no_signal(candles)

        confidence, components = self.calculate_confidence({"scorer": scorer})
        reasons = self.explain_signal(components)
        return self._build_signal(direction, candles, confidence, reasons, components)

    def calculate_confidence(self, conditions: dict[str, Any]) -> tuple[float, list[ConfidenceComponent]]:
        scorer: ConfidenceScorer = conditions["scorer"]
        return scorer.total, scorer.components
