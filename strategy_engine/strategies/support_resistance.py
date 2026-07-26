"""
Support & Resistance V1

Reversal strategy: identifies key support/resistance zones as the
rolling N-period high/low, and signals when price touches a zone,
shows a rejection candle (a long wick away from the level, closing
back inside the range), and momentum is fading rather than
accelerating through the level.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from strategy_engine.base import Strategy
from strategy_engine.confidence import ConfidenceScorer
from strategy_engine.models import ConfidenceComponent, Signal, SignalDirection, StrategyCategory


class SupportResistance(Strategy):
    name = "SUPPORT_RESISTANCE"
    version = "1.0.0"
    description = (
        "Signals rejections at rolling key support/resistance levels, "
        "confirmed by wick-rejection candle structure and fading "
        "momentum."
    )
    author = "Trading Research Platform"
    category = StrategyCategory.REVERSAL

    default_params: dict[str, Any] = {
        "sr_period": 50,
        "rsi_period": 14,
        "touch_tolerance_pct": 0.0008,
        "rejection_wick_ratio": 1.0,  # wick must be >= this x the candle body
        "confidence_weights": {
            "sr_touch": 40,
            "rejection_candle": 35,
            "momentum_confirm": 25,
        },
    }
    supported_timeframes = ["M15", "M30", "H1", "H4"]
    supported_expiries = ["15m", "30m"]
    typical_trade_frequency = "low"
    recommended_sessions = ["LONDON", "NEW_YORK"]
    supported_pairs = ["*"]

    @property
    def required_indicators(self) -> list[dict]:
        p = self.params
        return [
            {"indicator": "DONCHIAN", "period": p["sr_period"]},
            {"indicator": "RSI", "period": p["rsi_period"]},
        ]

    @property
    def min_history_required(self) -> int:
        p = self.params
        return max(p["sr_period"], p["rsi_period"] * 5) + 5

    def generate_signal(self, candles: pd.DataFrame, indicators: pd.DataFrame) -> Signal:
        p = self.params
        resistance_col = f"donchian_upper_{p['sr_period']}"
        support_col = f"donchian_lower_{p['sr_period']}"
        rsi_col = f"rsi_{p['rsi_period']}"

        c_latest = candles.iloc[-1]
        resistance = indicators[resistance_col].iloc[-1]
        support = indicators[support_col].iloc[-1]

        body = abs(c_latest["close"] - c_latest["open"])
        upper_wick = c_latest["high"] - max(c_latest["close"], c_latest["open"])
        lower_wick = min(c_latest["close"], c_latest["open"]) - c_latest["low"]

        touched_resistance = (resistance - c_latest["high"]) / resistance <= p["touch_tolerance_pct"] and c_latest["high"] <= resistance * (1 + p["touch_tolerance_pct"])
        touched_support = (c_latest["low"] - support) / support <= p["touch_tolerance_pct"] and c_latest["low"] >= support * (1 - p["touch_tolerance_pct"])

        rejection_from_resistance = upper_wick >= p["rejection_wick_ratio"] * max(body, 1e-12) and c_latest["close"] < c_latest["open"]
        rejection_from_support = lower_wick >= p["rejection_wick_ratio"] * max(body, 1e-12) and c_latest["close"] > c_latest["open"]

        rsi_now, rsi_prev = indicators[rsi_col].iloc[-1], indicators[rsi_col].iloc[-2]
        momentum_fading_down = rsi_now < rsi_prev
        momentum_fading_up = rsi_now > rsi_prev

        if touched_resistance and rejection_from_resistance:
            direction = SignalDirection.SELL
            scorer = ConfidenceScorer(self.confidence_weights)
            scorer.add("sr_touch", True, f"Price touched resistance ({resistance:.5f})")
            scorer.add("rejection_candle", True, "Rejection wick at resistance")
            scorer.add("momentum_confirm", momentum_fading_down, "RSI momentum fading")
        elif touched_support and rejection_from_support:
            direction = SignalDirection.BUY
            scorer = ConfidenceScorer(self.confidence_weights)
            scorer.add("sr_touch", True, f"Price touched support ({support:.5f})")
            scorer.add("rejection_candle", True, "Rejection wick at support")
            scorer.add("momentum_confirm", momentum_fading_up, "RSI momentum fading")
        else:
            return self.no_signal(candles)

        confidence, components = self.calculate_confidence({"scorer": scorer})
        reasons = self.explain_signal(components)
        return self._build_signal(direction, candles, confidence, reasons, components)

    def calculate_confidence(self, conditions: dict[str, Any]) -> tuple[float, list[ConfidenceComponent]]:
        scorer: ConfidenceScorer = conditions["scorer"]
        return scorer.total, scorer.components
