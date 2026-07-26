"""
Trend Follow V1

Trend-following strategy built around SuperTrend flips: signals when
SuperTrend has recently flipped direction, ADX confirms the trend is
strong enough to be worth following, and raw price momentum agrees with
the new direction.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from strategy_engine.base import Strategy
from strategy_engine.confidence import ConfidenceScorer
from strategy_engine.models import ConfidenceComponent, Signal, SignalDirection, StrategyCategory


class TrendFollow(Strategy):
    name = "TREND_FOLLOW"
    version = "1.0.0"
    description = (
        "Follows fresh SuperTrend direction flips, confirmed by ADX "
        "trend strength and price momentum agreeing with the new "
        "direction."
    )
    author = "Trading Research Platform"
    category = StrategyCategory.TREND

    default_params: dict[str, Any] = {
        "supertrend_atr_period": 10,
        "supertrend_multiplier": 3,
        "adx_period": 14,
        "adx_threshold": 20,
        "momentum_period": 10,
        "flip_lookback": 3,  # how many recent bars count as "a fresh flip"
        "confidence_weights": {
            "supertrend_confirm": 35,
            "adx_confirm": 30,
            "momentum_confirm": 35,
        },
    }
    supported_timeframes = ["M5", "M15", "M30", "H1", "H4"]
    supported_expiries = ["15m", "30m", "1h"]
    typical_trade_frequency = "medium"
    recommended_sessions = ["LONDON", "NEW_YORK"]
    supported_pairs = ["*"]

    @property
    def required_indicators(self) -> list[dict]:
        p = self.params
        return [
            {
                "indicator": "SUPERTREND",
                "atr_period": p["supertrend_atr_period"],
                "multiplier": p["supertrend_multiplier"],
            },
            {"indicator": "ADX", "period": p["adx_period"]},
            {"indicator": "MOMENTUM", "period": p["momentum_period"]},
        ]

    @property
    def min_history_required(self) -> int:
        p = self.params
        return max(p["supertrend_atr_period"] * 5, p["adx_period"] * 5, p["momentum_period"] + 1) + p["flip_lookback"] + 5

    def generate_signal(self, candles: pd.DataFrame, indicators: pd.DataFrame) -> Signal:
        p = self.params
        adx_col = f"adx_{p['adx_period']}"
        momentum_col = f"momentum_{p['momentum_period']}"

        direction_series = indicators["supertrend_direction"].iloc[-(p["flip_lookback"] + 1):]
        current_direction = direction_series.iloc[-1]
        flipped_up = current_direction == 1 and (direction_series.iloc[:-1] == -1).any()
        flipped_down = current_direction == -1 and (direction_series.iloc[:-1] == 1).any()

        adx_value = indicators[adx_col].iloc[-1]
        adx_confirm = adx_value > p["adx_threshold"]

        momentum_value = indicators[momentum_col].iloc[-1]
        momentum_up = momentum_value > 0
        momentum_down = momentum_value < 0

        if flipped_up:
            direction = SignalDirection.BUY
            scorer = ConfidenceScorer(self.confidence_weights)
            scorer.add("supertrend_confirm", True, f"SuperTrend flipped bullish within last {p['flip_lookback']} bars")
            scorer.add("adx_confirm", adx_confirm, f"ADX confirms trend strength ({adx_value:.1f})")
            scorer.add("momentum_confirm", momentum_up, f"Momentum positive ({momentum_value:.5f})")
        elif flipped_down:
            direction = SignalDirection.SELL
            scorer = ConfidenceScorer(self.confidence_weights)
            scorer.add("supertrend_confirm", True, f"SuperTrend flipped bearish within last {p['flip_lookback']} bars")
            scorer.add("adx_confirm", adx_confirm, f"ADX confirms trend strength ({adx_value:.1f})")
            scorer.add("momentum_confirm", momentum_down, f"Momentum negative ({momentum_value:.5f})")
        else:
            return self.no_signal(candles)

        confidence, components = self.calculate_confidence({"scorer": scorer})
        reasons = self.explain_signal(components)
        return self._build_signal(direction, candles, confidence, reasons, components)

    def calculate_confidence(self, conditions: dict[str, Any]) -> tuple[float, list[ConfidenceComponent]]:
        scorer: ConfidenceScorer = conditions["scorer"]
        return scorer.total, scorer.components
