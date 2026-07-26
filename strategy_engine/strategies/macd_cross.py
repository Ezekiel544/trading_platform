"""
MACD Cross V1

Momentum strategy: signals on a MACD line / signal line crossover,
confirmed by an expanding histogram (momentum accelerating, not just
barely crossing) and alignment with the broader trend (price vs. a
longer EMA).
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from strategy_engine.base import Strategy
from strategy_engine.confidence import ConfidenceScorer
from strategy_engine.models import ConfidenceComponent, Signal, SignalDirection, StrategyCategory


class MACDCross(Strategy):
    name = "MACD_CROSS"
    version = "1.0.0"
    description = (
        "Signals on MACD/signal line crossovers, confirmed by histogram "
        "expansion and alignment with the broader EMA trend."
    )
    author = "Trading Research Platform"
    category = StrategyCategory.MOMENTUM

    default_params: dict[str, Any] = {
        "macd_fast_period": 12,
        "macd_slow_period": 26,
        "macd_signal_period": 9,
        "ema_trend_period": 50,
        "confidence_weights": {
            "macd_cross": 40,
            "histogram_expanding": 30,
            "trend_alignment": 30,
        },
    }
    supported_timeframes = ["M5", "M15", "M30", "H1"]
    supported_expiries = ["5m", "15m"]
    typical_trade_frequency = "medium"
    recommended_sessions = ["LONDON", "NEW_YORK"]
    supported_pairs = ["*"]

    @property
    def required_indicators(self) -> list[dict]:
        p = self.params
        return [
            {
                "indicator": "MACD",
                "fast_period": p["macd_fast_period"],
                "slow_period": p["macd_slow_period"],
                "signal_period": p["macd_signal_period"],
            },
            {"indicator": "EMA", "period": p["ema_trend_period"]},
        ]

    @property
    def min_history_required(self) -> int:
        p = self.params
        return max(p["macd_slow_period"] * 5, p["ema_trend_period"] * 5) + 5

    def generate_signal(self, candles: pd.DataFrame, indicators: pd.DataFrame) -> Signal:
        p = self.params
        ema_col = f"ema_{p['ema_trend_period']}"

        macd_line = indicators["macd_line"]
        macd_signal = indicators["macd_signal"]
        histogram = indicators["macd_histogram"]

        prev_line, prev_signal = macd_line.iloc[-2], macd_signal.iloc[-2]
        cur_line, cur_signal = macd_line.iloc[-1], macd_signal.iloc[-1]

        crossed_up = prev_line <= prev_signal and cur_line > cur_signal
        crossed_down = prev_line >= prev_signal and cur_line < cur_signal

        histogram_expanding = abs(histogram.iloc[-1]) > abs(histogram.iloc[-2])

        c_latest = candles.iloc[-1]
        ema_trend = indicators[ema_col].iloc[-1]
        trend_up = c_latest["close"] > ema_trend
        trend_down = c_latest["close"] < ema_trend

        if crossed_up:
            direction = SignalDirection.BUY
            scorer = ConfidenceScorer(self.confidence_weights)
            scorer.add("macd_cross", True, "MACD line crossed above signal line")
            scorer.add("histogram_expanding", histogram_expanding, "MACD histogram expanding")
            scorer.add("trend_alignment", trend_up, "Price above trend EMA")
        elif crossed_down:
            direction = SignalDirection.SELL
            scorer = ConfidenceScorer(self.confidence_weights)
            scorer.add("macd_cross", True, "MACD line crossed below signal line")
            scorer.add("histogram_expanding", histogram_expanding, "MACD histogram expanding")
            scorer.add("trend_alignment", trend_down, "Price below trend EMA")
        else:
            return self.no_signal(candles)

        confidence, components = self.calculate_confidence({"scorer": scorer})
        reasons = self.explain_signal(components)
        return self._build_signal(direction, candles, confidence, reasons, components)

    def calculate_confidence(self, conditions: dict[str, Any]) -> tuple[float, list[ConfidenceComponent]]:
        scorer: ConfidenceScorer = conditions["scorer"]
        return scorer.total, scorer.components
