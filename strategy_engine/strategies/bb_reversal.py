"""
BB Reversal V1

Reversal strategy: looks for price extending beyond a Bollinger Band,
with RSI confirming an overbought/oversold extreme, an engulfing candle
confirming a turn, weakening trend momentum, and elevated volatility
(ATR) confirming the move is significant rather than noise.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from strategy_engine.base import Strategy
from strategy_engine.confidence import ConfidenceScorer
from strategy_engine.models import ConfidenceComponent, Signal, SignalDirection, StrategyCategory


class BBReversal(Strategy):
    name = "BB_REVERSAL"
    version = "1.0.0"
    description = (
        "Mean-reversion strategy: fades price extremes at the Bollinger "
        "Bands when RSI, candle structure, trend slope, and volatility "
        "all confirm a turning point."
    )
    author = "Trading Research Platform"
    category = StrategyCategory.REVERSAL

    default_params: dict[str, Any] = {
        "bb_period": 20,
        "bb_std_mult": 2,
        "rsi_period": 14,
        "ema_period": 20,
        "atr_period": 14,
        "rsi_overbought": 74,
        "rsi_oversold": 26,
        "atr_confirm_threshold": 0.0006,
        "ema_slope_lookback": 3,
        "confidence_weights": {
            "bb_touch": 25,
            "rsi_confirm": 25,
            "trend_weakening": 20,
            "engulfing_confirmed": 20,
            "atr_confirm": 10,
        },
    }
    supported_timeframes = ["M5", "M15", "M30", "H1"]
    supported_expiries = ["5m", "15m"]
    typical_trade_frequency = "low"
    recommended_sessions = ["LONDON", "NEW_YORK"]
    supported_pairs = ["*"]

    @property
    def required_indicators(self) -> list[dict]:
        p = self.params
        return [
            {"indicator": "BOLLINGER", "period": p["bb_period"], "std_mult": p["bb_std_mult"]},
            {"indicator": "RSI", "period": p["rsi_period"]},
            {"indicator": "EMA", "period": p["ema_period"]},
            {"indicator": "ATR", "period": p["atr_period"]},
        ]

    @property
    def min_history_required(self) -> int:
        p = self.params
        return max(p["bb_period"], p["ema_period"] * 5, p["rsi_period"] * 5, p["atr_period"] * 5) + p["ema_slope_lookback"] + 5

    def generate_signal(self, candles: pd.DataFrame, indicators: pd.DataFrame) -> Signal:
        p = self.params
        bb_upper_col = f"bb_upper_{p['bb_period']}"
        bb_lower_col = f"bb_lower_{p['bb_period']}"
        rsi_col = f"rsi_{p['rsi_period']}"
        ema_col = f"ema_{p['ema_period']}"
        atr_col = f"atr_{p['atr_period']}"

        c_latest = candles.iloc[-1]
        c_prev = candles.iloc[-2]
        i_latest = indicators.iloc[-1]
        i_prev = indicators.iloc[-1 - p["ema_slope_lookback"]] if len(indicators) > p["ema_slope_lookback"] else indicators.iloc[0]

        touched_upper = c_latest["close"] >= i_latest[bb_upper_col]
        touched_lower = c_latest["close"] <= i_latest[bb_lower_col]

        rsi_value = i_latest[rsi_col]
        rsi_overbought = rsi_value > p["rsi_overbought"]
        rsi_oversold = rsi_value < p["rsi_oversold"]

        ema_slope = i_latest[ema_col] - i_prev[ema_col]
        trend_weakening_down = ema_slope < 0
        trend_weakening_up = ema_slope > 0

        bearish_engulfing = (
            c_prev["close"] > c_prev["open"]
            and c_latest["close"] < c_latest["open"]
            and c_latest["open"] >= c_prev["close"]
            and c_latest["close"] <= c_prev["open"]
        )
        bullish_engulfing = (
            c_prev["close"] < c_prev["open"]
            and c_latest["close"] > c_latest["open"]
            and c_latest["open"] <= c_prev["close"]
            and c_latest["close"] >= c_prev["open"]
        )

        atr_confirm = i_latest[atr_col] > p["atr_confirm_threshold"]

        if touched_upper and rsi_overbought:
            direction = SignalDirection.SELL
            scorer = ConfidenceScorer(self.confidence_weights)
            scorer.add("bb_touch", touched_upper, "Price touched upper Bollinger Band")
            scorer.add("rsi_confirm", rsi_overbought, f"RSI above {p['rsi_overbought']} ({rsi_value:.1f})")
            scorer.add("trend_weakening", trend_weakening_down, "EMA trend weakening")
            scorer.add("engulfing_confirmed", bearish_engulfing, "Bearish engulfing confirmed")
            scorer.add("atr_confirm", atr_confirm, "ATR above threshold")
        elif touched_lower and rsi_oversold:
            direction = SignalDirection.BUY
            scorer = ConfidenceScorer(self.confidence_weights)
            scorer.add("bb_touch", touched_lower, "Price touched lower Bollinger Band")
            scorer.add("rsi_confirm", rsi_oversold, f"RSI below {p['rsi_oversold']} ({rsi_value:.1f})")
            scorer.add("trend_weakening", trend_weakening_up, "EMA trend weakening")
            scorer.add("engulfing_confirmed", bullish_engulfing, "Bullish engulfing confirmed")
            scorer.add("atr_confirm", atr_confirm, "ATR above threshold")
        else:
            return self.no_signal(candles)

        confidence, components = self.calculate_confidence({"scorer": scorer})
        reasons = self.explain_signal(components)
        return self._build_signal(direction, candles, confidence, reasons, components)

    def calculate_confidence(self, conditions: dict[str, Any]) -> tuple[float, list[ConfidenceComponent]]:
        scorer: ConfidenceScorer = conditions["scorer"]
        return scorer.total, scorer.components
