"""
Breakout V1

Breakout strategy: signals when price closes beyond the prior N-period
Donchian Channel (a fresh high/low breakout), confirmed by expanding
ATR (the move has real volatility behind it) and above-average volume
(participation, not a thin/false break).
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from strategy_engine.base import Strategy
from strategy_engine.confidence import ConfidenceScorer
from strategy_engine.models import ConfidenceComponent, Signal, SignalDirection, StrategyCategory


class Breakout(Strategy):
    name = "BREAKOUT"
    version = "1.0.0"
    description = (
        "Signals a fresh breakout of the prior N-period Donchian "
        "Channel, confirmed by expanding ATR and above-average volume."
    )
    author = "Trading Research Platform"
    category = StrategyCategory.BREAKOUT

    default_params: dict[str, Any] = {
        "donchian_period": 20,
        "atr_period": 14,
        "volume_lookback": 20,
        "volume_multiplier": 1.5,
        "confidence_weights": {
            "channel_breakout": 35,
            "volatility_confirm": 30,
            "volume_confirm": 35,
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
            {"indicator": "DONCHIAN", "period": p["donchian_period"]},
            {"indicator": "ATR", "period": p["atr_period"]},
        ]

    @property
    def min_history_required(self) -> int:
        p = self.params
        return max(p["donchian_period"], p["atr_period"] * 5, p["volume_lookback"]) + 5

    def generate_signal(self, candles: pd.DataFrame, indicators: pd.DataFrame) -> Signal:
        p = self.params
        upper_col = f"donchian_upper_{p['donchian_period']}"
        lower_col = f"donchian_lower_{p['donchian_period']}"
        atr_col = f"atr_{p['atr_period']}"

        c_latest = candles.iloc[-1]

        # Compare against the channel as of the PRIOR bar, so the
        # channel itself isn't already inflated by the breakout candle.
        prior_upper = indicators[upper_col].iloc[-2]
        prior_lower = indicators[lower_col].iloc[-2]

        broke_upper = c_latest["close"] > prior_upper
        broke_lower = c_latest["close"] < prior_lower

        atr_now, atr_prev = indicators[atr_col].iloc[-1], indicators[atr_col].iloc[-2]
        volatility_confirm = atr_now > atr_prev

        if "volume" in candles.columns and candles["volume"].notna().all():
            avg_volume = candles["volume"].iloc[-(p["volume_lookback"] + 1):-1].mean()
            volume_confirm = c_latest["volume"] > p["volume_multiplier"] * avg_volume
        else:
            volume_confirm = False  # no volume data available -> can't confirm, don't fabricate it

        if broke_upper:
            direction = SignalDirection.BUY
            scorer = ConfidenceScorer(self.confidence_weights)
            scorer.add("channel_breakout", True, f"Price broke above {p['donchian_period']}-period high")
            scorer.add("volatility_confirm", volatility_confirm, "ATR expanding")
            scorer.add("volume_confirm", volume_confirm, "Volume above average")
        elif broke_lower:
            direction = SignalDirection.SELL
            scorer = ConfidenceScorer(self.confidence_weights)
            scorer.add("channel_breakout", True, f"Price broke below {p['donchian_period']}-period low")
            scorer.add("volatility_confirm", volatility_confirm, "ATR expanding")
            scorer.add("volume_confirm", volume_confirm, "Volume above average")
        else:
            return self.no_signal(candles)

        confidence, components = self.calculate_confidence({"scorer": scorer})
        reasons = self.explain_signal(components)
        return self._build_signal(direction, candles, confidence, reasons, components)

    def calculate_confidence(self, conditions: dict[str, Any]) -> tuple[float, list[ConfidenceComponent]]:
        scorer: ConfidenceScorer = conditions["scorer"]
        return scorer.total, scorer.components
