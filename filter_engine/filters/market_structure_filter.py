"""
Market Structure Filter: checks that recent swing structure (higher
highs/higher lows for BUY, lower highs/lower lows for SELL) actually
supports the signal direction, using simple rolling-window swing
extremes as a proxy for swing points.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from strategy_engine import Signal, SignalDirection

from filter_engine.base import Filter
from filter_engine.models import FilterOutcome, FilterResult


class MarketStructureFilter(Filter):
    name = "MARKET_STRUCTURE_FILTER"
    version = "1.0.0"
    description = "Requires recent swing structure (HH/HL or LH/LL) to support the signal direction."

    default_params: dict[str, Any] = {
        "swing_window": 10,
        "pass_score": 65.0,
        "fail_score": 70.0,
        "pass_contribution": 4.0,
        "fail_contribution": -12.0,
    }
    min_history_required = 40

    def evaluate(self, candles: pd.DataFrame, indicators: pd.DataFrame, signal: Signal) -> FilterResult:
        p = self.params
        w = p["swing_window"]

        recent_high = candles["high"].iloc[-w:].max()
        prior_high = candles["high"].iloc[-2 * w:-w].max()
        recent_low = candles["low"].iloc[-w:].min()
        prior_low = candles["low"].iloc[-2 * w:-w].min()

        higher_highs_lows = recent_high > prior_high and recent_low > prior_low
        lower_highs_lows = recent_high < prior_high and recent_low < prior_low

        if signal.direction == SignalDirection.BUY:
            supported = higher_highs_lows
        elif signal.direction == SignalDirection.SELL:
            supported = lower_highs_lows
        else:
            supported = True

        return FilterResult(
            filter_name=self.name, filter_version=self.version,
            outcome=FilterOutcome.PASS if supported else FilterOutcome.FAIL,
            reason="Market structure supports signal direction" if supported else "Market structure does not support signal direction",
            score=p["pass_score"] if supported else p["fail_score"],
            confidence_contribution=p["pass_contribution"] if supported else p["fail_contribution"],
            explanation=[
                f"Recent high/low: {recent_high:.5f}/{recent_low:.5f}",
                f"Prior high/low: {prior_high:.5f}/{prior_low:.5f}",
            ],
        )
