"""
Bollinger Filter: rejects a BUY that's chasing price already at/above
the upper band, or a SELL chasing price already at/below the lower
band -- entering a reversion-prone extreme in the signal's own
direction is poor risk/reward.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from strategy_engine import Signal, SignalDirection

from filter_engine.base import Filter
from filter_engine.models import FilterOutcome, FilterResult


class BollingerFilter(Filter):
    name = "BOLLINGER_FILTER"
    version = "1.0.0"
    description = "Rejects signals chasing price already beyond the Bollinger Band in their own direction."

    default_params: dict[str, Any] = {
        "period": 20,
        "std_mult": 2,
        "pass_score": 70.0,
        "fail_score": 78.0,
        "pass_contribution": 3.0,
        "fail_contribution": -15.0,
    }
    min_history_required = 30

    @property
    def required_indicators(self) -> list[dict]:
        return [{"indicator": "BOLLINGER", "period": self.params["period"], "std_mult": self.params["std_mult"]}]

    def evaluate(self, candles: pd.DataFrame, indicators: pd.DataFrame, signal: Signal) -> FilterResult:
        p = self.params
        upper = indicators[f"bb_upper_{p['period']}"].iloc[-1]
        lower = indicators[f"bb_lower_{p['period']}"].iloc[-1]
        close = candles["close"].iloc[-1]

        chasing_buy = signal.direction == SignalDirection.BUY and close >= upper
        chasing_sell = signal.direction == SignalDirection.SELL and close <= lower

        if chasing_buy or chasing_sell:
            band = "upper" if chasing_buy else "lower"
            return FilterResult(
                filter_name=self.name, filter_version=self.version, outcome=FilterOutcome.FAIL,
                reason=f"Chasing price beyond {band} Bollinger Band",
                score=p["fail_score"], confidence_contribution=p["fail_contribution"],
                explanation=[f"Close {close:.5f} beyond {band} band"],
            )

        return FilterResult(
            filter_name=self.name, filter_version=self.version, outcome=FilterOutcome.PASS,
            reason="Price not chasing an extreme band", score=p["pass_score"],
            confidence_contribution=p["pass_contribution"],
            explanation=[f"Close {close:.5f} within bands ({lower:.5f}-{upper:.5f})"],
        )
