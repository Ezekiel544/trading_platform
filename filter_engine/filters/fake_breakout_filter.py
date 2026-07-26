"""
Fake Breakout Filter: for breakout-style signals, confirms the break is
being sustained rather than an immediate false spike. Checks that price
N bars ago already cleared a shorter-lookback channel and hasn't
snapped back through it since.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from strategy_engine import Signal, SignalDirection

from filter_engine.base import Filter
from filter_engine.models import FilterOutcome, FilterResult


class FakeBreakoutFilter(Filter):
    name = "FAKE_BREAKOUT_FILTER"
    version = "1.0.0"
    description = "Rejects breakouts that have already snapped back through the broken level (likely fake)."

    default_params: dict[str, Any] = {
        "channel_period": 20,
        "confirmation_bars": 2,
        "pass_score": 70.0,
        "fail_score": 80.0,
        "pass_contribution": 5.0,
        "fail_contribution": -20.0,
    }
    min_history_required = 30

    @property
    def required_indicators(self) -> list[dict]:
        return [{"indicator": "DONCHIAN", "period": self.params["channel_period"]}]

    def evaluate(self, candles: pd.DataFrame, indicators: pd.DataFrame, signal: Signal) -> FilterResult:
        p = self.params
        n = p["confirmation_bars"]
        upper_col = f"donchian_upper_{p['channel_period']}"
        lower_col = f"donchian_lower_{p['channel_period']}"

        # Channel level as of just before the confirmation window, so we
        # can check price has stayed beyond it since.
        ref_idx = -(n + 1)
        ref_upper = indicators[upper_col].iloc[ref_idx]
        ref_lower = indicators[lower_col].iloc[ref_idx]
        recent_closes = candles["close"].iloc[-n:]

        if signal.direction == SignalDirection.BUY:
            snapped_back = (recent_closes < ref_upper).any()
        elif signal.direction == SignalDirection.SELL:
            snapped_back = (recent_closes > ref_lower).any()
        else:
            snapped_back = False

        if snapped_back:
            return FilterResult(
                filter_name=self.name, filter_version=self.version, outcome=FilterOutcome.FAIL,
                reason="Price snapped back through the broken level (likely fake breakout)",
                score=p["fail_score"], confidence_contribution=p["fail_contribution"],
                explanation=[f"Price re-entered the prior {p['channel_period']}-period channel within {n} bars"],
            )

        return FilterResult(
            filter_name=self.name, filter_version=self.version, outcome=FilterOutcome.PASS,
            reason="Breakout has held for the confirmation window", score=p["pass_score"],
            confidence_contribution=p["pass_contribution"],
            explanation=[f"Price stayed beyond the channel for the last {n} bars"],
        )
