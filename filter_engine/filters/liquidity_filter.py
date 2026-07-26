"""
Liquidity Filter: rejects signals when candle volume is thin relative
to its own recent average -- a proxy for market liquidity (the
platform has no order-book depth data, so traded volume is the
available signal).
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from strategy_engine import Signal

from filter_engine.base import Filter
from filter_engine.models import FilterOutcome, FilterResult
from filter_engine.validation import FilterInputError


class LiquidityFilter(Filter):
    name = "LIQUIDITY_FILTER"
    version = "1.0.0"
    description = "Rejects signals when volume is thin relative to its recent average (liquidity proxy)."

    default_params: dict[str, Any] = {
        "lookback": 20,
        "min_ratio": 0.5,
        "pass_score": 55.0,
        "fail_score": 65.0,
        "pass_contribution": 2.0,
        "fail_contribution": -10.0,
    }
    min_history_required = 25

    def evaluate(self, candles: pd.DataFrame, indicators: pd.DataFrame, signal: Signal) -> FilterResult:
        p = self.params
        if "volume" not in candles.columns or candles["volume"].isna().any():
            raise FilterInputError(
                f"{self.name} requires a complete 'volume' column, which candles does not have"
            )

        recent_volume = candles["volume"].iloc[-p["lookback"]:]
        current_volume = recent_volume.iloc[-1]
        avg_volume = recent_volume.iloc[:-1].mean()
        ratio = current_volume / avg_volume if avg_volume else 1.0

        thin = ratio < p["min_ratio"]

        return FilterResult(
            filter_name=self.name, filter_version=self.version,
            outcome=FilterOutcome.FAIL if thin else FilterOutcome.PASS,
            reason="Volume too thin relative to recent average" if thin else "Volume sufficient relative to recent average",
            score=p["fail_score"] if thin else p["pass_score"],
            confidence_contribution=p["fail_contribution"] if thin else p["pass_contribution"],
            explanation=[f"Current/average volume ratio = {ratio:.2f} (minimum {p['min_ratio']})"],
        )
