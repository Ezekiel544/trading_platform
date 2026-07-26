"""
Middle Band Skip: rejects signals when price is sitting right around
the Bollinger middle band -- a "no clear directional bias" chop zone
where neither a breakout nor a mean-reversion thesis has much edge.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from strategy_engine import Signal

from filter_engine.base import Filter
from filter_engine.models import FilterOutcome, FilterResult


class MiddleBandSkip(Filter):
    name = "MIDDLE_BAND_SKIP"
    version = "1.0.0"
    description = "Rejects signals when price sits too close to the Bollinger middle band (indecisive chop zone)."

    default_params: dict[str, Any] = {
        "period": 20,
        "std_mult": 2,
        "chop_zone_pct": 0.15,  # fraction of half-band-width considered "too close to the middle"
        "pass_score": 55.0,
        "fail_score": 60.0,
        "pass_contribution": 2.0,
        "fail_contribution": -10.0,
    }
    min_history_required = 30

    @property
    def required_indicators(self) -> list[dict]:
        return [{"indicator": "BOLLINGER", "period": self.params["period"], "std_mult": self.params["std_mult"]}]

    def evaluate(self, candles: pd.DataFrame, indicators: pd.DataFrame, signal: Signal) -> FilterResult:
        p = self.params
        upper = indicators[f"bb_upper_{p['period']}"].iloc[-1]
        middle = indicators[f"bb_middle_{p['period']}"].iloc[-1]
        lower = indicators[f"bb_lower_{p['period']}"].iloc[-1]
        close = candles["close"].iloc[-1]

        half_width = (upper - lower) / 2
        distance_from_middle = abs(close - middle)
        in_chop_zone = distance_from_middle <= (half_width * p["chop_zone_pct"])

        return FilterResult(
            filter_name=self.name, filter_version=self.version,
            outcome=FilterOutcome.FAIL if in_chop_zone else FilterOutcome.PASS,
            reason="Price sitting in the middle-band chop zone" if in_chop_zone else "Price outside the middle-band chop zone",
            score=p["fail_score"] if in_chop_zone else p["pass_score"],
            confidence_contribution=p["fail_contribution"] if in_chop_zone else p["pass_contribution"],
            explanation=[f"Distance from middle band: {distance_from_middle:.5f}, chop threshold: {half_width * p['chop_zone_pct']:.5f}"],
        )
