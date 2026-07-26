"""
Spread Filter: rejects signals when the effective spread is too wide
relative to price. The platform doesn't yet have a live bid/ask feed
(IQ Option has no official API), so this uses the candle's own
high-low range relative to price as a volatility-based PROXY for
tradeable spread. When a real bid/ask feed is wired in, swap the
`_estimate_spread_pct` implementation -- the filter's interface and
pipeline position don't change.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from strategy_engine import Signal

from filter_engine.base import Filter
from filter_engine.models import FilterOutcome, FilterResult


class SpreadFilter(Filter):
    name = "SPREAD_FILTER"
    version = "1.0.0"
    description = (
        "Rejects signals when estimated spread (proxied from candle "
        "range, pending a real bid/ask feed) is too wide relative to price."
    )

    default_params: dict[str, Any] = {
        "max_spread_pct": 0.0015,  # 0.15% of price
        "pass_score": 55.0,
        "fail_score": 65.0,
        "pass_contribution": 2.0,
        "fail_contribution": -10.0,
    }
    min_history_required = 1

    def evaluate(self, candles: pd.DataFrame, indicators: pd.DataFrame, signal: Signal) -> FilterResult:
        p = self.params
        latest = candles.iloc[-1]
        spread_pct = (latest["high"] - latest["low"]) / latest["close"]
        acceptable = spread_pct <= p["max_spread_pct"]

        return FilterResult(
            filter_name=self.name, filter_version=self.version,
            outcome=FilterOutcome.PASS if acceptable else FilterOutcome.FAIL,
            reason="Estimated spread acceptable" if acceptable else "Estimated spread too wide",
            score=p["pass_score"] if acceptable else p["fail_score"],
            confidence_contribution=p["pass_contribution"] if acceptable else p["fail_contribution"],
            explanation=[f"Estimated spread {spread_pct:.5%}, max allowed {p['max_spread_pct']:.5%}"],
        )
