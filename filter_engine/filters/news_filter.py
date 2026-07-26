"""
News Filter: rejects signals whose candle timestamp falls inside a
configured news blackout window (e.g. around high-impact economic
releases).

The platform has no economic calendar data source wired in yet, so
this filter's default behavior is a no-op (always PASS) -- it becomes
active once `news_blackout_windows` is supplied as a list of
(start, end) datetime tuples, typically populated from a real calendar
feed by whoever configures the filter. The pluggable interface is
ready; only the data source is future work.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd

from strategy_engine import Signal

from filter_engine.base import Filter
from filter_engine.models import FilterOutcome, FilterResult


class NewsFilter(Filter):
    name = "NEWS_FILTER"
    version = "1.0.0"
    description = (
        "Rejects signals inside configured news blackout windows. "
        "No-op until a real economic calendar feed supplies blackout windows."
    )

    default_params: dict[str, Any] = {
        "news_blackout_windows": [],  # list of (start_iso, end_iso) strings, or (datetime, datetime) tuples
        "pass_score": 50.0,
        "fail_score": 80.0,
        "pass_contribution": 0.0,
        "fail_contribution": -25.0,
    }
    min_history_required = 1

    def _in_blackout(self, ts: datetime) -> bool:
        for start, end in self.params["news_blackout_windows"]:
            start_dt = start if isinstance(start, datetime) else datetime.fromisoformat(start)
            end_dt = end if isinstance(end, datetime) else datetime.fromisoformat(end)
            if start_dt <= ts <= end_dt:
                return True
        return False

    def evaluate(self, candles: pd.DataFrame, indicators: pd.DataFrame, signal: Signal) -> FilterResult:
        p = self.params
        ts = candles["timestamp"].iloc[-1]
        blackout = self._in_blackout(ts)

        return FilterResult(
            filter_name=self.name, filter_version=self.version,
            outcome=FilterOutcome.FAIL if blackout else FilterOutcome.PASS,
            reason="Inside a news blackout window" if blackout else "No active news blackout",
            score=p["fail_score"] if blackout else p["pass_score"],
            confidence_contribution=p["fail_contribution"] if blackout else p["pass_contribution"],
            explanation=[f"{len(p['news_blackout_windows'])} blackout window(s) configured"],
        )
