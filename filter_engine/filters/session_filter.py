"""
Session Filter: rejects signals generated outside allowed trading
sessions (e.g. avoid thin, low-liquidity off-hours). Uses the same
session bucketing as the Historical Data Engine's `Candle.session`, so
"LONDON"/"NEW_YORK"/etc. mean the same thing everywhere in the platform.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from historical_data_engine.models import session_for_hour
from strategy_engine import Signal

from filter_engine.base import Filter
from filter_engine.models import FilterOutcome, FilterResult


class SessionFilter(Filter):
    name = "SESSION_FILTER"
    version = "1.0.0"
    description = "Rejects signals generated outside the allowed trading sessions."

    default_params: dict[str, Any] = {
        "allowed_sessions": ["LONDON", "NEW_YORK"],
        "pass_score": 60.0,
        "fail_score": 70.0,
        "pass_contribution": 2.0,
        "fail_contribution": -25.0,
    }
    min_history_required = 1

    def evaluate(self, candles: pd.DataFrame, indicators: pd.DataFrame, signal: Signal) -> FilterResult:
        p = self.params
        ts = candles["timestamp"].iloc[-1]
        session = session_for_hour(ts.hour).value
        allowed = session in p["allowed_sessions"]

        return FilterResult(
            filter_name=self.name, filter_version=self.version,
            outcome=FilterOutcome.PASS if allowed else FilterOutcome.FAIL,
            reason=f"Session is {session}" + ("" if allowed else " (not in allowed list)"),
            score=p["pass_score"] if allowed else p["fail_score"],
            confidence_contribution=p["pass_contribution"] if allowed else p["fail_contribution"],
            explanation=[f"Candle session: {session}", f"Allowed sessions: {p['allowed_sessions']}"],
        )
