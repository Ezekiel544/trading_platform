"""
Filter Analytics: records every PASS/FAIL decision made by every
filter, and answers the platform's reporting questions:
  - daily_stats(): "Trend Filter: Passed 120, Rejected 18" per filter, per day
  - all_stats(): the same, aggregated over everything recorded

Effectiveness (win-rate-with-vs-without-a-filter) and ranking need
actual trade OUTCOMES, which only exist once the Backtesting Engine /
Trade Simulator runs signals to completion -- this module records
decisions and provides the join surface; `ab_testing.py` is where
outcome-based effectiveness and ranking are computed, given outcomes
supplied externally (e.g. by the future Backtesting Engine).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Optional

import pandas as pd

from strategy_engine import Signal

from .models import FilterResult


@dataclass(frozen=True)
class FilterDecisionRecord:
    filter_name: str
    filter_version: str
    outcome: str
    reason: str
    score: float
    confidence_contribution: float
    strategy_name: str
    strategy_version: str
    pair: str
    timeframe: str
    signal_direction: str
    signal_timestamp: datetime
    recorded_at: datetime

    def to_dict(self) -> dict:
        return {
            "filter_name": self.filter_name,
            "filter_version": self.filter_version,
            "outcome": self.outcome,
            "reason": self.reason,
            "score": self.score,
            "confidence_contribution": self.confidence_contribution,
            "strategy_name": self.strategy_name,
            "strategy_version": self.strategy_version,
            "pair": self.pair,
            "timeframe": self.timeframe,
            "signal_direction": self.signal_direction,
            "signal_timestamp": self.signal_timestamp.isoformat(),
            "recorded_at": self.recorded_at.isoformat(),
        }


class FilterAnalytics:
    def __init__(self):
        self._records: list[FilterDecisionRecord] = []

    def record(self, signal: Signal, result: FilterResult) -> None:
        self._records.append(
            FilterDecisionRecord(
                filter_name=result.filter_name,
                filter_version=result.filter_version,
                outcome=result.outcome.value,
                reason=result.reason,
                score=result.score,
                confidence_contribution=result.confidence_contribution,
                strategy_name=signal.strategy_name,
                strategy_version=signal.strategy_version,
                pair=signal.pair,
                timeframe=signal.timeframe,
                signal_direction=signal.direction.value,
                signal_timestamp=signal.timestamp,
                recorded_at=datetime.now(timezone.utc),
            )
        )

    def clear(self) -> None:
        self._records.clear()

    def to_dataframe(self) -> pd.DataFrame:
        cols = [
            "filter_name", "filter_version", "outcome", "reason", "score",
            "confidence_contribution", "strategy_name", "strategy_version",
            "pair", "timeframe", "signal_direction", "signal_timestamp", "recorded_at",
        ]
        if not self._records:
            return pd.DataFrame(columns=cols)
        return pd.DataFrame([r.to_dict() for r in self._records])

    def all_stats(self) -> pd.DataFrame:
        """Per-filter pass/reject counts over everything recorded."""
        df = self.to_dataframe()
        if df.empty:
            return pd.DataFrame(columns=["filter_name", "passed", "rejected", "pass_rate"])
        grouped = df.groupby("filter_name")["outcome"].value_counts().unstack(fill_value=0)
        grouped = grouped.rename(columns={"PASS": "passed", "FAIL": "rejected"})
        for col in ("passed", "rejected"):
            if col not in grouped.columns:
                grouped[col] = 0
        grouped["pass_rate"] = grouped["passed"] / (grouped["passed"] + grouped["rejected"])
        return grouped[["passed", "rejected", "pass_rate"]].reset_index()

    def daily_stats(self, date: Optional[datetime] = None) -> pd.DataFrame:
        """Per-filter pass/reject counts for one calendar day, keyed off
        each record's `signal_timestamp` (the candle the decision was
        made on -- not `recorded_at`, so re-running a backtest doesn't
        change which "day" a decision belongs to)."""
        df = self.to_dataframe()
        if df.empty:
            return pd.DataFrame(columns=["filter_name", "passed", "rejected", "pass_rate"])

        target_date = (date or datetime.now(timezone.utc)).date()
        df = df[pd.to_datetime(df["signal_timestamp"]).dt.date == target_date]
        if df.empty:
            return pd.DataFrame(columns=["filter_name", "passed", "rejected", "pass_rate"])

        grouped = df.groupby("filter_name")["outcome"].value_counts().unstack(fill_value=0)
        grouped = grouped.rename(columns={"PASS": "passed", "FAIL": "rejected"})
        for col in ("passed", "rejected"):
            if col not in grouped.columns:
                grouped[col] = 0
        grouped["pass_rate"] = grouped["passed"] / (grouped["passed"] + grouped["rejected"])
        return grouped[["passed", "rejected", "pass_rate"]].reset_index()

    def rejection_reasons(self, filter_name: str) -> pd.DataFrame:
        """Breakdown of *why* a specific filter rejected signals --
        useful for tuning a filter's parameters."""
        df = self.to_dataframe()
        df = df[(df["filter_name"] == filter_name) & (df["outcome"] == "FAIL")]
        if df.empty:
            return pd.DataFrame(columns=["reason", "count"])
        return df["reason"].value_counts().rename_axis("reason").reset_index(name="count")
