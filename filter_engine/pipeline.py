"""
FilterPipeline: runs every configured filter against a Signal, in
order, stopping at the first FAIL (matching the platform's example
pipeline: Trend Filter PASS -> ATR Filter PASS -> Session Filter PASS
-> Strong Trend Skip FAIL -> Reject). Each filter's
`confidence_contribution` adjusts the signal's confidence along the
way, and the whole run is recorded to `FilterAnalytics` for later
reporting.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional, Sequence

import pandas as pd

from indicator_engine import IndicatorEngine
from strategy_engine import Signal, SignalDirection

from .analytics import FilterAnalytics
from .base import Filter
from .models import FilterOutcome, FilterResult
from .registry import get_filter_class, list_filters


@dataclass
class PipelineResult:
    original_signal: Signal
    final_signal: Signal  # same as original but with confidence adjusted by all filters that ran
    accepted: bool
    filter_results: list[FilterResult] = field(default_factory=list)
    rejected_by: Optional[str] = None

    def rejection_report(self) -> dict:
        """The structured "Signal Rejected" report described in the
        platform spec: reason, the rejecting filter's own confidence in
        its decision, and its detailed explanation."""
        if self.accepted:
            return {}
        failing = self.filter_results[-1]
        return {
            "rejected": True,
            "reason": failing.filter_name,
            "confidence": failing.score,
            "explanation": failing.explanation,
        }

    def to_dict(self) -> dict:
        return {
            "accepted": self.accepted,
            "rejected_by": self.rejected_by,
            "original_confidence": self.original_signal.confidence,
            "final_confidence": self.final_signal.confidence,
            "filter_results": [r.to_dict() for r in self.filter_results],
        }


class FilterPipeline:
    def __init__(
        self,
        filter_names: Optional[Sequence[str]] = None,
        filter_params: Optional[dict[str, dict]] = None,
        indicator_engine: Optional[IndicatorEngine] = None,
        analytics: Optional[FilterAnalytics] = None,
    ):
        """
        filter_names: which filters to run, in order. None = every
        registered filter, in alphabetical (registry) order.
        filter_params: optional {filter_name: {param: value}} overrides.
        """
        names = list(filter_names) if filter_names is not None else list_filters()
        filter_params = filter_params or {}
        self.filters: list[Filter] = [
            get_filter_class(name)(**filter_params.get(name, {})) for name in names
        ]
        self.indicator_engine = indicator_engine or IndicatorEngine()
        self.analytics = analytics or FilterAnalytics()

    def run(
        self,
        candles: pd.DataFrame,
        signal: Signal,
        indicators: Optional[pd.DataFrame] = None,
        pair: Optional[str] = None,
        timeframe: Optional[str] = None,
    ) -> PipelineResult:
        # NO_SIGNAL never needs filtering -- nothing to accept or reject.
        if signal.direction == SignalDirection.NO_SIGNAL:
            return PipelineResult(original_signal=signal, final_signal=signal, accepted=True)

        pair = pair or signal.pair
        timeframe = timeframe or signal.timeframe

        results: list[FilterResult] = []
        confidence = signal.confidence
        accepted = True
        rejected_by: Optional[str] = None

        for filt in self.filters:
            filt_indicators = self._ensure_indicators(filt, candles, indicators, pair, timeframe)
            filt.validate_inputs(candles, filt_indicators, signal)
            result = filt.evaluate(candles, filt_indicators, signal)
            results.append(result)
            self.analytics.record(signal, result)

            confidence = max(0.0, min(100.0, confidence + result.confidence_contribution))

            if result.outcome == FilterOutcome.FAIL:
                accepted = False
                rejected_by = filt.name
                break  # sequential pipeline stops at the first rejection

        final_signal = replace(signal, confidence=confidence)
        return PipelineResult(
            original_signal=signal,
            final_signal=final_signal,
            accepted=accepted,
            filter_results=results,
            rejected_by=rejected_by,
        )

    def run_batch(self, candles: pd.DataFrame, signals: Sequence[Signal], **kwargs) -> list[PipelineResult]:
        return [self.run(candles, sig, **kwargs) for sig in signals]

    # -- internals ------------------------------------------------------------

    def _ensure_indicators(
        self,
        filt: Filter,
        candles: pd.DataFrame,
        indicators: Optional[pd.DataFrame],
        pair: Optional[str],
        timeframe: Optional[str],
    ) -> pd.DataFrame:
        needed = filt.required_indicators
        if not needed:
            return indicators if indicators is not None else pd.DataFrame(index=candles.index)

        computed = self.indicator_engine.compute_many(candles, needed, pair=pair, timeframe=timeframe)
        if indicators is not None:
            missing_cols = [c for c in computed.columns if c not in indicators.columns]
            if missing_cols:
                return pd.concat([indicators, computed[missing_cols]], axis=1)
            return indicators
        return computed
