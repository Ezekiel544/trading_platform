"""
The one contract every strategy in the platform follows.

A strategy answers exactly one question: given candles + indicators,
should it return BUY, SELL, or NO SIGNAL -- with a confidence score and
an explanation. It never touches brokers, execution, backtesting, or
storage; those are entirely separate modules downstream.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime, timezone
from typing import Any, ClassVar

import pandas as pd

from .confidence import ConfidenceScorer
from .models import ConfidenceComponent, Signal, SignalDirection, StrategyCategory, StrategyMetadata
from .validation import validate_strategy_inputs


class Strategy(ABC):
    """Subclasses must set the class-level metadata attributes and
    implement `generate_signal` + `calculate_confidence`.

    `required_indicators` declares indicator specs like:
        [{"indicator": "RSI", "params": {"period": 14}},
         {"indicator": "BOLLINGER", "params": {"period": 20, "std_mult": 2}}]
    The engine uses this to auto-compute indicators via the Indicator
    Engine before calling the strategy, and validation uses it to check
    the right columns are present and warmed up.
    """

    name: ClassVar[str]
    version: ClassVar[str] = "1.0.0"
    description: ClassVar[str] = ""
    author: ClassVar[str] = "Trading Research Platform"
    category: ClassVar[StrategyCategory] = StrategyCategory.OTHER

    default_params: ClassVar[dict[str, Any]] = {}
    required_indicators: ClassVar[list[dict]] = []
    supported_timeframes: ClassVar[list[str]] = ["M1", "M5", "M15", "M30", "H1", "H4", "D1"]
    supported_expiries: ClassVar[list[str]] = ["5m"]
    min_history_required: ClassVar[int] = 50
    typical_trade_frequency: ClassVar[str] = "medium"
    recommended_sessions: ClassVar[list[str]] = ["LONDON", "NEW_YORK"]
    supported_pairs: ClassVar[list[str]] = ["*"]

    def __init__(self, **params: Any):
        unknown = set(params) - set(self.default_params)
        if unknown:
            raise ValueError(
                f"{self.name}: unknown parameter(s) {sorted(unknown)}; "
                f"allowed: {sorted(self.default_params)}"
            )
        self.params: dict[str, Any] = {**self.default_params, **params}
        self.initialize()

    # -- standard interface ---------------------------------------------------

    def initialize(self) -> None:
        """Optional one-time setup hook, called once after params are
        merged. Default is a no-op; override to precompute anything
        derived from params (e.g. a confidence-weights table if it
        depends on other params)."""
        pass

    def validate_inputs(self, candles: pd.DataFrame, indicators: pd.DataFrame) -> None:
        """Generic validation (shape, alignment, required indicator
        columns, NaN in the decision row, minimum history). Subclasses
        needing extra checks should call `super().validate_inputs(...)`
        first, then add their own."""
        validate_strategy_inputs(
            candles, indicators, self.required_indicators, self.min_history_required
        )

    @abstractmethod
    def generate_signal(self, candles: pd.DataFrame, indicators: pd.DataFrame) -> Signal:
        """Produce the Signal for the latest candle. Implementations
        typically: read the latest row of candles/indicators, determine
        a direction, call `self.calculate_confidence(...)`, call
        `self.explain_signal(...)`, and return `self._build_signal(...)`."""
        raise NotImplementedError

    @abstractmethod
    def calculate_confidence(self, conditions: dict[str, Any]) -> tuple[float, list[ConfidenceComponent]]:
        """Rule-based confidence scoring from named conditions ->
        (score in [0, 100], contributing components). Not ML, not
        random -- a deterministic function of `conditions` and the
        strategy's configured `confidence_weights` param."""
        raise NotImplementedError

    def explain_signal(self, components: list[ConfidenceComponent]) -> list[str]:
        """Default: one human-readable reason per component that
        actually fired. Override for custom phrasing/ordering."""
        return [c.reason for c in components if c.triggered and c.points > 0]

    # -- helpers for subclasses -------------------------------------------------

    def _build_signal(
        self,
        direction: SignalDirection,
        candles: pd.DataFrame,
        confidence: float = 0.0,
        reasons: list[str] | None = None,
        confidence_breakdown: list[ConfidenceComponent] | None = None,
    ) -> Signal:
        """Assembles a Signal with the boilerplate fields (strategy
        name/version, pair/timeframe from the candle data, timestamp of
        the latest candle) filled in automatically, so subclasses only
        need to supply direction/confidence/reasons."""
        latest = candles.iloc[-1]
        return Signal(
            direction=direction,
            confidence=confidence if direction != SignalDirection.NO_SIGNAL else 0.0,
            reasons=reasons or [],
            strategy_name=self.name,
            strategy_version=self.version,
            pair=str(latest["pair"]),
            timeframe=str(latest["timeframe"]),
            timestamp=latest["timestamp"] if "timestamp" in candles.columns else datetime.now(timezone.utc),
            confidence_breakdown=confidence_breakdown or [],
            params=dict(self.params),
        )

    def no_signal(self, candles: pd.DataFrame) -> Signal:
        return self._build_signal(SignalDirection.NO_SIGNAL, candles)

    # -- metadata / introspection --------------------------------------------

    @property
    def confidence_weights(self) -> dict[str, float]:
        """Convenience accessor for the standard 'confidence_weights'
        param every built-in strategy exposes, so scoring rules are
        configurable rather than hardcoded."""
        return self.params.get("confidence_weights", {})

    def metadata(self) -> StrategyMetadata:
        return StrategyMetadata(
            name=self.name,
            version=self.version,
            description=self.description,
            author=self.author,
            category=self.category,
            required_indicators=list(self.required_indicators),
            default_params=dict(self.default_params),
            supported_timeframes=list(self.supported_timeframes),
            supported_expiries=list(self.supported_expiries),
            min_history_required=self.min_history_required,
            typical_trade_frequency=self.typical_trade_frequency,
            recommended_sessions=list(self.recommended_sessions),
            supported_pairs=list(self.supported_pairs),
        )
