"""
The one contract every filter follows.

A filter looks at a Signal (produced by the Strategy Engine) plus the
same candles/indicators the strategy used, and decides PASS or FAIL.
It never generates signals, never touches brokers, and never runs a
backtest -- it only validates what already exists.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, ClassVar

import pandas as pd

from strategy_engine import Signal

from .models import FilterMetadata, FilterResult
from .validation import validate_filter_inputs


class Filter(ABC):
    """Subclasses must set the class-level metadata attributes and
    implement `evaluate`.

    `required_indicators` follows the exact same flat-spec format as
    Strategy.required_indicators, e.g.
        [{"indicator": "ADX", "period": 14}]
    """

    name: ClassVar[str]
    version: ClassVar[str] = "1.0.0"
    description: ClassVar[str] = ""

    default_params: ClassVar[dict[str, Any]] = {}
    dependencies: ClassVar[list[str]] = []  # other filter names this one is conceptually related to / expected to run alongside
    supported_timeframes: ClassVar[list[str]] = ["M1", "M5", "M15", "M30", "H1", "H4", "D1"]
    supported_pairs: ClassVar[list[str]] = ["*"]
    min_history_required: ClassVar[int] = 30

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
        """Optional one-time setup hook. Default: no-op."""
        pass

    @property
    def required_indicators(self) -> list[dict]:
        """Default: none. Override (typically as a @property reading
        self.params, so custom periods change the indicator spec) for
        filters that need indicator data."""
        return []

    def validate_inputs(self, candles: pd.DataFrame, indicators: pd.DataFrame, signal: Signal) -> None:
        """Generic validation (shape, alignment, required indicator
        columns, NaN in the decision row, minimum history). Extend with
        `super().validate_inputs(...)` for filter-specific checks."""
        validate_filter_inputs(
            candles, indicators, signal, self.required_indicators, self.min_history_required
        )

    @abstractmethod
    def evaluate(self, candles: pd.DataFrame, indicators: pd.DataFrame, signal: Signal) -> FilterResult:
        """Decide PASS or FAIL for this signal. Must return a fully
        formed FilterResult (reason, score, confidence_contribution,
        explanation)."""
        raise NotImplementedError

    def explain(self, result: FilterResult) -> list[str]:
        """Default: the explanation already attached to the result.
        Override for custom formatting."""
        return list(result.explanation)

    def metadata(self) -> FilterMetadata:
        return FilterMetadata(
            name=self.name,
            version=self.version,
            description=self.description,
            default_params=dict(self.default_params),
            required_indicators=list(self.required_indicators),
            dependencies=list(self.dependencies),
            supported_timeframes=list(self.supported_timeframes),
            supported_pairs=list(self.supported_pairs),
        )
