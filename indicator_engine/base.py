"""
Base contract every indicator in the platform must follow.

Design goals:
  - One consistent shape: every indicator takes an OHLCV DataFrame in,
    returns a DataFrame of named output columns out, aligned on the
    same index. Strategies never need to know HOW an indicator is
    computed, only its `output_columns`.
  - Declarative metadata (name, category, params, required columns) so
    the engine can validate, cache, and introspect indicators generically
    without special-casing each one.
  - `warmup_periods` lets the engine know how much trailing history is
    needed to produce numerically correct values for the *newest* rows
    only -- this is what makes incremental updates cheap (see engine.py).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, ClassVar

import pandas as pd

from .validation import validate_ohlcv


@dataclass(frozen=True)
class IndicatorMetadata:
    name: str
    category: str
    version: str
    description: str
    params: dict[str, Any]
    output_columns: list[str]
    required_columns: tuple[str, ...]
    warmup_periods: int


class Indicator(ABC):
    """Base class for all indicators.

    Subclasses must set the class-level attributes (`name`, `category`,
    `default_params`, `required_columns`) and implement `_compute`.
    """

    name: ClassVar[str]
    category: ClassVar[str]
    version: ClassVar[str] = "1.0.0"
    description: ClassVar[str] = ""
    default_params: ClassVar[dict[str, Any]] = field(default_factory=dict)
    required_columns: ClassVar[tuple[str, ...]] = ("close",)

    def __init__(self, **params: Any):
        unknown = set(params) - set(self.default_params)
        if unknown:
            raise ValueError(
                f"{self.name}: unknown parameter(s) {sorted(unknown)}; "
                f"allowed: {sorted(self.default_params)}"
            )
        self.params: dict[str, Any] = {**self.default_params, **params}
        self._validate_params()

    # -- validation ---------------------------------------------------------

    def _validate_params(self) -> None:
        """Generic sanity checks. Subclasses can extend by calling
        super()._validate_params() first, then adding indicator-specific
        rules (e.g. fast period < slow period for MACD)."""
        for key, value in self.params.items():
            if isinstance(value, bool):
                continue
            if isinstance(value, (int, float)) and any(
                token in key for token in ("period", "length", "window", "displacement")
            ):
                if value <= 0:
                    raise ValueError(
                        f"{self.name}: parameter '{key}' must be positive, got {value}"
                    )
                if isinstance(value, float) and not value.is_integer():
                    raise ValueError(
                        f"{self.name}: parameter '{key}' must be a whole number, got {value}"
                    )

    # -- metadata / introspection --------------------------------------------

    @property
    @abstractmethod
    def output_columns(self) -> list[str]:
        """Column names this indicator produces, e.g. ['rsi_14']."""
        raise NotImplementedError

    @property
    def warmup_periods(self) -> int:
        """Minimum trailing candles needed before outputs are numerically
        trustworthy. Default heuristic: 5x the largest period-like
        parameter, floor 30. Indicators with exact requirements (e.g.
        Ichimoku's senkou_b + displacement) should override this."""
        numeric_params = [
            v for v in self.params.values() if isinstance(v, (int, float)) and not isinstance(v, bool)
        ]
        if not numeric_params:
            return 30
        return max(30, int(max(numeric_params) * 5))

    def metadata(self) -> IndicatorMetadata:
        return IndicatorMetadata(
            name=self.name,
            category=self.category,
            version=self.version,
            description=self.description,
            params=dict(self.params),
            output_columns=self.output_columns,
            required_columns=self.required_columns,
            warmup_periods=self.warmup_periods,
        )

    # -- computation ----------------------------------------------------------

    @abstractmethod
    def _compute(self, df: pd.DataFrame) -> pd.DataFrame:
        """Do the actual math. `df` is guaranteed to already contain
        `required_columns` and be sorted ascending by timestamp.
        Must return a DataFrame indexed identically to `df`, with
        exactly `output_columns` as columns."""
        raise NotImplementedError

    def compute(self, df: pd.DataFrame) -> pd.DataFrame:
        """Public entry point: validates input, computes, and checks the
        contract (right columns, right index) before returning."""
        validate_ohlcv(df, self.required_columns, min_rows=self.warmup_periods)
        result = self._compute(df)

        if list(result.columns) != self.output_columns:
            raise RuntimeError(
                f"{self.name}._compute() returned columns {list(result.columns)}, "
                f"expected {self.output_columns}"
            )
        if len(result) != len(df):
            raise RuntimeError(
                f"{self.name}._compute() returned {len(result)} rows for "
                f"{len(df)} input rows"
            )
        result.index = df.index
        return result
