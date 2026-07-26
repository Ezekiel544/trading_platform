"""
Input validation shared by every filter. By the time `evaluate()` runs,
candles/indicators/signal are guaranteed present, aligned, and
NaN-free where it matters -- filters never defend against malformed
input themselves.
"""

from __future__ import annotations

from functools import lru_cache

import pandas as pd

from indicator_engine import get_indicator_class
from strategy_engine import Signal


class FilterInputError(ValueError):
    """Raised when candles/indicators/signal don't satisfy a filter's
    requirements."""


def _hashable_spec(required_indicators: list[dict]) -> tuple:
    return tuple(tuple(sorted(spec.items())) for spec in required_indicators)


@lru_cache(maxsize=2048)
def _expected_indicator_columns_cached(hashable_spec: tuple) -> tuple[str, ...]:
    columns: list[str] = []
    for spec_items in hashable_spec:
        spec = dict(spec_items)
        indicator_name = spec.pop("indicator")
        cls = get_indicator_class(indicator_name)
        instance = cls(**spec)
        columns.extend(instance.output_columns)
    return tuple(columns)


def expected_indicator_columns(required_indicators: list[dict]) -> list[str]:
    """Memoized for the same reason as strategy_engine's copy of this
    function: pure given the spec, and called once per candle in a
    backtest's hot loop with an identical spec every time."""
    return list(_expected_indicator_columns_cached(_hashable_spec(required_indicators)))


def validate_filter_inputs(
    candles: pd.DataFrame,
    indicators: pd.DataFrame,
    signal: Signal,
    required_indicators: list[dict],
    min_history_required: int,
) -> None:
    if not isinstance(candles, pd.DataFrame):
        raise FilterInputError(f"candles must be a pandas DataFrame, got {type(candles)}")
    if not isinstance(indicators, pd.DataFrame):
        raise FilterInputError(f"indicators must be a pandas DataFrame, got {type(indicators)}")
    if not isinstance(signal, Signal):
        raise FilterInputError(f"signal must be a strategy_engine Signal, got {type(signal)}")

    required_ohlc = ("open", "high", "low", "close")
    missing_ohlc = [c for c in required_ohlc if c not in candles.columns]
    if missing_ohlc:
        raise FilterInputError(f"candles is missing required column(s): {missing_ohlc}")

    if len(candles) < min_history_required:
        raise FilterInputError(
            f"need at least {min_history_required} candles, got {len(candles)}"
        )

    if len(indicators) != len(candles):
        raise FilterInputError(
            f"candles ({len(candles)} rows) and indicators ({len(indicators)} rows) are misaligned"
        )

    expected_cols = expected_indicator_columns(required_indicators)
    missing_indicator_cols = [c for c in expected_cols if c not in indicators.columns]
    if missing_indicator_cols:
        raise FilterInputError(
            f"indicators is missing required column(s): {missing_indicator_cols}. "
            f"Required indicators: {required_indicators}"
        )

    if expected_cols:
        latest = indicators[expected_cols].iloc[-1]
        nan_cols = latest[latest.isna()].index.tolist()
        if nan_cols:
            raise FilterInputError(
                f"latest row has NaN in required indicator column(s): {nan_cols} -- "
                f"not enough history for these indicators to warm up"
            )

    for col in required_ohlc:
        if candles[col].isna().any():
            raise FilterInputError(f"candles column '{col}' contains NaN values")

    if "timestamp" in candles.columns and not candles["timestamp"].is_monotonic_increasing:
        raise FilterInputError("candles must be sorted ascending by timestamp")
