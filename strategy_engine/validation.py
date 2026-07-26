"""
Input validation shared by every strategy. A strategy's `generate_signal`
should never have to defend against malformed input -- by the time it
runs, `validate_inputs` has already guaranteed candles and indicators
are present, aligned, and NaN-free where it matters.
"""

from __future__ import annotations

from functools import lru_cache

import pandas as pd

from indicator_engine import get_indicator_class


class StrategyInputError(ValueError):
    """Raised when candles/indicators don't satisfy a strategy's
    requirements (missing columns, insufficient history, NaNs in the
    decision row, misaligned data, etc.)."""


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
    """Given a strategy's `required_indicators` spec -- a list of flat
    dicts like {"indicator": "RSI", "period": 14}, matching the exact
    format the Indicator Engine's `compute_many` expects -- return the
    column names the Indicator Engine will produce for them.

    Memoized: this is pure (same spec -> same columns), and a backtest's
    hot loop calls it once per candle for the life of a run with an
    identical spec every time -- re-instantiating indicator classes on
    every call was a measured hotspot once the Backtesting Engine's
    candle-by-candle replay put this on a tight loop."""
    return list(_expected_indicator_columns_cached(_hashable_spec(required_indicators)))


def validate_strategy_inputs(
    candles: pd.DataFrame,
    indicators: pd.DataFrame,
    required_indicators: list[dict],
    min_history_required: int,
) -> None:
    if not isinstance(candles, pd.DataFrame):
        raise StrategyInputError(f"candles must be a pandas DataFrame, got {type(candles)}")
    if not isinstance(indicators, pd.DataFrame):
        raise StrategyInputError(f"indicators must be a pandas DataFrame, got {type(indicators)}")

    required_ohlc = ("open", "high", "low", "close")
    missing_ohlc = [c for c in required_ohlc if c not in candles.columns]
    if missing_ohlc:
        raise StrategyInputError(f"candles is missing required column(s): {missing_ohlc}")

    if "pair" not in candles.columns or "timeframe" not in candles.columns:
        raise StrategyInputError(
            "candles must include 'pair' and 'timeframe' columns "
            "(as produced by the Historical Data Engine)"
        )

    if len(candles) < min_history_required:
        raise StrategyInputError(
            f"need at least {min_history_required} candles, got {len(candles)}"
        )

    if len(indicators) != len(candles):
        raise StrategyInputError(
            f"candles ({len(candles)} rows) and indicators ({len(indicators)} rows) "
            f"are misaligned -- they must cover the exact same candles"
        )

    expected_cols = expected_indicator_columns(required_indicators)
    missing_indicator_cols = [c for c in expected_cols if c not in indicators.columns]
    if missing_indicator_cols:
        raise StrategyInputError(
            f"indicators is missing required column(s): {missing_indicator_cols}. "
            f"Required indicators: {required_indicators}"
        )

    # The strategy only ever makes a decision off the LATEST row, so
    # that row (and it alone) must be fully populated -- earlier NaNs
    # during an indicator's warmup period are expected and fine.
    if expected_cols:
        latest = indicators[expected_cols].iloc[-1]
        nan_cols = latest[latest.isna()].index.tolist()
        if nan_cols:
            raise StrategyInputError(
                f"latest row has NaN in required indicator column(s): {nan_cols}. "
                f"This usually means not enough history has been provided for "
                f"these indicators to warm up."
            )

    for col in required_ohlc:
        if candles[col].isna().any():
            raise StrategyInputError(f"candles column '{col}' contains NaN values")

    if "timestamp" in candles.columns and not candles["timestamp"].is_monotonic_increasing:
        raise StrategyInputError("candles must be sorted ascending by timestamp")
