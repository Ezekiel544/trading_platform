"""
Input validation shared by every indicator. Kept separate from `base.py`
so validation rules can evolve (e.g. add gap-detection, session checks)
without touching the Indicator contract itself.
"""

from __future__ import annotations

import pandas as pd


class IndicatorInputError(ValueError):
    """Raised when a DataFrame doesn't satisfy an indicator's requirements."""


def validate_ohlcv(
    df: pd.DataFrame,
    required_columns: tuple[str, ...],
    min_rows: int,
) -> None:
    if not isinstance(df, pd.DataFrame):
        raise IndicatorInputError(f"expected a pandas DataFrame, got {type(df)}")

    missing = [c for c in required_columns if c not in df.columns]
    if missing:
        raise IndicatorInputError(
            f"input is missing required column(s): {missing}. "
            f"Available columns: {list(df.columns)}"
        )

    if len(df) < min_rows:
        raise IndicatorInputError(
            f"need at least {min_rows} candles, got {len(df)}. "
            f"Fetch more history from the Historical Data Engine first."
        )

    for col in required_columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise IndicatorInputError(
                f"column '{col}' must be numeric, got dtype {df[col].dtype}"
            )
        if df[col].isna().any():
            raise IndicatorInputError(
                f"column '{col}' contains NaN values -- clean or "
                f"forward-fill gaps before computing indicators"
            )

    if "timestamp" in df.columns and not df["timestamp"].is_monotonic_increasing:
        raise IndicatorInputError(
            "candles must be sorted ascending by timestamp"
        )
