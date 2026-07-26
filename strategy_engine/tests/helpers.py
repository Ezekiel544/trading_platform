"""Shared helpers for strategy_engine tests."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd


def make_candles(
    n: int = 500,
    seed: int = 42,
    trend: float = 0.0,
    pair: str = "EURUSD",
    timeframe: str = "M5",
    start_price: float = 1.1000,
) -> pd.DataFrame:
    """Synthetic OHLCV candles shaped like what the Historical Data
    Engine produces (includes 'pair'/'timeframe' columns), suitable for
    feeding straight into a Strategy."""
    rng = np.random.default_rng(seed)
    steps = rng.normal(loc=trend, scale=0.0003, size=n)
    close = start_price + np.cumsum(steps)
    close = np.maximum(close, 0.01)

    open_ = np.concatenate([[close[0]], close[:-1]])
    spread = np.abs(rng.normal(0.0003, 0.0001, size=n)) + 0.00005
    high = np.maximum(open_, close) + spread
    low = np.minimum(open_, close) - spread
    volume = rng.uniform(100, 1000, size=n)

    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    timestamps = [start + timedelta(minutes=5 * i) for i in range(n)]

    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "pair": pair,
            "timeframe": timeframe,
        }
    )
