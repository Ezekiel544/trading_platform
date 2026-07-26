"""Shared helpers for filter_engine tests."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from strategy_engine import Signal, SignalDirection


def make_candles(
    n: int = 400,
    seed: int = 42,
    trend: float = 0.0,
    pair: str = "EURUSD",
    timeframe: str = "M5",
    start_price: float = 1.1000,
) -> pd.DataFrame:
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


def make_signal(
    candles: pd.DataFrame,
    direction: SignalDirection = SignalDirection.BUY,
    confidence: float = 80.0,
    strategy_name: str = "TEST_STRATEGY",
) -> Signal:
    latest = candles.iloc[-1]
    return Signal(
        direction=direction,
        confidence=confidence if direction != SignalDirection.NO_SIGNAL else 0.0,
        reasons=["synthetic test reason"] if direction != SignalDirection.NO_SIGNAL else [],
        strategy_name=strategy_name,
        strategy_version="1.0.0",
        pair=str(latest["pair"]),
        timeframe=str(latest["timeframe"]),
        timestamp=latest["timestamp"],
    )
