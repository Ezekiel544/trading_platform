"""Shared helpers for indicator_engine tests."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd


def make_ohlcv(n: int = 500, seed: int = 42, trend: float = 0.0, start_price: float = 100.0) -> pd.DataFrame:
    """Deterministic synthetic OHLCV series with a mild random walk plus
    optional linear trend, wide enough (via intrabar noise) to produce
    sane, non-degenerate high/low/close relationships."""
    rng = np.random.default_rng(seed)
    n_steps = rng.normal(loc=trend, scale=0.5, size=n)
    close = start_price + np.cumsum(n_steps)
    close = np.maximum(close, 1.0)  # keep strictly positive

    open_ = np.concatenate([[close[0]], close[:-1]])
    intrabar = np.abs(rng.normal(loc=0.3, scale=0.15, size=n)) + 0.05
    high = np.maximum(open_, close) + intrabar
    low = np.minimum(open_, close) - intrabar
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
        }
    )
