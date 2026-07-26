"""Shared test helpers for paper_trading_engine tests."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd


def make_candles(n=300, seed=42, trend=0.0, pair="EURUSD", timeframe="M5", start_price=1.1000, start_time=None):
    rng = np.random.default_rng(seed)
    steps = rng.normal(loc=trend, scale=0.0003, size=n)
    close = start_price + np.cumsum(steps)
    close = np.maximum(close, 0.01)
    open_ = np.concatenate([[close[0]], close[:-1]])
    spread = np.abs(rng.normal(0.0003, 0.0001, size=n)) + 0.00005
    high = np.maximum(open_, close) + spread
    low = np.minimum(open_, close) - spread
    volume = rng.uniform(100, 1000, size=n)
    start = start_time or datetime(2024, 1, 1, tzinfo=timezone.utc)
    timestamps = [start + timedelta(minutes=5 * i) for i in range(n)]
    return pd.DataFrame({
        "timestamp": timestamps, "open": open_, "high": high, "low": low, "close": close,
        "volume": volume, "pair": pair, "timeframe": timeframe,
    })


def make_seed_and_live(seed_n=300, live_n=300, seed_seed=1, live_seed=2, trend=0.00001, pair="EURUSD"):
    """A seed history plus a chronologically-continuing live stream --
    the standard fixture shape for paper trading tests."""
    seed = make_candles(seed_n, seed=seed_seed, trend=trend, pair=pair)
    live = make_candles(live_n, seed=live_seed, trend=trend, pair=pair)
    live["timestamp"] = [seed["timestamp"].iloc[-1] + timedelta(minutes=5 * (i + 1)) for i in range(len(live))]
    return seed, live
