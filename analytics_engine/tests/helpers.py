"""Shared test helpers for analytics_engine tests."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd


def make_candles(n=500, seed=42, trend=0.0, pair="EURUSD", timeframe="M5", start_price=1.1000):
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
    return pd.DataFrame({
        "timestamp": timestamps, "open": open_, "high": high, "low": low, "close": close,
        "volume": volume, "pair": pair, "timeframe": timeframe,
    })


def make_trades_df(
    n=60, start=None, outcomes=None, strategy_name="MACD_CROSS", pair="EURUSD",
    session="LONDON", confidence=75.0, hour=9,
):
    start = start or datetime(2024, 1, 1, tzinfo=timezone.utc)
    if outcomes is None:
        outcomes = (["WIN", "LOSS"] * ((n // 2) + 1))[:n]
    n = len(outcomes)
    rows = []
    for i, outcome in enumerate(outcomes):
        entry = start + timedelta(days=i)
        rows.append({
            "trade_id": f"t{i}", "strategy_name": strategy_name, "strategy_version": "1.0.0",
            "filter_configuration": [], "pair": pair, "timeframe": "M5",
            "signal_timestamp": entry - timedelta(minutes=5), "entry_time": entry,
            "entry_price": 1.10, "expiry_candles": 5, "exit_time": entry + timedelta(minutes=25),
            "exit_price": 1.101 if outcome == "WIN" else 1.099, "direction": "BUY", "outcome": outcome,
            "confidence": confidence, "confidence_breakdown": [{"name": "x", "points": 10, "reason": "r", "triggered": True}],
            "filter_results": [], "indicators_at_entry": {"rsi_14": 55.0},
            "market_session": session, "weekday": entry.weekday(), "hour": hour,
            "market_state": "TRENDING", "volatility": 0.001, "trend_strength": 30.0, "params": {},
        })
    return pd.DataFrame(rows)
