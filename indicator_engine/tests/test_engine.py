"""Tests for the IndicatorEngine: cache hit/miss behavior, incremental
updates producing the same result as a full recompute, and batch
computation via compute_many."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from indicator_engine import IndicatorEngine, InMemoryCacheBackend

from .helpers import make_ohlcv


@pytest.fixture
def engine():
    return IndicatorEngine(cache_backend=InMemoryCacheBackend(max_entries=16))


def test_cache_miss_then_hit(engine):
    df = make_ohlcv(200)
    r1 = engine.compute(df, "RSI", pair="EURUSD", timeframe="M5", period=14)
    stats_after_first = engine.cache_stats()
    assert stats_after_first["misses"] == 1
    assert stats_after_first["hits"] == 0

    r2 = engine.compute(df, "RSI", pair="EURUSD", timeframe="M5", period=14)
    stats_after_second = engine.cache_stats()
    assert stats_after_second["hits"] == 1
    pd.testing.assert_frame_equal(r1, r2)


def test_incremental_update_matches_full_recompute(engine):
    full_df = make_ohlcv(600)
    initial_df = full_df.iloc[:500].reset_index(drop=True)

    # Prime the cache with the first 500 candles.
    engine.compute(initial_df, "EMA", pair="EURUSD", timeframe="M5", period=20)

    # "New candles arrive": call again with the full 600-row series,
    # which is a pure extension of what's cached.
    incremental_result = engine.compute(full_df, "EMA", pair="EURUSD", timeframe="M5", period=20)

    # Ground truth: compute EMA fresh on the full series with no cache.
    fresh_engine = IndicatorEngine(cache_backend=InMemoryCacheBackend())
    full_result = fresh_engine.compute(full_df, "EMA", pair="EURUSD", timeframe="M5", period=20)

    pd.testing.assert_frame_equal(
        incremental_result.reset_index(drop=True),
        full_result.reset_index(drop=True),
        check_exact=False,
        atol=1e-9,
    )


def test_incremental_update_is_cheaper_than_full_recompute(engine):
    """Sanity check that the incremental path doesn't silently degrade
    into a full recompute for a large history + small extension."""
    full_df = make_ohlcv(20_000)
    initial_df = full_df.iloc[:19_950].reset_index(drop=True)

    engine.compute(initial_df, "SMA", pair="EURUSD", timeframe="M1", period=20)

    # Monkey-patch to detect how many rows _compute is actually asked
    # to process on the incremental call.
    from indicator_engine.indicators.trend import SMA

    seen_lengths = []
    original = SMA._compute

    def spy(self, df):
        seen_lengths.append(len(df))
        return original(self, df)

    SMA._compute = spy
    try:
        engine.compute(full_df, "SMA", pair="EURUSD", timeframe="M1", period=20)
    finally:
        SMA._compute = original

    assert seen_lengths, "incremental path never called _compute"
    assert seen_lengths[-1] < len(full_df), (
        "incremental update recomputed the whole series instead of a "
        "trailing window"
    )


def test_stale_cache_triggers_full_recompute(engine):
    df_a = make_ohlcv(300, seed=1)
    df_b = make_ohlcv(300, seed=2)  # different data, same shape

    r1 = engine.compute(df_a, "RSI", pair="EURUSD", timeframe="M5", period=14)
    r2 = engine.compute(df_b, "RSI", pair="EURUSD", timeframe="M5", period=14)

    assert not r1["rsi_14"].equals(r2["rsi_14"])


def test_different_params_get_different_cache_entries(engine):
    df = make_ohlcv(300)
    engine.compute(df, "EMA", pair="EURUSD", timeframe="M5", period=10)
    engine.compute(df, "EMA", pair="EURUSD", timeframe="M5", period=50)
    assert engine.cache_stats()["entries"] == 2


def test_compute_many_returns_all_columns_side_by_side(engine):
    df = make_ohlcv(300)
    result = engine.compute_many(
        df,
        [
            {"indicator": "RSI", "period": 14},
            {"indicator": "EMA", "period": 20},
            {"indicator": "MACD"},
        ],
        pair="EURUSD",
        timeframe="M5",
    )
    assert set(["rsi_14", "ema_20", "macd_line", "macd_signal", "macd_histogram"]).issubset(
        result.columns
    )
    assert len(result) == len(df)


def test_no_pair_timeframe_means_no_caching(engine):
    df = make_ohlcv(200)
    engine.compute(df, "RSI", period=14)  # no pair/timeframe given
    assert engine.cache_stats()["entries"] == 0


def test_clear_cache(engine):
    df = make_ohlcv(200)
    engine.compute(df, "RSI", pair="EURUSD", timeframe="M5", period=14)
    assert engine.cache_stats()["entries"] == 1
    engine.clear_cache()
    assert engine.cache_stats()["entries"] == 0
    assert engine.cache_stats()["hits"] == 0
