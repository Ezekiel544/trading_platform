"""Tests for the cache layer in isolation (no indicator computation)."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from indicator_engine.cache import InMemoryCacheBackend, CacheEntry, build_cache_key


def _dummy_entry(n=10) -> CacheEntry:
    return CacheEntry(
        indicator_name="RSI",
        params_hash="abc",
        result=pd.DataFrame({"rsi_14": range(n)}),
        row_count=n,
        first_timestamp=datetime(2024, 1, 1, tzinfo=timezone.utc),
        last_timestamp=datetime(2024, 1, 2, tzinfo=timezone.utc),
        first_close=100.0,
        last_close=105.0,
        created_at=datetime.now(timezone.utc),
    )


def test_set_and_get_roundtrip():
    cache = InMemoryCacheBackend()
    entry = _dummy_entry()
    cache.set("key1", entry)
    fetched = cache.get("key1")
    assert fetched is entry


def test_get_missing_key_returns_none_and_counts_as_miss():
    cache = InMemoryCacheBackend()
    assert cache.get("nope") is None
    assert cache.stats()["misses"] == 1
    assert cache.stats()["hits"] == 0


def test_lru_eviction():
    cache = InMemoryCacheBackend(max_entries=3)
    for i in range(5):
        cache.set(f"key{i}", _dummy_entry())
    # only the 3 most recently inserted should remain
    assert cache.stats()["entries"] == 3
    assert cache.get("key0") is None
    assert cache.get("key1") is None
    assert cache.get("key4") is not None


def test_lru_access_refreshes_recency():
    cache = InMemoryCacheBackend(max_entries=2)
    cache.set("a", _dummy_entry())
    cache.set("b", _dummy_entry())
    cache.get("a")  # touch "a" so it's no longer the least-recently-used
    cache.set("c", _dummy_entry())  # should evict "b", not "a"
    assert cache.get("a") is not None
    assert cache.get("b") is None


def test_clear_resets_everything():
    cache = InMemoryCacheBackend()
    cache.set("a", _dummy_entry())
    cache.get("a")
    cache.get("missing")
    cache.clear()
    stats = cache.stats()
    assert stats == {"entries": 0, "hits": 0, "misses": 0, "hit_rate": 0.0}


def test_build_cache_key_is_deterministic_and_param_sensitive():
    k1 = build_cache_key("EURUSD", "M5", "RSI", "1.0.0", {"period": 14})
    k2 = build_cache_key("EURUSD", "M5", "RSI", "1.0.0", {"period": 14})
    k3 = build_cache_key("EURUSD", "M5", "RSI", "1.0.0", {"period": 21})
    assert k1 == k2
    assert k1 != k3


def test_build_cache_key_is_version_sensitive():
    k1 = build_cache_key("EURUSD", "M5", "RSI", "1.0.0", {"period": 14})
    k2 = build_cache_key("EURUSD", "M5", "RSI", "2.0.0", {"period": 14})
    assert k1 != k2
