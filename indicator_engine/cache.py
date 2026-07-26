"""
Caching layer for computed indicator results.

A cache entry stores not just the result, but enough fingerprint info
about the input (row count, first/last timestamp) for the engine to
cheaply decide, on the next call, whether the new input is:
  - identical            -> return cached result as-is
  - a pure extension      -> incremental update (see engine.py)
  - anything else         -> stale, recompute from scratch

Backends are pluggable (`CacheBackend`) so an in-memory cache can later
be swapped for Redis/disk without touching the engine.
"""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Optional

import pandas as pd


@dataclass
class CacheEntry:
    indicator_name: str
    params_hash: str
    result: pd.DataFrame
    row_count: int
    first_timestamp: Any
    last_timestamp: Any
    first_close: Optional[float]
    last_close: Optional[float]
    created_at: datetime


def build_cache_key(
    pair: str, timeframe: str, indicator_name: str, version: str, params: dict
) -> str:
    """Deterministic cache key. Includes indicator version so bumping an
    indicator's implementation automatically invalidates old cache
    entries instead of silently returning stale results."""
    params_repr = json.dumps(params, sort_keys=True, default=str)
    raw = f"{pair}|{timeframe}|{indicator_name}|{version}|{params_repr}"
    digest = hashlib.sha256(raw.encode()).hexdigest()[:16]
    return f"{pair}:{timeframe}:{indicator_name}:{digest}"


class CacheBackend(ABC):
    @abstractmethod
    def get(self, key: str) -> Optional[CacheEntry]:
        raise NotImplementedError

    @abstractmethod
    def set(self, key: str, entry: CacheEntry) -> None:
        raise NotImplementedError

    @abstractmethod
    def clear(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def stats(self) -> dict:
        raise NotImplementedError


class InMemoryCacheBackend(CacheBackend):
    """LRU-evicting in-memory cache. Fine for a single process; swap for
    a Redis-backed implementation of the same interface if the engine
    needs to be shared across processes/machines."""

    def __init__(self, max_entries: int = 256):
        self.max_entries = max_entries
        self._store: "OrderedDict[str, CacheEntry]" = OrderedDict()
        self._hits = 0
        self._misses = 0

    def get(self, key: str) -> Optional[CacheEntry]:
        entry = self._store.get(key)
        if entry is None:
            self._misses += 1
            return None
        self._hits += 1
        self._store.move_to_end(key)
        return entry

    def set(self, key: str, entry: CacheEntry) -> None:
        self._store[key] = entry
        self._store.move_to_end(key)
        while len(self._store) > self.max_entries:
            self._store.popitem(last=False)

    def clear(self) -> None:
        self._store.clear()
        self._hits = 0
        self._misses = 0

    def stats(self) -> dict:
        total = self._hits + self._misses
        return {
            "entries": len(self._store),
            "hits": self._hits,
            "misses": self._misses,
            "hit_rate": round(self._hits / total, 4) if total else 0.0,
        }


def make_entry(indicator_name: str, params_hash: str, df: pd.DataFrame, result: pd.DataFrame) -> CacheEntry:
    ts_col = df["timestamp"] if "timestamp" in df.columns else pd.Series(df.index)
    close_col = df["close"] if "close" in df.columns else None
    return CacheEntry(
        indicator_name=indicator_name,
        params_hash=params_hash,
        result=result,
        row_count=len(df),
        first_timestamp=ts_col.iloc[0] if len(ts_col) else None,
        last_timestamp=ts_col.iloc[-1] if len(ts_col) else None,
        first_close=float(close_col.iloc[0]) if close_col is not None and len(close_col) else None,
        last_close=float(close_col.iloc[-1]) if close_col is not None and len(close_col) else None,
        created_at=datetime.now(timezone.utc),
    )
