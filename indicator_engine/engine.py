"""
IndicatorEngine: the single entry point strategies use to get indicator
values. Consumes DataFrames straight from
`HistoricalDataEngine.get_candles(...)` -- no broker or strategy
awareness whatsoever.

Caching + incremental updates, in plain terms:
  - Every (pair, timeframe, indicator, params) combination gets a cache
    entry keyed by a hash of those, plus a fingerprint of the input
    (row count + first/last timestamp).
  - Same input as last time -> return the cached result, no recompute.
  - Same *prefix* plus new rows appended (the normal "a new candle just
    closed" case) -> only recompute a small trailing window (the
    indicator's `warmup_periods`) and splice the new rows onto the
    cached result, instead of recomputing all history.
  - Anything else (shrunk, reordered, gaps, different data entirely) ->
    treated as stale, full recompute.
"""

from __future__ import annotations

from typing import Any, Optional

import pandas as pd

from .base import Indicator
from .cache import CacheBackend, InMemoryCacheBackend, build_cache_key, make_entry, CacheEntry
from .registry import get_indicator_class


class IndicatorEngine:
    def __init__(self, cache_backend: Optional[CacheBackend] = None, cache_enabled: bool = True):
        self.cache = cache_backend or InMemoryCacheBackend()
        self.cache_enabled = cache_enabled

    # -- public API -----------------------------------------------------------

    def compute(
        self,
        df: pd.DataFrame,
        indicator_name: str,
        pair: Optional[str] = None,
        timeframe: Optional[str] = None,
        use_cache: bool = True,
        **params: Any,
    ) -> pd.DataFrame:
        """Compute one indicator over `df`. If `pair`/`timeframe` are
        given (and caching is enabled), results are cached and later
        calls with extended `df` reuse/extend the cache instead of
        recomputing from scratch."""
        indicator_cls = get_indicator_class(indicator_name)
        indicator = indicator_cls(**params)

        cache_key = None
        if use_cache and self.cache_enabled and pair and timeframe:
            cache_key = build_cache_key(pair, timeframe, indicator.name, indicator.version, indicator.params)
            entry = self.cache.get(cache_key)
            if entry is not None:
                relation = self._relate(df, entry)
                if relation == "same":
                    return entry.result.copy()
                if relation == "extension":
                    result = self._incremental_update(indicator, df, entry)
                    self.cache.set(cache_key, make_entry(indicator.name, cache_key, df, result))
                    return result.copy()
                # relation == "stale" -> fall through to full recompute

        result = indicator.compute(df)
        if cache_key is not None:
            self.cache.set(cache_key, make_entry(indicator.name, cache_key, df, result))
        return result

    def compute_many(
        self,
        df: pd.DataFrame,
        specs: list[dict],
        pair: Optional[str] = None,
        timeframe: Optional[str] = None,
        use_cache: bool = True,
    ) -> pd.DataFrame:
        """Batch-compute several indicators and return them side-by-side.

        `specs` is a list of dicts like:
            [{"indicator": "RSI", "period": 14},
             {"indicator": "EMA", "period": 50}]
        """
        pieces = []
        for spec in specs:
            spec = dict(spec)
            indicator_name = spec.pop("indicator")
            piece = self.compute(
                df, indicator_name, pair=pair, timeframe=timeframe, use_cache=use_cache, **spec
            )
            pieces.append(piece)
        return pd.concat(pieces, axis=1)

    def clear_cache(self) -> None:
        self.cache.clear()

    def cache_stats(self) -> dict:
        return self.cache.stats()

    # -- internals ------------------------------------------------------------

    @staticmethod
    def _timestamps(df: pd.DataFrame):
        if "timestamp" in df.columns:
            return df["timestamp"]
        return pd.Series(df.index)

    @staticmethod
    def _closes_match(a: Optional[float], b: Optional[float]) -> bool:
        # If either side has no close data to compare, don't let that
        # block a match (falls back to timestamp-only comparison).
        if a is None or b is None:
            return True
        return abs(a - b) < 1e-9

    def _relate(self, df: pd.DataFrame, entry: CacheEntry) -> str:
        """Classify the relationship between `df` and what's cached:
        'same', 'extension', or 'stale'.

        Timestamps alone aren't a safe fingerprint -- two different
        price series could coincidentally share a timestamp range (e.g.
        a data correction/restatement) -- so this also checks the first
        and last close price as a cheap content check."""
        ts = self._timestamps(df)
        close = df["close"] if "close" in df.columns else None

        if len(df) == entry.row_count:
            if (
                len(ts)
                and ts.iloc[0] == entry.first_timestamp
                and ts.iloc[-1] == entry.last_timestamp
                and self._closes_match(close.iloc[0] if close is not None else None, entry.first_close)
                and self._closes_match(close.iloc[-1] if close is not None else None, entry.last_close)
            ):
                return "same"
            return "stale"

        if len(df) > entry.row_count and entry.row_count > 0:
            boundary_close = close.iloc[entry.row_count - 1] if close is not None else None
            if (
                ts.iloc[0] == entry.first_timestamp
                and ts.iloc[entry.row_count - 1] == entry.last_timestamp
                and self._closes_match(close.iloc[0] if close is not None else None, entry.first_close)
                and self._closes_match(boundary_close, entry.last_close)
            ):
                return "extension"

        return "stale"

    def _incremental_update(self, indicator: Indicator, df: pd.DataFrame, entry: CacheEntry) -> pd.DataFrame:
        warmup = indicator.warmup_periods
        new_row_count = len(df) - entry.row_count
        tail_start = max(0, entry.row_count - warmup)
        tail_df = df.iloc[tail_start:].reset_index(drop=True)

        # Not enough trailing history for a windowed recompute (rare,
        # e.g. warmup >= whole dataset) -- fall back to full recompute.
        if len(tail_df) < warmup:
            return indicator.compute(df)

        tail_result = indicator.compute(tail_df)
        new_rows = tail_result.iloc[-new_row_count:]
        new_rows.index = df.index[-new_row_count:]

        combined = pd.concat([entry.result, new_rows])
        combined = combined[~combined.index.duplicated(keep="last")]
        return combined
