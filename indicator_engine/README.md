# Indicator Engine

The sole source of technical indicators for every strategy in the
platform. Consumes DataFrames directly from
`HistoricalDataEngine.get_candles(...)`. Knows nothing about brokers,
strategies, or backtesting — it only turns OHLCV data into indicator
values, fast, and caches the result.

## Layout

```
indicator_engine/
  base.py              Indicator ABC + IndicatorMetadata (the contract every indicator follows)
  validation.py         Input validation (required columns, min history, NaNs, sort order)
  registry.py           Name -> class lookup (@register_indicator decorator)
  cache.py              CacheEntry, CacheBackend interface, InMemoryCacheBackend (LRU)
  engine.py             IndicatorEngine facade: compute / compute_many, caching, incremental updates
  indicators/
    trend.py            SMA, EMA, ADX, Donchian Channel, Ichimoku, SuperTrend, Parabolic SAR
    momentum.py         RSI, MACD, CCI, Momentum
    volatility.py       ATR, Bollinger Bands
    volume.py           VWAP
  tests/
    test_indicators.py  Contract + correctness tests for every indicator (104 tests)
    test_engine.py       Caching + incremental-update correctness
    test_cache.py         Cache backend (LRU eviction, key building) in isolation
```

Plus `integration_benchmark.py` at the project root: an end-to-end proof
against a real 2,000,000-candle `HistoricalDataEngine` dataset.

## The consistent API

Every indicator is looked up by name and computed the same way, whether
it produces one output column or five:

```python
from indicator_engine import IndicatorEngine

engine = IndicatorEngine()

rsi = engine.compute(df, "RSI", period=14)               # -> DataFrame['rsi_14']
macd = engine.compute(df, "MACD")                          # -> DataFrame['macd_line', 'macd_signal', 'macd_histogram']

# Batch multiple indicators into one DataFrame, side by side:
features = engine.compute_many(df, [
    {"indicator": "EMA", "period": 20},
    {"indicator": "EMA", "period": 50},
    {"indicator": "RSI", "period": 14},
    {"indicator": "ATR", "period": 14},
])
```

Strategies request indicators by name/params; they never import a
concrete indicator class or know how it's computed.

## Caching + incremental updates

Pass `pair` and `timeframe` and the engine caches results, keyed on
`(pair, timeframe, indicator, version, params)`:

```python
engine.compute(df, "EMA", pair="EURUSD", timeframe="M5", period=20)
```

On the next call with the same `pair`/`timeframe`:
- **Identical input** (same row count, same first/last timestamp *and*
  close price) → cached result returned directly, zero recompute.
- **Pure extension** (new candles appended, same prefix) → only a
  small trailing window (`indicator.warmup_periods`) is recomputed and
  spliced onto the cached result — not the whole history. In the
  benchmark this made a 5-new-candle update ~19x faster than a cold
  recompute over 2M rows.
- **Anything else** (shrunk, reordered, or genuinely different data
  sharing a timestamp range) → treated as stale, full recompute.

The staleness check compares timestamps *and* close price at the
boundary — timestamps alone aren't a safe fingerprint, since a data
correction could restate the same timestamp range with different
prices.

`IndicatorEngine(cache_backend=...)` accepts any `CacheBackend`
implementation; swap `InMemoryCacheBackend` for a Redis-backed one later
without touching anything else.

## Validation

Every `compute()` call validates before computing:
- required columns present (`high`/`low`/`close`/`volume` as needed)
- numeric dtypes, no NaNs
- enough history for the indicator's `warmup_periods`
- ascending timestamp order (if a `timestamp` column is present)

Failures raise `IndicatorInputError` with a message telling you exactly
what's wrong (missing column, insufficient history, etc.), rather than
silently producing garbage.

## Adding a new indicator

1. Pick the right category file under `indicators/` (or add a new one).
2. Subclass `Indicator`, set `name`, `category`, `default_params`,
   `required_columns`, implement `output_columns` and `_compute`.
3. Decorate with `@register_indicator`.
4. If the module is new, import it from `indicators/__init__.py`.

Nothing else — `engine.py`, `registry.py`, `cache.py` — needs to
change. `compute("YOUR_NEW_NAME", ...)` works immediately.

## Performance (measured)

On a synthetic 2,000,000-candle (1-minute, ~4 years) EURUSD dataset,
computing all 13 built-in indicators:

| Scenario | Time |
|---|---|
| Cold compute, all 13 indicators | ~9s (~0.7s/indicator avg) |
| Incremental update after 5 new candles arrive | ~0.46s |

`CCI`'s mean-absolute-deviation was originally implemented with
`rolling().apply(lambda ...)`, which calls a Python function once per
window — at 2M rows this took **216 seconds** for CCI alone. It's been
rewritten using `numpy.lib.stride_tricks.sliding_window_view` for a
fully vectorized computation, bringing it down to 0.6s (~360x faster).
`SuperTrend` and `Parabolic SAR` are inherently sequential (each bar
depends on the prior bar's state) and use an explicit loop — this is
standard practice for these two indicators industry-wide, and still
completes in a few seconds even at 2M rows.

## Tests

```
python -m pytest indicator_engine/tests/ -v
```

104 tests, 1 intentionally skipped (VWAP genuinely only needs 1 candle
of history, so the generic "rejects insufficient history" check doesn't
apply to it). Covers: contract compliance for all 14 indicators, known
mathematical invariants (RSI bounded 0-100, Bollinger band ordering,
ADX bounded 0-100, MACD histogram = line - signal, etc.), parameter
validation, missing-column/insufficient-history rejection, cache
hit/miss/eviction behavior, and incremental-update numerical equivalence
to a full recompute.

## What's next

Natural next module: **Strategy Engine** (consumes candles + indicators,
returns BUY/SELL/NO SIGNAL), or the **Filter Engine** that sits between
strategy signals and the trade simulator.
