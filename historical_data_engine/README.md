# Historical Data Engine

Foundation module of the Trading Research Platform. Fully broker-agnostic:
nothing here knows IQ Option exists. It only knows how to store and
retrieve `Candle` objects, and how to pull them from a `DataProvider`.

## Layout

```
historical_data_engine/
  models.py                  Candle, Timeframe, MarketSession (+ derived fields)
  storage/
    base.py                  StorageBackend interface (swap storage engines freely)
    parquet_backend.py       Partitioned-Parquet implementation (pair/timeframe/month)
  ingestion/
    providers.py             DataProvider interface + CSVDataProvider
  engine.py                  HistoricalDataEngine facade (ingest / query / catalog)
  tests/
    test_engine.py           End-to-end smoke test (run: python tests/test_engine.py)
```

## Design notes

- **Storage is partitioned by pair / timeframe / year-month.** Ranged
  queries skip partitions that can't overlap the requested window, so
  retrieval stays fast as the dataset grows into the millions of candles.
- **Ingest is idempotent.** Re-ingesting the same candles overwrites by
  timestamp instead of duplicating, so re-running a provider fetch is safe.
- **`_meta.json` per (pair, timeframe)** caches row count / date range so
  catalog queries (`candle_count`, `date_range`, `summary()`) don't have to
  scan every Parquet file.
- **Adding a new broker/source (e.g. IQ Option) means writing one new
  `DataProvider` subclass** in `ingestion/` — nothing in `engine.py`,
  `storage/`, or `models.py` needs to change.
- **Adding a new storage engine** (e.g. SQLite, a hosted timeseries DB)
  means implementing `StorageBackend` — the engine and providers are
  unaffected.

## Quick usage

```python
from historical_data_engine import (
    HistoricalDataEngine, ParquetStorageBackend, CSVDataProvider, Timeframe,
)

storage = ParquetStorageBackend("./data")
engine = HistoricalDataEngine(storage)

provider = CSVDataProvider("eurusd_m5.csv", pair="EURUSD", timeframe=Timeframe.M5)
engine.ingest_from_provider(provider, "EURUSD", Timeframe.M5)

df = engine.get_candles("EURUSD", Timeframe.M5, start=..., end=...)
print(engine.summary())
```

## Known limitation / next step

CSV ingestion currently builds `Candle` objects row-by-row (clean, easy
to validate per-row) which is fine for hundreds of thousands of rows but
will be a bottleneck at tens of millions. When we get to real historical
datasets at that scale, swap in a vectorized ingestion path (validate
with NumPy/pandas in bulk instead of per-row) behind the same
`DataProvider` interface — no other module needs to change.

## What's next

This module is done; the natural next piece is the **Indicator Engine**
(EMA/RSI/MACD/etc.), which will consume `engine.get_candles(...)`
DataFrames directly — or we can stub out all remaining modules'
interfaces first if you'd rather lock the full architecture down before
going deep on any one piece.
