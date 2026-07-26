"""
End-to-end smoke test for the Historical Data Engine.

Run directly: python -m tests.test_engine   (from the trading_platform dir)
"""

import shutil
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from historical_data_engine import (
    Candle,
    Timeframe,
    HistoricalDataEngine,
    ParquetStorageBackend,
    CSVDataProvider,
)


def make_sample_csv(path: Path, n_candles: int, start: datetime, step_seconds: int):
    """Generate a synthetic, internally-consistent M5 OHLC CSV spanning
    multiple months, so we can test month-partitioning + date filtering."""
    rows = []
    price = 1.1000
    ts = start
    for i in range(n_candles):
        o = price
        h = o + 0.0010
        l = o - 0.0008
        c = o + ((-1) ** i) * 0.0003
        rows.append(
            {
                "timestamp": ts.isoformat(),
                "open": round(o, 5),
                "high": round(h, 5),
                "low": round(l, 5),
                "close": round(c, 5),
                "volume": 100 + i,
            }
        )
        price = c
        ts += timedelta(seconds=step_seconds)
    pd.DataFrame(rows).to_csv(path, index=False)
    return ts  # end timestamp (exclusive)


def main():
    tmp_dir = Path(tempfile.mkdtemp(prefix="hde_test_"))
    print(f"Using scratch dir: {tmp_dir}")

    try:
        # 1. Generate synthetic CSV spanning ~3 months of 5-min candles
        csv_path = tmp_dir / "eurusd_m5.csv"
        start = datetime(2024, 1, 1, tzinfo=timezone.utc)
        n_candles = 30000  # 5-min candles => spans ~104 days
        end_ts = make_sample_csv(csv_path, n_candles, start, step_seconds=300)
        print(f"Generated {n_candles} synthetic candles: {start} .. {end_ts}")

        # 2. Set up engine with Parquet storage
        storage_root = tmp_dir / "data"
        storage = ParquetStorageBackend(storage_root)
        engine = HistoricalDataEngine(storage)

        # 3. Ingest via the generic CSV provider (broker-agnostic path)
        provider = CSVDataProvider(csv_path, pair="EURUSD", timeframe=Timeframe.M5)
        t0 = time.perf_counter()
        written = engine.ingest_from_provider(provider, "EURUSD", Timeframe.M5)
        t1 = time.perf_counter()
        print(f"Ingested {written} new candles in {t1 - t0:.3f}s")
        assert written == n_candles, f"expected {n_candles}, got {written}"

        # 4. Re-ingest the SAME data -> should dedup to 0 new rows
        written_again = engine.ingest_from_provider(provider, "EURUSD", Timeframe.M5)
        print(f"Re-ingest same data -> new rows: {written_again}")
        assert written_again == 0, "dedup on re-ingest failed"

        # 5. Full read-back, check row count and ordering
        t0 = time.perf_counter()
        df_all = engine.get_candles("EURUSD", Timeframe.M5)
        t1 = time.perf_counter()
        print(f"Full read-back: {len(df_all)} rows in {t1 - t0:.3f}s")
        assert len(df_all) == n_candles
        assert df_all["timestamp"].is_monotonic_increasing, "not sorted ascending"

        # 6. Ranged query (partition-skipping path) -- just February
        feb_start = datetime(2024, 2, 1, tzinfo=timezone.utc)
        feb_end = datetime(2024, 2, 29, 23, 59, 59, tzinfo=timezone.utc)
        t0 = time.perf_counter()
        df_feb = engine.get_candles("EURUSD", Timeframe.M5, feb_start, feb_end)
        t1 = time.perf_counter()
        print(f"Ranged query (Feb only): {len(df_feb)} rows in {t1 - t0:.3f}s")
        assert (df_feb["timestamp"] >= feb_start).all()
        assert (df_feb["timestamp"] <= feb_end).all()
        assert len(df_feb) < len(df_all), "range filter did not narrow results"

        # 7. Derived fields present and sane
        assert set(["weekday", "session"]).issubset(df_all.columns)
        assert df_all["weekday"].between(0, 6).all()

        # 8. Candle validation actually rejects garbage
        try:
            Candle(
                timestamp=start,
                open=1.0,
                high=0.9,  # high < low -> invalid
                low=0.95,
                close=0.98,
                pair="EURUSD",
                timeframe=Timeframe.M5,
            )
            raise AssertionError("expected ValueError for invalid candle")
        except ValueError:
            print("Invalid-candle rejection: OK")

        # 9. Catalog / summary API
        print("\nPairs available:", engine.available_pairs())
        print("Timeframes for EURUSD:", engine.available_timeframes("EURUSD"))
        print("Candle count:", engine.candle_count("EURUSD", Timeframe.M5))
        print("Date range:", engine.date_range("EURUSD", Timeframe.M5))
        print("\nSummary:\n", engine.summary())

        print("\nALL CHECKS PASSED")

    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
