"""
HistoricalDataEngine: the single entry point the rest of the platform
(indicator engine, strategy engine, backtester) should use to get
candle data. It knows nothing about where candles come from -- that's
the job of a `DataProvider` -- and nothing about how they're physically
stored -- that's the job of a `StorageBackend`. This is what keeps the
platform broker-independent: swapping IQ Option for another source, or
Parquet for another storage engine, never requires touching this class
or anything downstream of it.
"""

from __future__ import annotations

from datetime import datetime
from typing import Iterable

import pandas as pd

from .models import Candle, Timeframe, CANDLE_COLUMNS
from .storage.base import StorageBackend
from .ingestion.providers import DataProvider


class HistoricalDataEngine:
    def __init__(self, storage: StorageBackend):
        self.storage = storage

    # -- ingestion ----------------------------------------------------------

    def ingest_candles(self, candles: Iterable[Candle]) -> dict[str, int]:
        """Ingest an arbitrary stream of candles (possibly mixed pairs /
        timeframes) and write them, grouped, to storage. Returns a dict
        of {"pair:timeframe": new_rows_written}."""
        buckets: dict[tuple[str, Timeframe], list[dict]] = {}
        for c in candles:
            buckets.setdefault((c.pair, c.timeframe), []).append(c.to_row())

        results: dict[str, int] = {}
        for (pair, timeframe), rows in buckets.items():
            df = pd.DataFrame(rows, columns=CANDLE_COLUMNS)
            written = self.storage.write(df, pair, timeframe)
            results[f"{pair}:{timeframe.value}"] = written
        return results

    def ingest_from_provider(
        self,
        provider: DataProvider,
        pair: str,
        timeframe: Timeframe,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> int:
        """Pull candles from any DataProvider (CSV, IQ Option, or future
        sources) and persist them. Same code path regardless of source."""
        candles = provider.fetch_candles(
            pair=pair, timeframe=timeframe, start=start, end=end
        )
        result = self.ingest_candles(candles)
        return result.get(f"{pair}:{timeframe.value}", 0)

    # -- retrieval ------------------------------------------------------------

    def get_candles(
        self,
        pair: str,
        timeframe: Timeframe,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> pd.DataFrame:
        """Fast retrieval of stored candles as a DataFrame, sorted
        ascending by timestamp, ready to feed into the indicator engine."""
        return self.storage.read(pair, timeframe, start, end)

    # -- catalog / stats --------------------------------------------------

    def available_pairs(self) -> list[str]:
        return self.storage.list_pairs()

    def available_timeframes(self, pair: str) -> list[str]:
        return self.storage.list_timeframes(pair)

    def candle_count(self, pair: str, timeframe: Timeframe) -> int:
        return self.storage.candle_count(pair, timeframe)

    def date_range(self, pair: str, timeframe: Timeframe):
        return self.storage.date_range(pair, timeframe)

    def summary(self) -> pd.DataFrame:
        """One-row-per (pair, timeframe) overview: candle count and
        date range. Useful as a quick sanity check on what data is
        actually available before running backtests."""
        rows = []
        for pair in self.available_pairs():
            for tf_str in self.available_timeframes(pair):
                tf = Timeframe(tf_str)
                count = self.candle_count(pair, tf)
                start, end = self.date_range(pair, tf)
                rows.append(
                    {
                        "pair": pair,
                        "timeframe": tf_str,
                        "candles": count,
                        "start": start,
                        "end": end,
                    }
                )
        return pd.DataFrame(rows)
