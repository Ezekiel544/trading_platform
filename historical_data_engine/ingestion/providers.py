"""
Data providers turn "candles from somewhere" into a stream of `Candle`
objects. This is the ONLY place broker/source-specific code is allowed
to live. The Historical Data Engine, storage layer, indicators, and
strategies never import a provider directly -- they just consume
whatever candles a provider yields.

An IQ Option provider (or any other broker/exchange) is added later by
writing a new class here that implements `DataProvider`, with zero
changes needed anywhere else in the platform.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator

import pandas as pd

from ..models import Candle, Timeframe


class DataProvider(ABC):
    """Common interface every market data source must implement."""

    @abstractmethod
    def fetch_candles(
        self,
        pair: str,
        timeframe: Timeframe,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> Iterator[Candle]:
        """Yield Candle objects for the requested range, ascending by
        timestamp. Providers may fetch in batches internally but should
        yield one candle at a time so callers can stream/ingest without
        holding everything in memory."""
        raise NotImplementedError


class CSVDataProvider(DataProvider):
    """Loads candles from a generic OHLC(V) CSV file.

    Column names are configurable via `column_map` since exported CSVs
    from different sources rarely agree on header names, e.g.:

        column_map={
            "timestamp": "time",
            "open": "open", "high": "high", "low": "low", "close": "close",
            "volume": "tick_volume",
        }

    `timestamp` values may be either ISO-8601 strings or unix epoch
    seconds; both are auto-detected.
    """

    REQUIRED_FIELDS = ("timestamp", "open", "high", "low", "close")

    def __init__(
        self,
        csv_path: str | Path,
        pair: str,
        timeframe: Timeframe,
        column_map: dict[str, str] | None = None,
    ):
        self.csv_path = Path(csv_path)
        self.pair = pair
        self.timeframe = timeframe
        self.column_map = column_map or {
            "timestamp": "timestamp",
            "open": "open",
            "high": "high",
            "low": "low",
            "close": "close",
            "volume": "volume",
        }
        missing = [f for f in self.REQUIRED_FIELDS if f not in self.column_map]
        if missing:
            raise ValueError(f"column_map missing required fields: {missing}")

    def fetch_candles(
        self,
        pair: str | None = None,
        timeframe: Timeframe | None = None,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> Iterator[Candle]:
        pair = pair or self.pair
        timeframe = timeframe or self.timeframe

        df = pd.read_csv(self.csv_path)
        col = self.column_map

        ts_raw = df[col["timestamp"]]
        if pd.api.types.is_numeric_dtype(ts_raw):
            timestamps = pd.to_datetime(ts_raw, unit="s", utc=True)
        else:
            timestamps = pd.to_datetime(ts_raw, utc=True)

        has_volume = "volume" in col and col["volume"] in df.columns

        for i in range(len(df)):
            ts = timestamps.iloc[i].to_pydatetime()
            if start is not None and ts < (
                start if start.tzinfo else start.replace(tzinfo=timezone.utc)
            ):
                continue
            if end is not None and ts > (
                end if end.tzinfo else end.replace(tzinfo=timezone.utc)
            ):
                continue

            yield Candle(
                timestamp=ts,
                open=float(df[col["open"]].iloc[i]),
                high=float(df[col["high"]].iloc[i]),
                low=float(df[col["low"]].iloc[i]),
                close=float(df[col["close"]].iloc[i]),
                volume=float(df[col["volume"]].iloc[i]) if has_volume else None,
                pair=pair,
                timeframe=timeframe,
            )
