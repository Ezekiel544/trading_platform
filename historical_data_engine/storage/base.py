"""
Abstract storage interface for historical candle data.

Any storage engine (Parquet, SQLite, a hosted timeseries DB, ...) can be
plugged in by implementing this interface. Nothing above this layer
(the HistoricalDataEngine, indicators, strategies) should ever import a
concrete backend directly -- they depend only on this contract.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime

import pandas as pd

from ..models import Timeframe


class StorageBackend(ABC):
    @abstractmethod
    def write(self, df: pd.DataFrame, pair: str, timeframe: Timeframe) -> int:
        """Persist candles for (pair, timeframe). Must de-duplicate by
        timestamp against any existing data and return the number of
        NEW rows written (existing timestamps are overwritten, not
        duplicated)."""
        raise NotImplementedError

    @abstractmethod
    def read(
        self,
        pair: str,
        timeframe: Timeframe,
        start: datetime | None = None,
        end: datetime | None = None,
    ) -> pd.DataFrame:
        """Return candles for (pair, timeframe) in [start, end], sorted
        ascending by timestamp. Returns an empty (but correctly-shaped)
        DataFrame if nothing is stored."""
        raise NotImplementedError

    @abstractmethod
    def list_pairs(self) -> list[str]:
        raise NotImplementedError

    @abstractmethod
    def list_timeframes(self, pair: str) -> list[str]:
        raise NotImplementedError

    @abstractmethod
    def candle_count(self, pair: str, timeframe: Timeframe) -> int:
        raise NotImplementedError

    @abstractmethod
    def date_range(
        self, pair: str, timeframe: Timeframe
    ) -> tuple[datetime | None, datetime | None]:
        """Earliest and latest stored timestamp, or (None, None) if empty."""
        raise NotImplementedError
