"""
Live Candle Source: the ONLY thing that differs between the
Backtesting Engine and this one, per the platform's architecture --
backtesting consumes historical candles all at once, paper trading
consumes them one at a time as they arrive live.

IQ Option has no official public API (noted in the Historical Data
Engine's own design), so no real broker feed is wired in here yet.
`LiveCandleSource` is the pluggable interface a real WebSocket/polling
feed would implement later; `ReplayLiveCandleSource` stands in for one
today by replaying a historical DataFrame one candle at a time --
useful for validating the whole live pipeline end-to-end (and for the
demo/tests in this module) without needing a live feed to exist yet.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import pandas as pd


class LiveCandleSource(ABC):
    """Pull-based interface: the engine polls for a newly completed
    candle on each tick. A real implementation (WebSocket, REST
    polling, etc.) buffers internally and returns the next unseen
    completed candle, or None if none is ready yet."""

    @abstractmethod
    def poll(self) -> Optional[pd.Series]:
        raise NotImplementedError


class ReplayLiveCandleSource(LiveCandleSource):
    """Replays a historical DataFrame one candle at a time, simulating
    a live feed. Each `poll()` call returns exactly one new candle
    (or None once exhausted) -- there is no time-based pacing by
    default (immediate), since tests and demos need to run fast; pass
    `pace_seconds` to insert a real `time.sleep` between candles for a
    genuinely real-time demo."""

    def __init__(self, candles: pd.DataFrame, pace_seconds: float = 0.0):
        self._candles = candles.reset_index(drop=True)
        self._index = 0
        self._pace_seconds = pace_seconds

    def poll(self) -> Optional[pd.Series]:
        if self._index >= len(self._candles):
            return None
        row = self._candles.iloc[self._index]
        self._index += 1
        if self._pace_seconds:
            import time
            time.sleep(self._pace_seconds)
        return row

    @property
    def exhausted(self) -> bool:
        return self._index >= len(self._candles)

    @property
    def remaining(self) -> int:
        return len(self._candles) - self._index
