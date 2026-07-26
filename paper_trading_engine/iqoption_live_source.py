"""
IQ Option live candle source: implements `LiveCandleSource` (the same
pluggable interface `ReplayLiveCandleSource` stands in for) by polling
an already-connected IQ Option client for newly-completed candles.

Same delegation principle as `historical_data_engine.iqoption_provider`:
this does not implement IQ Option's streaming protocol itself, it wraps
a connector you supply. Reuses that module's `IQOptionClient` protocol
and candle parser rather than redefining them.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd

from historical_data_engine.models import Timeframe
from historical_data_engine.ingestion.iqoption_provider import (
    IQOptionClient, _default_candle_parser,
)

from .candle_stream import LiveCandleSource


class IQOptionLiveCandleSource(LiveCandleSource):
    def __init__(
        self,
        client: IQOptionClient,
        pair: str,
        timeframe: str,
        active: Optional[str] = None,
        candle_parser=_default_candle_parser,
    ):
        self.client = client
        self.pair = pair
        self.timeframe = Timeframe(timeframe)
        self.active = active or pair
        self.candle_parser = candle_parser
        self._last_timestamp = None
        self._started = False

    def _ensure_stream_started(self) -> None:
        if not self._started:
            if not self.client.check_connect():
                self.client.connect()
            self.client.start_candles_stream(self.active, self.timeframe.seconds)
            self._started = True

    def poll(self) -> Optional[pd.Series]:
        """Returns the next newly-completed candle, or None if nothing
        new has closed since the last poll. Only ever returns a given
        candle once (deduped by timestamp) -- callers can poll on a
        tight loop without needing their own dedup logic."""
        self._ensure_stream_started()

        raw_candles = self.client.get_realtime_candles(self.active, self.timeframe.seconds)
        if not raw_candles:
            return None

        parsed = [self.candle_parser(raw, self.pair, self.timeframe) for raw in raw_candles.values()]
        parsed.sort(key=lambda c: c.timestamp)

        new_candles = [c for c in parsed if self._last_timestamp is None or c.timestamp > self._last_timestamp]
        if not new_candles:
            return None

        newest = new_candles[0]  # one at a time, oldest-of-the-new first, so callers never skip a candle
        self._last_timestamp = newest.timestamp

        return pd.Series({
            "timestamp": newest.timestamp, "open": newest.open, "high": newest.high,
            "low": newest.low, "close": newest.close, "volume": newest.volume,
            "pair": newest.pair, "timeframe": newest.timeframe.value,
        })

    def stop(self) -> None:
        if self._started:
            self.client.stop_candles_stream(self.active, self.timeframe.seconds)
            self._started = False