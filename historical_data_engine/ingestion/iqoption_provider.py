"""
IQ Option data provider.

IQ Option has no official public API. This module does NOT implement
login, session management, or the wire protocol itself -- it wraps an
already-connected client object supplied by the caller (your existing
IQ Option connector) and adapts its output into this platform's
`Candle` model. That keeps the boundary clean: if IQ Option changes
their protocol tomorrow, only your connector needs to change, not this
adapter, and not anything downstream of the Historical Data Engine.

`IQOptionClient` below documents the minimal interface your connector
needs to expose (structural typing via `Protocol` -- your connector
does not need to inherit from anything, it just needs these methods).
If your connector's method names differ, either rename them or write a
few-line wrapper; nothing else in this file or the platform changes.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Callable, Iterator, Optional, Protocol

from ..models import Candle, Timeframe
from .providers import DataProvider


class IQOptionClient(Protocol):
    """Structural interface this adapter expects from an
    already-authenticated IQ Option connector. Method names follow the
    shape common to existing unofficial IQ Option client libraries;
    adjust the calls in `IQOptionCandleProvider`/`IQOptionLiveFeed`
    below if your connector's actual method names differ -- that's a
    small, isolated change."""

    def connect(self) -> bool:
        ...

    def check_connect(self) -> bool:
        ...

    def get_candles(self, active: str, interval_seconds: int, count: int, end_time: float) -> list[dict]:
        """Historical candles ending at `end_time` (unix seconds),
        most-recent-`count` candles at `interval_seconds` granularity."""
        ...

    def start_candles_stream(self, active: str, interval_seconds: int) -> None:
        ...

    def get_realtime_candles(self, active: str, interval_seconds: int) -> dict:
        """Returns whatever candles have completed since the stream was
        started / last polled, keyed by candle start time."""
        ...

    def stop_candles_stream(self, active: str, interval_seconds: int) -> None:
        ...


# Default expected raw-candle field names -> Candle fields. Override via
# `candle_parser` if your connector's raw dicts use different keys.
def _default_candle_parser(raw: dict, pair: str, timeframe: Timeframe) -> Candle:
    ts_field = "from" if "from" in raw else "at"
    return Candle(
        timestamp=datetime.fromtimestamp(raw[ts_field], tz=timezone.utc),
        open=float(raw["open"]),
        high=float(raw.get("max", raw.get("high"))),
        low=float(raw.get("min", raw.get("low"))),
        close=float(raw["close"]),
        volume=float(raw["volume"]) if raw.get("volume") is not None else None,
        pair=pair,
        timeframe=timeframe,
    )


class IQOptionCandleProvider(DataProvider):
    """Historical data provider backed by an IQ Option connector.

    `pair_to_active`: maps this platform's pair names (e.g. "EURUSD")
    to IQ Option's "active" identifiers, which may differ (binary/
    turbo/OTC variants often use suffixes like "EURUSD-OTC"). Defaults
    to identity mapping -- pass an explicit map if your pairs need
    translating.
    """

    def __init__(
        self,
        client: IQOptionClient,
        pair_to_active: Optional[dict[str, str]] = None,
        candle_parser: Callable[[dict, str, Timeframe], Candle] = _default_candle_parser,
        batch_size: int = 1000,
        max_batches: int = 500,
    ):
        self.client = client
        self.pair_to_active = pair_to_active or {}
        self.candle_parser = candle_parser
        self.batch_size = batch_size
        self.max_batches = max_batches

    def _active_for(self, pair: str) -> str:
        return self.pair_to_active.get(pair, pair)

    def _ensure_connected(self) -> None:
        if not self.client.check_connect():
            connected = self.client.connect()
            if not connected:
                raise ConnectionError("IQ Option client failed to connect -- check credentials/session with your connector directly")

    def fetch_candles(
        self,
        pair: str,
        timeframe: Timeframe,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
    ) -> Iterator[Candle]:
        self._ensure_connected()
        active = self._active_for(pair)
        interval = timeframe.seconds

        end = end or datetime.now(timezone.utc)
        end_ts = end.timestamp()
        start_ts = start.timestamp() if start else None

        collected: list[Candle] = []
        cursor = end_ts
        batches_fetched = 0
        # IQ Option's candle history endpoints are typically paginated
        # backward from an end timestamp -- fetch in batches until we
        # pass `start`, the connector stops returning new data, or
        # `max_batches` is hit. The cap is a hard safety bound: without
        # a `start` given, a connector that always returns a full batch
        # (however unlikely in practice) would otherwise page backward
        # forever with no natural stopping point.
        while batches_fetched < self.max_batches:
            raw_batch = self.client.get_candles(active, interval, self.batch_size, cursor)
            batches_fetched += 1
            if not raw_batch:
                break

            parsed = [self.candle_parser(raw, pair, timeframe) for raw in raw_batch]
            parsed.sort(key=lambda c: c.timestamp)
            collected = parsed + collected

            earliest = parsed[0].timestamp.timestamp()
            if start_ts is not None and earliest <= start_ts:
                break
            if len(raw_batch) < self.batch_size:
                break  # connector returned less than a full batch -- no more history available
            if earliest >= cursor:
                break  # cursor isn't moving backward -- connector isn't paginating further, stop rather than loop
            cursor = earliest
        else:
            import logging
            logging.getLogger("iqoption").warning(
                f"fetch_candles hit max_batches={self.max_batches} for {pair}/{timeframe.value} "
                f"without reaching the requested start -- pass an explicit `start` or raise "
                f"max_batches if you need more history in one call."
            )

        for candle in collected:
            if start is not None and candle.timestamp < start:
                continue
            if candle.timestamp > end:
                continue
            yield candle