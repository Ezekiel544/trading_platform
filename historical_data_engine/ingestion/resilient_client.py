"""
ResilientIQOptionClient: wraps a RAW IQ Option connector (the thing
that actually knows how to log in and speak IQ Option's protocol --
supplied by you, per the note in `iqoption_provider.py`) with
production-grade resilience: automatic reconnection when the
connection drops, retry with exponential backoff on transient
failures, and structured logging at every step.

This class implements the exact same `IQOptionClient` protocol as the
raw connector it wraps, so it's a drop-in replacement anywhere an
`IQOptionClient` is expected (`IQOptionCandleProvider`,
`IQOptionLiveCandleSource`) -- neither of those needs to know whether
they're talking to a raw connector or a resilience-wrapped one.

None of the methods here know anything about IQ Option's actual wire
protocol -- they only call the same methods the raw connector already
exposes (`connect`, `check_connect`, `get_candles`, etc.) and add
retry/reconnect/logging around those calls.
"""

from __future__ import annotations

import logging
from typing import Any

from .iqoption_config import IQOptionConfig
from .retry import retry_with_backoff

logger = logging.getLogger("iqoption")


class IQOptionConnectionError(Exception):
    """Raised when the connection cannot be (re)established after
    exhausting all configured retry attempts."""


class ResilientIQOptionClient:
    def __init__(self, raw_client: Any, config: IQOptionConfig):
        """
        `raw_client`: your actual IQ Option connector instance -- must
        expose `connect()`, `check_connect()`, `get_candles(...)`,
        `start_candles_stream(...)`, `get_realtime_candles(...)`,
        `stop_candles_stream(...)` (the `IQOptionClient` protocol from
        `iqoption_provider.py`). This class does not implement any of
        those calls itself -- it wraps them.
        """
        self.raw_client = raw_client
        self.config = config
        self._logged_in = False

        self._retry = retry_with_backoff(
            max_attempts=config.max_reconnect_attempts,
            base_delay_seconds=config.retry_base_delay_seconds,
            exceptions=(ConnectionError, TimeoutError, OSError),
        )

    def connect(self) -> bool:
        logger.info(f"Connecting to IQ Option ({self.config.account_type} account)...")

        @self._retry
        def _do_connect() -> bool:
            success = self.raw_client.connect()
            if not success:
                raise ConnectionError("raw client reported connection failure")
            return True

        try:
            _do_connect()
            self._logged_in = True
            logger.info("Connected to IQ Option successfully")
            return True
        except (ConnectionError, TimeoutError, OSError) as e:
            self._logged_in = False
            logger.error(f"Failed to connect to IQ Option after retries: {e}")
            raise IQOptionConnectionError(str(e)) from e

    def check_connect(self) -> bool:
        try:
            connected = self.raw_client.check_connect()
        except Exception as e:
            logger.warning(f"check_connect() raised unexpectedly ({e}), treating as disconnected")
            connected = False

        if not connected and self._logged_in:
            logger.warning("Connection to IQ Option appears to have dropped -- reconnecting")
            self._logged_in = False

        return connected

    def _ensure_connected(self) -> None:
        if not self.check_connect():
            self.connect()

    def get_candles(self, active: str, interval_seconds: int, count: int, end_time: float) -> list[dict]:
        self._ensure_connected()

        @self._retry
        def _fetch() -> list[dict]:
            return self.raw_client.get_candles(active, interval_seconds, count, end_time)

        logger.debug(f"Fetching {count} candles for {active} @ {interval_seconds}s ending {end_time}")
        result = _fetch()
        logger.debug(f"Received {len(result)} candles for {active}")
        return result

    def start_candles_stream(self, active: str, interval_seconds: int) -> None:
        self._ensure_connected()
        logger.info(f"Starting live candle stream for {active} @ {interval_seconds}s")

        @self._retry
        def _start() -> None:
            self.raw_client.start_candles_stream(active, interval_seconds)

        _start()

    def get_realtime_candles(self, active: str, interval_seconds: int) -> dict:
        self._ensure_connected()
        try:
            return self.raw_client.get_realtime_candles(active, interval_seconds)
        except (ConnectionError, TimeoutError, OSError) as e:
            logger.warning(f"get_realtime_candles failed ({e}) -- will retry connection on next poll")
            return {}

    def stop_candles_stream(self, active: str, interval_seconds: int) -> None:
        logger.info(f"Stopping live candle stream for {active} @ {interval_seconds}s")
        try:
            self.raw_client.stop_candles_stream(active, interval_seconds)
        except Exception as e:
            logger.warning(f"stop_candles_stream raised on shutdown ({e}) -- ignoring")