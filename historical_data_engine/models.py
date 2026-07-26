"""
Core data models for the Historical Data Engine.

These models are intentionally broker-agnostic: nothing here knows about
IQ Option, CSV files, or any specific data provider. Providers are
responsible for producing `Candle` objects; everything downstream
(storage, indicators, strategies) only ever deals with `Candle`.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from datetime import datetime, timezone
from enum import Enum


class Timeframe(str, Enum):
    """Supported candle timeframes. Values are also used as partition
    directory names, so keep them filesystem-safe."""

    M1 = "M1"
    M5 = "M5"
    M15 = "M15"
    M30 = "M30"
    H1 = "H1"
    H4 = "H4"
    D1 = "D1"

    @property
    def seconds(self) -> int:
        return {
            Timeframe.M1: 60,
            Timeframe.M5: 300,
            Timeframe.M15: 900,
            Timeframe.M30: 1800,
            Timeframe.H1: 3600,
            Timeframe.H4: 14400,
            Timeframe.D1: 86400,
        }[self]


class MarketSession(str, Enum):
    """Coarse trading-session buckets, derived from candle timestamp (UTC).

    Boundaries are approximate and intentionally simple; a more precise
    session/holiday calendar can replace `session_for_hour` later without
    touching any other module.
    """

    SYDNEY = "SYDNEY"
    TOKYO = "TOKYO"
    LONDON = "LONDON"
    NEW_YORK = "NEW_YORK"
    OFF_HOURS = "OFF_HOURS"


def session_for_hour(hour_utc: int) -> MarketSession:
    """Map a UTC hour (0-23) to a coarse market session."""
    if 21 <= hour_utc or hour_utc < 6:
        return MarketSession.SYDNEY
    if 0 <= hour_utc < 9:
        return MarketSession.TOKYO
    if 7 <= hour_utc < 16:
        return MarketSession.LONDON
    if 12 <= hour_utc < 21:
        return MarketSession.NEW_YORK
    return MarketSession.OFF_HOURS


@dataclass(frozen=True, slots=True)
class Candle:
    """A single OHLCV candle, enriched with the derived fields the rest
    of the platform (filters, analytics, ranking) will need.

    `pair` and `timeframe` are stored on the candle itself (not just
    implied by file location) so that a DataFrame of candles is always
    self-describing, e.g. after concatenating multiple pairs.
    """

    timestamp: datetime  # UTC, tz-aware
    open: float
    high: float
    low: float
    close: float
    pair: str
    timeframe: Timeframe
    volume: float | None = None

    def __post_init__(self):
        if self.timestamp.tzinfo is None:
            object.__setattr__(
                self, "timestamp", self.timestamp.replace(tzinfo=timezone.utc)
            )
        if self.high < self.low:
            raise ValueError(
                f"Invalid candle for {self.pair} at {self.timestamp}: high < low"
            )
        if not (self.low <= self.open <= self.high):
            raise ValueError(
                f"Invalid candle for {self.pair} at {self.timestamp}: open out of range"
            )
        if not (self.low <= self.close <= self.high):
            raise ValueError(
                f"Invalid candle for {self.pair} at {self.timestamp}: close out of range"
            )

    @property
    def weekday(self) -> int:
        """Monday=0 ... Sunday=6"""
        return self.timestamp.weekday()

    @property
    def session(self) -> MarketSession:
        return session_for_hour(self.timestamp.hour)

    def to_row(self) -> dict:
        """Flatten to a plain dict for DataFrame construction / storage,
        including derived fields (weekday, session) so consumers don't
        need to recompute them on every read."""
        row = asdict(self)
        row["timeframe"] = self.timeframe.value
        row["weekday"] = self.weekday
        row["session"] = self.session.value
        return row


CANDLE_COLUMNS = [
    "timestamp",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "pair",
    "timeframe",
    "weekday",
    "session",
]
