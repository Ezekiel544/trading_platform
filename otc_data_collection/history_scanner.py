"""
History Scanner: measures how far back real candle history goes for a
given (pair, timeframe), WITHOUT downloading that history -- this has
to run before the Collector commits to downloading potentially years
of data, so it needs to be cheap.

The technique: exponential backward probing to bracket the boundary
(does data exist 1 day back? 1 week? 1 month? ... 10 years?), then
binary search within the bracket to narrow down the earliest available
timestamp precisely. Each probe is one lightweight `get_candles(count=1)`
call -- finding a multi-year boundary costs on the order of 30 API
calls, not millions of candles transferred.

Uses the exact same `IQOptionClient` protocol already established in
`historical_data_engine.ingestion.iqoption_provider` -- no new methods
required on that interface, no changes to it.
"""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from typing import Optional

from historical_data_engine.models import Timeframe
from historical_data_engine.ingestion.iqoption_provider import IQOptionClient

from .models import ScanResult, ScanStatus

# Exponential backward checkpoints used to bracket the earliest-data
# boundary before binary search narrows it down. Chosen to comfortably
# span "a pair listed yesterday" through "a pair with a decade of history".
_PROBE_OFFSETS_DAYS = [1, 3, 7, 14, 30, 90, 180, 365, 730, 1825, 3650]
_BINARY_SEARCH_MAX_ITERATIONS = 20
_BINARY_SEARCH_PRECISION = timedelta(hours=1)


class HistoryScanner:
    def __init__(self, client: IQOptionClient, request_pacing_seconds: float = 0.0):
        """`request_pacing_seconds`: optional delay between probe calls,
        in case your account/connector needs to stay under a rate limit
        during a long multi-pair scan."""
        self.client = client
        self.request_pacing_seconds = request_pacing_seconds

    def _probe(self, active: str, interval_seconds: int, at_time: float) -> bool:
        """Does at least one candle exist at/before `at_time`?"""
        if self.request_pacing_seconds:
            time.sleep(self.request_pacing_seconds)
        batch = self.client.get_candles(active, interval_seconds, 1, at_time)
        return bool(batch)

    def find_earliest_available(
        self, active: str, timeframe: Timeframe
    ) -> tuple[ScanStatus, Optional[datetime], int]:
        """Returns (status, earliest_timestamp_or_None, probe_count)."""
        interval = timeframe.seconds
        now = datetime.now(timezone.utc)
        probe_count = 0

        probe_count += 1
        if not self._probe(active, interval, now.timestamp()):
            return ScanStatus.UNAVAILABLE, None, probe_count

        last_good = now
        first_bad: Optional[datetime] = None

        for days in _PROBE_OFFSETS_DAYS:
            candidate = now - timedelta(days=days)
            probe_count += 1
            if self._probe(active, interval, candidate.timestamp()):
                last_good = candidate
            else:
                first_bad = candidate
                break
        else:
            # Data exists at every checkpoint we tried, all the way back
            # to the oldest offset -- report a LOWER BOUND, not a
            # confirmed exact boundary (the real earliest point might be
            # even further back than we probed).
            return ScanStatus.LOWER_BOUND_ONLY, last_good, probe_count

        lo, hi = first_bad, last_good  # lo: confirmed no data, hi: confirmed has data
        for _ in range(_BINARY_SEARCH_MAX_ITERATIONS):
            if (hi - lo) <= _BINARY_SEARCH_PRECISION:
                break
            mid = lo + (hi - lo) / 2
            probe_count += 1
            if self._probe(active, interval, mid.timestamp()):
                hi = mid
            else:
                lo = mid

        return ScanStatus.AVAILABLE, hi, probe_count

    def scan_pair_timeframe(self, active: str, timeframe: Timeframe) -> ScanResult:
        start_time = time.perf_counter()
        scanned_at = datetime.now(timezone.utc)

        try:
            status, earliest, probe_count = self.find_earliest_available(active, timeframe)
            estimated_total = None
            if earliest is not None:
                span_seconds = (scanned_at - earliest).total_seconds()
                estimated_total = int(span_seconds / timeframe.seconds)

            return ScanResult(
                active=active, timeframe=timeframe.value, status=status,
                earliest_available=earliest, estimated_total_candles=estimated_total,
                probe_count=probe_count, scan_duration_seconds=time.perf_counter() - start_time,
                scanned_at=scanned_at,
            )
        except Exception as e:
            return ScanResult(
                active=active, timeframe=timeframe.value, status=ScanStatus.ERROR,
                earliest_available=None, estimated_total_candles=None,
                probe_count=0, scan_duration_seconds=time.perf_counter() - start_time,
                scanned_at=scanned_at, error_message=str(e),
            )

    def scan_all(
        self,
        actives: list[str],
        timeframes: list[Timeframe],
        on_result=None,
    ) -> list[ScanResult]:
        """Scans every (active, timeframe) combination. `on_result`, if
        given, is called with each ScanResult as soon as it's produced
        -- the caller (e.g. `ScanResultsDatabase.save_scan_result`) can
        persist incrementally, so an interrupted scan doesn't lose
        already-completed work."""
        results = []
        for active in actives:
            for timeframe in timeframes:
                result = self.scan_pair_timeframe(active, timeframe)
                results.append(result)
                if on_result is not None:
                    on_result(result)
        return results