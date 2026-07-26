"""Tests for HistoryScanner: probing correctness, efficiency, and edge
cases -- using stub clients (no real IQ Option connection)."""

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from historical_data_engine.models import Timeframe
from otc_data_collection.history_scanner import HistoryScanner
from otc_data_collection.models import ScanStatus


class BoundedClient:
    def __init__(self, days_of_history):
        self.earliest = datetime.now(timezone.utc) - timedelta(days=days_of_history)
        self.call_count = 0

    def get_candles(self, active, interval_seconds, count, end_time):
        self.call_count += 1
        requested = datetime.fromtimestamp(end_time, tz=timezone.utc)
        if requested < self.earliest:
            return []
        return [{"from": end_time, "open": 1.1, "close": 1.1, "max": 1.1, "min": 1.1, "volume": 1}]


class AlwaysAvailableClient:
    def get_candles(self, active, interval_seconds, count, end_time):
        return [{"from": end_time, "open": 1.1, "close": 1.1, "max": 1.1, "min": 1.1, "volume": 1}]


class NeverAvailableClient:
    def get_candles(self, active, interval_seconds, count, end_time):
        return []


class ErrorClient:
    def get_candles(self, active, interval_seconds, count, end_time):
        raise ConnectionError("simulated network failure")


@pytest.mark.parametrize("days", [5, 45, 400, 1000])
def test_finds_known_boundary_within_precision(days):
    client = BoundedClient(days)
    scanner = HistoryScanner(client)
    status, earliest, probes = scanner.find_earliest_available("EURUSD-OTC", Timeframe.M1)
    assert status == ScanStatus.AVAILABLE
    assert abs((earliest - client.earliest).total_seconds()) < 3600


def test_probe_count_stays_small_regardless_of_history_depth():
    """The whole point of exponential+binary search: probe count should
    NOT scale with how many candles exist -- proving this doesn't
    degrade into a full download."""
    client = BoundedClient(days_of_history=2000)
    scanner = HistoryScanner(client)
    _, _, probes = scanner.find_earliest_available("EURUSD-OTC", Timeframe.M1)
    assert probes < 50  # nowhere near the ~2.8M M1 candles a 2000-day history would contain


def test_unavailable_pair_returns_immediately():
    client = NeverAvailableClient()
    scanner = HistoryScanner(client)
    status, earliest, probes = scanner.find_earliest_available("FAKEPAIR-OTC", Timeframe.M1)
    assert status == ScanStatus.UNAVAILABLE
    assert earliest is None
    assert probes == 1  # bails on the very first probe, no wasted calls


def test_very_deep_history_reports_lower_bound_not_exact():
    client = AlwaysAvailableClient()
    scanner = HistoryScanner(client)
    status, earliest, probes = scanner.find_earliest_available("EURUSD-OTC", Timeframe.M1)
    assert status == ScanStatus.LOWER_BOUND_ONLY
    assert earliest is not None


def test_scan_pair_timeframe_handles_errors_gracefully():
    client = ErrorClient()
    scanner = HistoryScanner(client)
    result = scanner.scan_pair_timeframe("EURUSD-OTC", Timeframe.M1)
    assert result.status == ScanStatus.ERROR
    assert result.error_message is not None
    assert result.earliest_available is None


def test_scan_pair_timeframe_computes_estimated_total_candles():
    client = BoundedClient(days_of_history=10)
    scanner = HistoryScanner(client)
    result = scanner.scan_pair_timeframe("EURUSD-OTC", Timeframe.M1)
    assert result.status == ScanStatus.AVAILABLE
    # ~10 days of M1 candles -> roughly 10*1440 = 14400, generous tolerance for probe precision
    assert 13000 < result.estimated_total_candles < 15500


def test_scan_all_covers_every_combination():
    client = BoundedClient(days_of_history=30)
    scanner = HistoryScanner(client)
    results = scanner.scan_all(["EURUSD-OTC", "GBPUSD-OTC"], [Timeframe.M1, Timeframe.M5])
    assert len(results) == 4
    pairs_seen = {(r.active, r.timeframe) for r in results}
    assert pairs_seen == {
        ("EURUSD-OTC", "M1"), ("EURUSD-OTC", "M5"),
        ("GBPUSD-OTC", "M1"), ("GBPUSD-OTC", "M5"),
    }


def test_scan_all_calls_on_result_callback_incrementally():
    client = BoundedClient(days_of_history=30)
    scanner = HistoryScanner(client)
    seen = []
    scanner.scan_all(["EURUSD-OTC"], [Timeframe.M1, Timeframe.M5], on_result=seen.append)
    assert len(seen) == 2


def test_different_pairs_get_independently_correct_boundaries():
    class TwoDepthClient:
        def __init__(self):
            self.deep = datetime.now(timezone.utc) - timedelta(days=500)
            self.shallow = datetime.now(timezone.utc) - timedelta(days=20)

        def get_candles(self, active, interval_seconds, count, end_time):
            boundary = self.deep if active == "EURUSD-OTC" else self.shallow
            requested = datetime.fromtimestamp(end_time, tz=timezone.utc)
            if requested < boundary:
                return []
            return [{"from": end_time, "open": 1.1, "close": 1.1, "max": 1.1, "min": 1.1, "volume": 1}]

    client = TwoDepthClient()
    scanner = HistoryScanner(client)
    _, eur_earliest, _ = scanner.find_earliest_available("EURUSD-OTC", Timeframe.M1)
    _, gbp_earliest, _ = scanner.find_earliest_available("GBPUSD-OTC", Timeframe.M1)
    assert eur_earliest < gbp_earliest  # EURUSD-OTC has deeper history, confirmed independently