"""Tests for ScanResultsDatabase: persistence and resumability."""

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from otc_data_collection.storage import ScanResultsDatabase
from otc_data_collection.models import ScanResult, ScanStatus


def _result(active="EURUSD-OTC", timeframe="M1", status=ScanStatus.AVAILABLE, scanned_at=None):
    return ScanResult(
        active=active, timeframe=timeframe, status=status,
        earliest_available=datetime(2023, 1, 1, tzinfo=timezone.utc) if status == ScanStatus.AVAILABLE else None,
        estimated_total_candles=100000 if status == ScanStatus.AVAILABLE else None,
        probe_count=20, scan_duration_seconds=0.5,
        scanned_at=scanned_at or datetime.now(timezone.utc),
    )


@pytest.fixture
def db():
    return ScanResultsDatabase(":memory:")


def test_save_and_get_scan_result(db):
    db.save_scan_result(_result())
    fetched = db.get_scan_result("EURUSD-OTC", "M1")
    assert fetched["status"] == "AVAILABLE"
    assert fetched["estimated_total_candles"] == 100000


def test_get_missing_result_returns_none(db):
    assert db.get_scan_result("NOPE-OTC", "M1") is None


def test_pairs_needing_scan_excludes_completed(db):
    db.save_scan_result(_result("EURUSD-OTC", "M1"))
    needed = db.pairs_needing_scan(["EURUSD-OTC", "GBPUSD-OTC"], ["M1", "M5"])
    assert ("EURUSD-OTC", "M1") not in needed
    assert len(needed) == 3


def test_pairs_needing_scan_with_empty_database_needs_everything(db):
    needed = db.pairs_needing_scan(["EURUSD-OTC"], ["M1", "M5"])
    assert len(needed) == 2


def test_pairs_needing_scan_respects_max_age(db):
    old_scan = _result("EURUSD-OTC", "M1", scanned_at=datetime.now(timezone.utc) - timedelta(days=30))
    db.save_scan_result(old_scan)
    # fresh enough with a generous max_age -> not needed
    assert ("EURUSD-OTC", "M1") not in db.pairs_needing_scan(["EURUSD-OTC"], ["M1"], max_age=timedelta(days=60))
    # stale relative to a strict max_age -> needed again
    assert ("EURUSD-OTC", "M1") in db.pairs_needing_scan(["EURUSD-OTC"], ["M1"], max_age=timedelta(days=1))


def test_all_results_returns_dataframe(db):
    db.save_scan_result(_result("EURUSD-OTC", "M1"))
    db.save_scan_result(_result("GBPUSD-OTC", "M5", status=ScanStatus.UNAVAILABLE))
    df = db.all_results()
    assert len(df) == 2


def test_summary_groups_by_status(db):
    db.save_scan_result(_result("EURUSD-OTC", "M1", status=ScanStatus.AVAILABLE))
    db.save_scan_result(_result("GBPUSD-OTC", "M1", status=ScanStatus.AVAILABLE))
    db.save_scan_result(_result("FAKE-OTC", "M1", status=ScanStatus.UNAVAILABLE))
    summary = db.summary()
    available_row = summary[summary["status"] == "AVAILABLE"]
    assert available_row.iloc[0]["count"] == 2


def test_save_scan_result_overwrites_on_rescan(db):
    db.save_scan_result(_result("EURUSD-OTC", "M1", status=ScanStatus.UNAVAILABLE))
    db.save_scan_result(_result("EURUSD-OTC", "M1", status=ScanStatus.AVAILABLE))
    fetched = db.get_scan_result("EURUSD-OTC", "M1")
    assert fetched["status"] == "AVAILABLE"  # latest scan wins, not duplicated
    assert len(db.all_results()) == 1