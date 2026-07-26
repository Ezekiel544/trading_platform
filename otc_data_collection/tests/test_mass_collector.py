"""
Test suite for MassOTCCollector.

Uses a synthetic FakeIQOptionClient (deterministic, in-memory candle
generator) rather than the real IQ Option connector, so these tests
run offline and can precisely control history depth, network failures,
and malformed data -- exactly the conditions the Collector has to be
robust against.
"""

from __future__ import annotations

import tempfile
from datetime import datetime, timedelta, timezone

import pytest

from historical_data_engine.engine import HistoricalDataEngine
from historical_data_engine.storage.parquet_backend import ParquetStorageBackend
from historical_data_engine.models import Timeframe

from otc_data_collection.collector_checkpoint import CollectionCheckpointDatabase
from otc_data_collection.collector_models import CollectionPhase
from otc_data_collection.mass_collector import MassOTCCollector, CollectionAbortedError
from otc_data_collection.pair_discovery import StaticOTCPairList


class FakeIQOptionClient:
    """Generates deterministic OHLCV candles at `interval_seconds`
    spacing, backward from whatever `end_time` is requested, down to
    `data_start[active]`. A pair with no entry in `data_start` behaves
    like an IQ Option asset with no history at all (UNAVAILABLE).
    """

    def __init__(
        self,
        data_start: dict[str, datetime],
        price: float = 1.10000,
        fail_on_calls: set[int] | None = None,       # 1-indexed call numbers that raise once
        permanently_fail_after: int | None = None,    # 1-indexed call number; every call from here on raises
        corrupt_every_nth_candle: int | None = None,  # inject one malformed candle every N generated
    ):
        self.data_start = data_start
        self.price = price
        self.fail_on_calls = fail_on_calls or set()
        self.permanently_fail_after = permanently_fail_after
        self.corrupt_every_nth_candle = corrupt_every_nth_candle
        self.call_count = 0
        self._candles_generated = 0

    def connect(self) -> bool:
        return True

    def check_connect(self) -> bool:
        return True

    def _make_raw(self, ts: int) -> dict:
        self._candles_generated += 1
        if self.corrupt_every_nth_candle and self._candles_generated % self.corrupt_every_nth_candle == 0:
            # Malformed: high < low -- Candle's own validation must reject this.
            return {"from": ts, "open": self.price, "close": self.price, "max": 0.5, "min": 1.5, "volume": 1}
        return {"from": ts, "open": self.price, "close": self.price, "max": self.price, "min": self.price, "volume": 1}

    def get_candles(self, active: str, interval_seconds: int, count: int, end_time: float) -> list[dict]:
        self.call_count += 1
        if self.call_count in self.fail_on_calls:
            raise ConnectionError(f"simulated transient failure on call {self.call_count}")
        if self.permanently_fail_after is not None and self.call_count >= self.permanently_fail_after:
            raise ConnectionError(f"simulated permanent outage from call {self.permanently_fail_after}")

        earliest = self.data_start.get(active)
        if earliest is None:
            return []  # no history at all for this active -- e.g. delisted/unsupported

        aligned_end = int(end_time // interval_seconds) * interval_seconds
        earliest_ts = int(earliest.timestamp())

        out = []
        ts = aligned_end
        for _ in range(count):
            if ts < earliest_ts:
                break
            out.append(self._make_raw(ts))
            ts -= interval_seconds
        return out

    def start_candles_stream(self, active, interval_seconds):
        pass

    def get_realtime_candles(self, active, interval_seconds):
        return {}

    def stop_candles_stream(self, active, interval_seconds):
        pass


def _make_engine(tmp_path) -> HistoricalDataEngine:
    return HistoricalDataEngine(ParquetStorageBackend(tmp_path))


def _make_collector(client, engine, checkpoint_db=None, **kwargs) -> MassOTCCollector:
    return MassOTCCollector(
        client=client,
        engine=engine,
        checkpoint_db=checkpoint_db or CollectionCheckpointDatabase(),
        pair_source=StaticOTCPairList(["EURUSD-OTC"]),
        request_pacing_seconds=0.0,
        retry_backoff_base_seconds=0.0,  # no real sleeping in tests
        **kwargs,
    )


# -- tests ------------------------------------------------------------------

def test_full_backfill_reaches_target_boundary(tmp_path):
    earliest = datetime.now(timezone.utc) - timedelta(days=3)
    client = FakeIQOptionClient(data_start={"EURUSD-OTC": earliest})
    engine = _make_engine(tmp_path)
    collector = _make_collector(client, engine, batch_size=500)

    checkpoint = collector.collect_pair_timeframe("EURUSD-OTC", Timeframe.M5)

    assert checkpoint.phase == CollectionPhase.COMPLETE
    stored_min, stored_max = engine.date_range("EURUSD-OTC", Timeframe.M5)
    assert stored_min is not None
    # The Scanner's binary search narrows the boundary to within
    # _BINARY_SEARCH_PRECISION (1 hour), not to the exact candle -- so
    # the backfill's target (and therefore stored_min) can legitimately
    # land up to ~1 hour later than the true earliest candle.
    assert abs((stored_min - earliest).total_seconds()) <= 3600 + Timeframe.M5.seconds
    assert engine.candle_count("EURUSD-OTC", Timeframe.M5) > 0
    assert checkpoint.candles_written_total == engine.candle_count("EURUSD-OTC", Timeframe.M5)


def test_unsupported_timeframe_is_skipped_not_fabricated(tmp_path):
    # No entry in data_start -> the fake client reports no data at all,
    # exactly like an IQ Option asset that doesn't exist / isn't OTC.
    client = FakeIQOptionClient(data_start={})
    engine = _make_engine(tmp_path)
    collector = _make_collector(client, engine)

    checkpoint = collector.collect_pair_timeframe("EURUSD-OTC", Timeframe.M1)

    assert checkpoint.phase == CollectionPhase.UNSUPPORTED
    assert engine.candle_count("EURUSD-OTC", Timeframe.M1) == 0


def test_resume_after_interruption_continues_from_checkpoint_not_from_scratch(tmp_path):
    earliest = datetime.now(timezone.utc) - timedelta(days=10)
    client = FakeIQOptionClient(data_start={"EURUSD-OTC": earliest})
    engine = _make_engine(tmp_path)
    checkpoint_db = CollectionCheckpointDatabase()

    # First run: artificially interrupted after only 1 batch.
    collector_run1 = _make_collector(
        client, engine, checkpoint_db=checkpoint_db, batch_size=200, max_batches_per_job=1,
    )
    checkpoint_after_interrupt = collector_run1.collect_pair_timeframe("EURUSD-OTC", Timeframe.M1)

    assert checkpoint_after_interrupt.phase == CollectionPhase.BACKFILLING
    assert checkpoint_after_interrupt.cursor_ts is not None
    partial_count = engine.candle_count("EURUSD-OTC", Timeframe.M1)
    assert 0 < partial_count < 10 * 24 * 60  # got *some* data, not all ~14400 M1 candles

    calls_before_resume = client.call_count

    # Second run: brand-new collector instance (simulates process restart),
    # same checkpoint DB and same on-disk storage.
    collector_run2 = _make_collector(
        client, engine, checkpoint_db=checkpoint_db, batch_size=200, max_batches_per_job=100_000,
    )
    final_checkpoint = collector_run2.collect_pair_timeframe("EURUSD-OTC", Timeframe.M1)

    assert final_checkpoint.phase == CollectionPhase.COMPLETE
    total_count = engine.candle_count("EURUSD-OTC", Timeframe.M1)
    assert total_count > partial_count
    # The resumed run should not have re-walked candles it already had --
    # duplicate count stays at (or near) zero rather than scaling with
    # the full re-fetched history.
    assert final_checkpoint.candles_duplicate_total < partial_count
    assert client.call_count > calls_before_resume


def test_duplicate_prevention_on_overlapping_rerun(tmp_path):
    earliest = datetime.now(timezone.utc) - timedelta(days=2)
    client = FakeIQOptionClient(data_start={"EURUSD-OTC": earliest})
    engine = _make_engine(tmp_path)
    checkpoint_db = CollectionCheckpointDatabase()
    collector = _make_collector(client, engine, checkpoint_db=checkpoint_db, batch_size=500)

    collector.collect_pair_timeframe("EURUSD-OTC", Timeframe.M5)
    count_after_first_run = engine.candle_count("EURUSD-OTC", Timeframe.M5)
    assert count_after_first_run > 0

    # Force the exact same range to be re-walked, as if a second
    # collection pass were triggered over already-covered data.
    cp = checkpoint_db.get("EURUSD-OTC", Timeframe.M5.value)
    cp.phase = CollectionPhase.BACKFILLING
    cp.cursor_ts = None
    checkpoint_db.save(cp)

    collector.collect_pair_timeframe("EURUSD-OTC", Timeframe.M5)
    count_after_second_run = engine.candle_count("EURUSD-OTC", Timeframe.M5)

    # No new rows should have been created by re-fetching the same range.
    assert count_after_second_run == count_after_first_run


def test_corrupted_candles_are_skipped_not_stored(tmp_path):
    earliest = datetime.now(timezone.utc) - timedelta(hours=6)
    client = FakeIQOptionClient(
        data_start={"EURUSD-OTC": earliest},
        corrupt_every_nth_candle=5,  # every 5th generated candle has high < low
    )
    engine = _make_engine(tmp_path)
    collector = _make_collector(client, engine, batch_size=100)

    checkpoint = collector.collect_pair_timeframe("EURUSD-OTC", Timeframe.M1)

    assert checkpoint.phase == CollectionPhase.COMPLETE
    assert checkpoint.candles_corrupted_total > 0
    stored = engine.get_candles("EURUSD-OTC", Timeframe.M1)
    # Every stored candle must be internally valid (re-validated on read
    # since Candle enforces this in __post_init__ at construction time --
    # here we just confirm none of the corrupted ones leaked through by
    # checking the count lines up with written-minus-corrupted).
    assert len(stored) == checkpoint.candles_written_total
    assert len(stored) > 0


def test_partial_download_then_permanent_outage_marks_error_and_is_retryable_later(tmp_path):
    earliest = datetime.now(timezone.utc) - timedelta(days=5)
    client = FakeIQOptionClient(
        data_start={"EURUSD-OTC": earliest},
        # High enough that the History Scanner's ~11 boundary-probing
        # calls complete first, so the outage hits mid-backfill (after
        # some real candles have already been fetched and persisted)
        # rather than during scanning.
        permanently_fail_after=30,
    )
    engine = _make_engine(tmp_path)
    checkpoint_db = CollectionCheckpointDatabase()
    collector = _make_collector(
        client, engine, checkpoint_db=checkpoint_db, batch_size=200, max_retries=2,
    )

    with pytest.raises(CollectionAbortedError):
        collector.collect_pair_timeframe("EURUSD-OTC", Timeframe.M1)

    cp = checkpoint_db.get("EURUSD-OTC", Timeframe.M1.value)
    assert cp.phase == CollectionPhase.ERROR
    assert cp.error_message is not None
    # Whatever candles were fetched before the outage must still be safely
    # persisted -- a partial download is not a lost download.
    assert engine.candle_count("EURUSD-OTC", Timeframe.M1) > 0


def test_collect_all_continues_past_one_failed_job(tmp_path):
    earliest_good = datetime.now(timezone.utc) - timedelta(hours=3)
    client = FakeIQOptionClient(
        data_start={"EURUSD-OTC": earliest_good, "GBPUSD-OTC": earliest_good},
        permanently_fail_after=2,
    )
    engine = _make_engine(tmp_path)
    checkpoint_db = CollectionCheckpointDatabase()
    collector = MassOTCCollector(
        client=client, engine=engine, checkpoint_db=checkpoint_db,
        pair_source=StaticOTCPairList(["EURUSD-OTC", "GBPUSD-OTC"]),
        batch_size=500, max_retries=1, retry_backoff_base_seconds=0.0,
    )

    # Should not raise -- collect_all is responsible for isolating
    # per-job failures so one bad pair doesn't kill the whole run.
    checkpoints = collector.collect_all(timeframes=[Timeframe.M1])

    statuses = {(cp.pair, cp.timeframe): cp.phase for cp in checkpoints}
    assert CollectionPhase.ERROR in statuses.values()


def test_storage_integrity_and_historical_data_engine_compatibility(tmp_path):
    earliest = datetime.now(timezone.utc) - timedelta(days=1)
    client = FakeIQOptionClient(data_start={"EURUSD-OTC": earliest})
    engine = _make_engine(tmp_path)
    collector = _make_collector(client, engine, batch_size=300)

    collector.collect_pair_timeframe("EURUSD-OTC", Timeframe.M1)

    # Read back exactly the way Indicator/Strategy/Backtesting engines
    # would -- no knowledge of the Collector required.
    df = engine.get_candles("EURUSD-OTC", Timeframe.M1)
    assert not df.empty
    assert list(df["timestamp"]) == sorted(df["timestamp"])
    assert df["timestamp"].is_unique

    summary = engine.summary()
    row = summary[(summary["pair"] == "EURUSD-OTC") & (summary["timeframe"] == "M1")].iloc[0]
    assert row["candles"] == len(df)
    assert row["start"] is not None and row["end"] is not None


def test_resume_is_a_no_op_when_already_complete(tmp_path):
    earliest = datetime.now(timezone.utc) - timedelta(hours=2)
    client = FakeIQOptionClient(data_start={"EURUSD-OTC": earliest})
    engine = _make_engine(tmp_path)
    checkpoint_db = CollectionCheckpointDatabase(str(tmp_path / "checkpoints.db"))
    collector = _make_collector(client, engine, checkpoint_db=checkpoint_db, batch_size=500)

    collector.collect_pair_timeframe("EURUSD-OTC", Timeframe.M1)
    calls_after_first_completion = client.call_count

    # collect_all should recognize the job is COMPLETE and do no further work.
    collector.collect_all(pairs=["EURUSD-OTC"], timeframes=[Timeframe.M1])

    assert client.call_count == calls_after_first_completion


def test_stale_error_message_is_cleared_on_retry(tmp_path):
    """A checkpoint that previously errored, then succeeds on a later
    attempt, must not keep displaying the old error -- otherwise
    --status is permanently misleading about a since-resolved outage."""
    earliest = datetime.now(timezone.utc) - timedelta(hours=3)
    checkpoint_db = CollectionCheckpointDatabase()
    engine = _make_engine(tmp_path)

    failing_client = FakeIQOptionClient(data_start={"EURUSD-OTC": earliest}, permanently_fail_after=1)
    collector_during_outage = _make_collector(
        failing_client, engine, checkpoint_db=checkpoint_db, max_retries=1,
    )
    with pytest.raises(CollectionAbortedError):
        collector_during_outage.collect_pair_timeframe("EURUSD-OTC", Timeframe.M1)
    assert checkpoint_db.get("EURUSD-OTC", Timeframe.M1.value).error_message is not None

    recovered_client = FakeIQOptionClient(data_start={"EURUSD-OTC": earliest})
    collector_after = _make_collector(
        recovered_client, engine, checkpoint_db=checkpoint_db,
        scan_db=collector_during_outage.scan_db,
    )
    cp = collector_after.collect_pair_timeframe("EURUSD-OTC", Timeframe.M1)
    assert cp.phase == CollectionPhase.COMPLETE
    assert cp.error_message is None


def test_scan_failure_is_not_cached_permanently(tmp_path):
    """A transient outage during scanning must not poison the scan
    cache -- once the outage clears, a resumed run has to actually
    retry the scan rather than replaying a stale ERROR forever."""
    earliest = datetime.now(timezone.utc) - timedelta(hours=5)
    checkpoint_db = CollectionCheckpointDatabase()

    failing_client = FakeIQOptionClient(
        data_start={"EURUSD-OTC": earliest}, permanently_fail_after=1,
    )
    engine = _make_engine(tmp_path)
    collector_during_outage = _make_collector(
        failing_client, engine, checkpoint_db=checkpoint_db, max_retries=1,
    )
    with pytest.raises(CollectionAbortedError):
        collector_during_outage.collect_pair_timeframe("EURUSD-OTC", Timeframe.M1)

    cp = checkpoint_db.get("EURUSD-OTC", Timeframe.M1.value)
    assert cp.phase == CollectionPhase.ERROR

    # Outage clears -- a fresh client with no failures, same checkpoint
    # and scan-cache state (simulating a second `--resume` invocation).
    recovered_client = FakeIQOptionClient(data_start={"EURUSD-OTC": earliest})
    collector_after_recovery = _make_collector(
        recovered_client, engine, checkpoint_db=checkpoint_db,
        scan_db=collector_during_outage.scan_db,
    )
    final_checkpoint = collector_after_recovery.collect_pair_timeframe("EURUSD-OTC", Timeframe.M1)

    assert final_checkpoint.phase == CollectionPhase.COMPLETE
    assert engine.candle_count("EURUSD-OTC", Timeframe.M1) > 0