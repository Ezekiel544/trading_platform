"""
Mass OTC Historical Data Collector.

Purpose: given the History Scanner's answer to "how far back does data
go for this pair/timeframe", download *all* of it -- every supported
OTC pair, every timeframe IQ Option actually supports -- and persist
it through the existing Historical Data Engine, so every downstream
module (Indicator Engine, Strategy Engine, Filter Engine, Backtesting
Engine, Optimizer, Analytics Engine, and future AI modules) can read
it without knowing the Collector ever ran.

Design principles, matched to the platform's existing patterns:

- No new storage format. Every candle is written via
  `HistoricalDataEngine.ingest_candles`, exactly like
  `IQOptionCandleProvider` does elsewhere in this platform -- the
  Collector's whole job is producing well-formed `Candle` objects and
  handing them to the engine already-batched.
- Resumability follows the exact shape of `ScanResultsDatabase` /
  `HistoryScanner.scan_all(on_result=...)`: progress is checkpointed to
  disk after every batch (`CollectionCheckpointDatabase`), so an
  interrupted run -- crash, Ctrl-C, network drop, power loss -- picks
  back up from `cursor_ts` on the next call instead of re-walking
  history it already has.
- Never fabricates timeframes. A (pair, timeframe) combination the
  History Scanner reports as `UNAVAILABLE` is marked UNSUPPORTED and
  skipped -- it is never silently invented or assumed collectible.
- Duplicate-safety is layered: candles are de-duplicated by timestamp
  within each fetched batch, and `ParquetStorageBackend.write()`
  de-duplicates again against whatever's already on disk (documented
  `drop_duplicates(subset="timestamp", keep="last")` behavior) -- so a
  batch that partially overlaps already-stored data, or a job re-run
  from scratch, can never create duplicate rows.
- Corrupted-candle-safety: any raw candle that fails to become a valid
  `Candle` (the model's own OHLC sanity checks, or a missing/malformed
  field) is logged and skipped rather than crashing the run or writing
  bad data.
"""

from __future__ import annotations

import logging
import time
from dataclasses import replace
from datetime import datetime, timezone
from typing import Callable, Optional

from historical_data_engine.engine import HistoricalDataEngine
from historical_data_engine.ingestion.iqoption_provider import IQOptionClient
from historical_data_engine.models import Candle, Timeframe

from .collector_checkpoint import CollectionCheckpointDatabase
from .collector_models import CollectionCheckpoint, CollectionPhase, CollectionProgressEvent
from .history_scanner import HistoryScanner
from .models import ScanStatus
from .pair_discovery import OTCPairSource, StaticOTCPairList
from .storage import ScanResultsDatabase

logger = logging.getLogger("otc_data_collection.mass_collector")

ProgressCallback = Callable[[CollectionProgressEvent], None]


class CollectionAbortedError(Exception):
    """Raised internally when a job exhausts its retries; caught by
    `collect_all` so one bad pair/timeframe doesn't stop the run."""


def _parse_raw_candle(raw: dict, pair: str, timeframe: Timeframe) -> Candle:
    """Same field-mapping convention as
    `iqoption_provider._default_candle_parser`, kept local so the
    Collector doesn't depend on a private helper from another module.
    Raises on malformed input -- callers treat that as a corrupted
    candle, not a fatal error."""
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


class MassOTCCollector:
    def __init__(
        self,
        client: IQOptionClient,
        engine: HistoricalDataEngine,
        checkpoint_db: CollectionCheckpointDatabase,
        pair_source: Optional[OTCPairSource] = None,
        scanner: Optional[HistoryScanner] = None,
        scan_db: Optional[ScanResultsDatabase] = None,
        timeframes: Optional[list[Timeframe]] = None,
        batch_size: int = 1000,
        request_pacing_seconds: float = 0.0,
        max_retries: int = 5,
        retry_backoff_base_seconds: float = 1.0,
        max_batches_per_job: int = 200_000,
        candle_parser: Callable[[dict, str, Timeframe], Candle] = _parse_raw_candle,
        on_progress: Optional[ProgressCallback] = None,
    ):
        self.client = client
        self.engine = engine
        self.checkpoint_db = checkpoint_db
        self.pair_source = pair_source or StaticOTCPairList()
        self.scanner = scanner or HistoryScanner(client, request_pacing_seconds=request_pacing_seconds)
        self.scan_db = scan_db or ScanResultsDatabase()
        self.timeframes = timeframes or list(Timeframe)
        self.batch_size = batch_size
        self.request_pacing_seconds = request_pacing_seconds
        self.max_retries = max_retries
        self.retry_backoff_base_seconds = retry_backoff_base_seconds
        self.max_batches_per_job = max_batches_per_job
        self.candle_parser = candle_parser
        self.on_progress = on_progress

    # -- public entry points -------------------------------------------------

    def collect_all(
        self,
        pairs: Optional[list[str]] = None,
        timeframes: Optional[list[Timeframe]] = None,
    ) -> list[CollectionCheckpoint]:
        """Collect every (pair, timeframe) combination. Automatically
        skips work already marked COMPLETE or UNSUPPORTED in the
        checkpoint DB -- calling this again after an interruption (or
        just periodically) only does the work that's still needed."""
        pairs = pairs or self.pair_source.list_otc_pairs()
        timeframes = timeframes or self.timeframes

        jobs = [(pair, tf.value) for pair in pairs for tf in timeframes]
        pending = self.checkpoint_db.jobs_needing_work(jobs)

        logger.info(
            "collect_all: %d total jobs, %d need work (%d already complete/unsupported)",
            len(jobs), len(pending), len(jobs) - len(pending),
        )

        for pair, tf_value in pending:
            timeframe = Timeframe(tf_value)
            try:
                self.collect_pair_timeframe(pair, timeframe)
            except CollectionAbortedError as e:
                logger.error("Giving up on %s/%s after retries: %s", pair, tf_value, e)
                # already checkpointed as ERROR inside collect_pair_timeframe;
                # continue with the rest of the universe rather than aborting
                # the whole run over one bad pair/timeframe.
                continue

        return self.checkpoint_db.all_checkpoints()

    def collect_pair_timeframe(self, pair: str, timeframe: Timeframe) -> CollectionCheckpoint:
        checkpoint = self.checkpoint_db.get(pair, timeframe.value) or CollectionCheckpoint(
            pair=pair, timeframe=timeframe.value, phase=CollectionPhase.PENDING,
        )

        if checkpoint.phase in (CollectionPhase.COMPLETE, CollectionPhase.UNSUPPORTED):
            return checkpoint

        checkpoint.error_message = None  # clear any stale message from a prior failed attempt before retrying

        if checkpoint.target_earliest_ts is None:
            checkpoint.phase = CollectionPhase.SCANNING
            self.checkpoint_db.save(checkpoint)

            scan_result = self._scan_with_cache(pair, timeframe)
            if scan_result.status == ScanStatus.UNAVAILABLE:
                checkpoint.phase = CollectionPhase.UNSUPPORTED
                self.checkpoint_db.save(checkpoint)
                logger.info("%s/%s: no data available -- skipping (not fabricating)", pair, timeframe.value)
                return checkpoint
            if scan_result.status == ScanStatus.ERROR:
                checkpoint.phase = CollectionPhase.ERROR
                checkpoint.error_message = f"scan failed: {scan_result.error_message}"
                self.checkpoint_db.save(checkpoint)
                raise CollectionAbortedError(checkpoint.error_message)

            # AVAILABLE or LOWER_BOUND_ONLY: proceed with whatever
            # boundary we found. LOWER_BOUND_ONLY means the true
            # earliest point may be further back than this -- a later
            # re-scan with wider probe offsets could push it back
            # further, which just means more work for a future run,
            # not incorrect data now.
            checkpoint.target_earliest_ts = scan_result.earliest_available
            self.checkpoint_db.save(checkpoint)

        existing_min, existing_max = self.engine.date_range(pair, timeframe)

        # Phase 1: top up any gap between what we already have and "now"
        # (covers candles that appeared since the last run, and gaps
        # left by a run that was interrupted mid-backfill).
        if existing_max is not None:
            checkpoint.phase = CollectionPhase.TOPPING_UP
            self.checkpoint_db.save(checkpoint)
            self._paginate_and_store(
                pair, timeframe, checkpoint,
                from_cursor=checkpoint.top_up_cursor_ts or datetime.now(timezone.utc),
                stop_at=existing_max,
                cursor_field="top_up_cursor_ts",
            )

        # Phase 2: backfill from where the backward walk left off (or
        # from the oldest stored candle, or from "now" on a first-ever
        # run) down to the scanner-reported boundary.
        checkpoint.phase = CollectionPhase.BACKFILLING
        self.checkpoint_db.save(checkpoint)
        start_cursor = checkpoint.cursor_ts or existing_min or datetime.now(timezone.utc)
        reached_target = self._paginate_and_store(
            pair, timeframe, checkpoint,
            from_cursor=start_cursor,
            stop_at=checkpoint.target_earliest_ts,
            cursor_field="cursor_ts",
        )

        if reached_target:
            checkpoint.phase = CollectionPhase.COMPLETE
        # else: exhausted max_batches_per_job or hit an unrecoverable
        # error partway through -- phase stays BACKFILLING (or ERROR,
        # set inside _paginate_and_store) so the next run resumes from
        # exactly the last saved cursor_ts.
        self.checkpoint_db.save(checkpoint)
        return checkpoint

    # -- internals ------------------------------------------------------------

    def _scan_with_cache(self, pair: str, timeframe: Timeframe):
        cached = self.scan_db.get_scan_result(pair, timeframe.value)
        if cached is not None and cached["status"] != ScanStatus.ERROR.value:
            from .models import ScanResult
            return ScanResult(
                active=cached["active"], timeframe=cached["timeframe"],
                status=ScanStatus(cached["status"]),
                earliest_available=(
                    datetime.fromisoformat(cached["earliest_available"])
                    if cached["earliest_available"] else None
                ),
                estimated_total_candles=cached["estimated_total_candles"],
                probe_count=cached["probe_count"],
                scan_duration_seconds=cached["scan_duration_seconds"],
                scanned_at=datetime.fromisoformat(cached["scanned_at"]),
                error_message=cached["error_message"],
            )
        # No usable cache entry -- either never scanned, or the last
        # scan attempt errored out (e.g. a transient outage) and
        # deserves a fresh attempt rather than being stuck forever.
        result = self.scanner.scan_pair_timeframe(pair, timeframe)
        self.scan_db.save_scan_result(result)
        return result

    def _fetch_with_retry(
        self, active: str, interval_seconds: int, cursor_ts: float, checkpoint: CollectionCheckpoint,
    ) -> list[dict]:
        last_error: Optional[Exception] = None
        for attempt in range(self.max_retries):
            if self.request_pacing_seconds:
                time.sleep(self.request_pacing_seconds)
            try:
                return self.client.get_candles(active, interval_seconds, self.batch_size, cursor_ts)
            except Exception as e:  # noqa: BLE001 -- any connector/network failure is retryable
                last_error = e
                checkpoint.retries_total += 1
                backoff = self.retry_backoff_base_seconds * (2 ** attempt)
                logger.warning(
                    "get_candles(%s) failed (attempt %d/%d): %s -- retrying in %.1fs",
                    active, attempt + 1, self.max_retries, e, backoff,
                )
                time.sleep(backoff)
        checkpoint.phase = CollectionPhase.ERROR
        checkpoint.error_message = f"get_candles failed after {self.max_retries} retries: {last_error}"
        self.checkpoint_db.save(checkpoint)
        raise CollectionAbortedError(checkpoint.error_message)

    def _paginate_and_store(
        self,
        pair: str,
        timeframe: Timeframe,
        checkpoint: CollectionCheckpoint,
        from_cursor: datetime,
        stop_at: Optional[datetime],
        cursor_field: str,
    ) -> bool:
        """Fetches backward in batches starting at `from_cursor`,
        writing (and checkpointing) after every single batch, until
        either `stop_at` is reached, the connector runs out of data, or
        `max_batches_per_job` is hit as a hard safety bound. Returns
        True if it stopped because it reached `stop_at` (i.e. this leg
        of the job is genuinely done), False if it stopped early for
        any other reason (caller should treat the job as still
        in-progress and resumable)."""
        interval = timeframe.seconds
        cursor = from_cursor
        batches_this_call = 0

        while batches_this_call < self.max_batches_per_job:
            if stop_at is not None and cursor <= stop_at:
                return True

            raw_batch = self._fetch_with_retry(pair, interval, cursor.timestamp(), checkpoint)
            batches_this_call += 1
            checkpoint.batches_fetched_total += 1

            if not raw_batch:
                # Connector has no more data going further back than
                # this -- treat as "reached the real boundary", even if
                # it's later than a LOWER_BOUND_ONLY scanner estimate.
                return True

            valid_candles: list[Candle] = []
            for raw in raw_batch:
                try:
                    candle = self.candle_parser(raw, pair, timeframe)
                except Exception as e:
                    checkpoint.candles_corrupted_total += 1
                    logger.warning("Discarding corrupted candle for %s/%s: %s (%s)", pair, timeframe.value, e, raw)
                    continue
                if stop_at is not None and candle.timestamp < stop_at:
                    continue  # don't walk past the boundary we're aiming for
                valid_candles.append(candle)

            # De-duplicate within the batch itself (defense-in-depth --
            # the storage layer also de-duplicates against disk).
            deduped: dict[datetime, Candle] = {}
            for c in valid_candles:
                if c.timestamp in deduped:
                    checkpoint.candles_duplicate_total += 1
                deduped[c.timestamp] = c
            batch_candles = sorted(deduped.values(), key=lambda c: c.timestamp)

            if batch_candles:
                write_result = self.engine.ingest_candles(batch_candles)
                rows_written = write_result.get(f"{pair}:{timeframe.value}", 0)
                checkpoint.candles_duplicate_total += max(0, len(batch_candles) - rows_written)
                checkpoint.candles_written_total += rows_written

            earliest_in_batch = min(c.timestamp for c in valid_candles) if valid_candles else cursor
            next_cursor = min(earliest_in_batch, cursor)

            setattr(checkpoint, cursor_field, next_cursor)
            self.checkpoint_db.save(checkpoint)

            if self.on_progress is not None:
                self.on_progress(CollectionProgressEvent(
                    pair=pair, timeframe=timeframe.value, phase=checkpoint.phase,
                    batch_candles=len(batch_candles), candles_written_total=checkpoint.candles_written_total,
                    cursor_ts=next_cursor, target_earliest_ts=checkpoint.target_earliest_ts,
                ))

            if len(raw_batch) < self.batch_size:
                # Short batch: connector has nothing further back than
                # this point -- boundary reached even if it's short of
                # `stop_at` (e.g. a LOWER_BOUND_ONLY estimate that was
                # too conservative).
                return True

            if next_cursor >= cursor:
                # Cursor isn't moving backward -- connector isn't
                # paginating further. Stop rather than loop forever.
                return True

            cursor = next_cursor

        logger.warning(
            "%s/%s: hit max_batches_per_job=%d without reaching the target boundary -- "
            "will resume from cursor_ts=%s on the next call",
            pair, timeframe.value, self.max_batches_per_job, checkpoint.cursor_ts,
        )
        return False