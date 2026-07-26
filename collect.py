#!/usr/bin/env python3
"""
collect.py -- CLI entry point for the Mass OTC Historical Data
Collector.

Usage:
    python collect.py --all
    python collect.py --pair EURUSD-OTC --timeframe M1
    python collect.py --resume
    python collect.py --status
    python collect.py --verify

--all and --resume both drive MassOTCCollector.collect_pair_timeframe
over the full (pair, timeframe) universe; they are intentionally the
same operation under the hood, because the checkpoint database already
makes every run resumable -- there is no separate "resume mode" to get
out of sync with "fresh mode". --resume exists as an explicit, readable
command for "the last run got interrupted, continue it" even though
--all would do exactly the same thing.

--status reads the checkpoint database and the Historical Data Engine
without touching the network at all -- safe to run anytime, including
while a collection is running in another terminal.

--verify re-reads everything actually written to disk and checks it
against the same invariants `Candle` enforces on the way in (no
high < low, open/close within [low, high], no NaNs, no duplicate or
out-of-order timestamps) -- a corrupted-on-disk detector independent
of whatever the Collector believed it wrote.
"""

from __future__ import annotations

import argparse
import logging
import math
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

logging.basicConfig(level=logging.INFO, format="%(message)s")

from historical_data_engine.engine import HistoricalDataEngine
from historical_data_engine.models import Timeframe
from historical_data_engine.storage.parquet_backend import ParquetStorageBackend

from otc_data_collection.collector_checkpoint import CollectionCheckpointDatabase
from otc_data_collection.collector_models import CollectionCheckpoint, CollectionPhase, CollectionProgressEvent
from otc_data_collection.mass_collector import CollectionAbortedError, MassOTCCollector
from otc_data_collection.pair_discovery import ClientBackedOTCPairSource, StaticOTCPairList
from otc_data_collection.storage import ScanResultsDatabase

def _load_dotenv_fallback() -> None:
    """Minimal .env loader used only if python-dotenv isn't installed --
    so credentials in a project-root .env are picked up either way."""
    env_path = Path(".env")
    if not env_path.exists():
        return
    for line in env_path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    _load_dotenv_fallback()


# -- formatting helpers -----------------------------------------------------

def _format_duration(seconds: Optional[float]) -> str:
    if seconds is None or not math.isfinite(seconds) or seconds < 0:
        return "--:--:--"
    seconds = int(seconds)
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def _print_over(line: str) -> None:
    """Overwrite the current terminal line -- used for the live,
    continuously-updating progress readout during a single job."""
    width = shutil.get_terminal_size((100, 20)).columns
    sys.stdout.write("\r" + line[:width].ljust(width))
    sys.stdout.flush()


# -- live progress reporting -------------------------------------------------

class ProgressReporter:
    """Turns raw CollectionProgressEvents into a live one-line-per-job
    progress readout: phase, candles fetched, download speed, and an
    ETA for the BACKFILLING leg (the only leg with a known target --
    SCANNING and TOPPING_UP don't have a stable "total" to estimate
    against, so they show elapsed time instead of an ETA)."""

    def __init__(self):
        self._jobs: dict[tuple[str, str], dict] = {}

    def __call__(self, event: CollectionProgressEvent) -> None:
        key = (event.pair, event.timeframe)
        now = time.monotonic()
        state = self._jobs.setdefault(key, {
            "start_wall": now,
            "start_cursor": event.cursor_ts,
            "candles_this_leg": 0,
        })
        # A new leg (e.g. TOPPING_UP -> BACKFILLING) resets the speed/ETA
        # baseline so an old leg's timing doesn't distort the new one's.
        if state.get("phase") != event.phase:
            state["start_wall"] = now
            state["start_cursor"] = event.cursor_ts
            state["candles_this_leg"] = 0
            state["phase"] = event.phase

        state["candles_this_leg"] += event.batch_candles
        elapsed = now - state["start_wall"]
        speed = state["candles_this_leg"] / elapsed if elapsed > 0.05 else None

        eta_str = "--:--:--"
        if (
            event.phase == CollectionPhase.BACKFILLING
            and event.target_earliest_ts is not None
            and event.cursor_ts is not None
            and state["start_cursor"] is not None
            and elapsed > 0.05
        ):
            total_span = (state["start_cursor"] - event.target_earliest_ts).total_seconds()
            remaining_span = (event.cursor_ts - event.target_earliest_ts).total_seconds()
            if total_span > 0:
                frac_done = min(1.0, max(0.0, 1 - (remaining_span / total_span)))
                if frac_done > 0.001:
                    eta_str = _format_duration((elapsed / frac_done) - elapsed)

        cursor_str = event.cursor_ts.strftime("%Y-%m-%d %H:%M") if event.cursor_ts else "--"
        speed_str = f"{speed:7.1f} c/s" if speed is not None else "    -- c/s"
        _print_over(
            f"  [{event.pair}/{event.timeframe}] {event.phase.value:<11} "
            f"candles={event.candles_written_total:>9,} "
            f"speed={speed_str}  eta={eta_str}  cursor->{cursor_str}"
        )

    def finish_job(self) -> None:
        sys.stdout.write("\n")
        sys.stdout.flush()


# -- client / storage construction ------------------------------------------

def build_engine(data_dir: Path) -> HistoricalDataEngine:
    storage_root = data_dir / "historical_candles"
    return HistoricalDataEngine(ParquetStorageBackend(storage_root))


def build_client(account_type: str):
    """Constructed lazily and only for commands that actually need the
    network (--all / --pair / --resume) -- --status and --verify never
    import or touch this, so they work fully offline."""
    email = os.environ.get("IQ_OPTION_EMAIL")
    password = os.environ.get("IQ_OPTION_PASSWORD")
    if not email or not password:
        print(
            "Missing credentials: set IQ_OPTION_EMAIL and IQ_OPTION_PASSWORD "
            "(e.g. in a .env file in the project root).",
            file=sys.stderr,
        )
        sys.exit(1)
    try:
        from my_iqoption_connector import MyIQOptionClient
    except ImportError as e:
        print(f"Could not import the IQ Option connector: {e}", file=sys.stderr)
        sys.exit(1)

    client = MyIQOptionClient(email, password, account_type=account_type)
    print(f"Connecting to IQ Option ({account_type})...")
    try:
        client.connect()
    except Exception as e:
        print(
            f"Could not connect to IQ Option: {e}\n"
            "This usually means there's no internet connection right now, or IQ Option's "
            "servers are unreachable. Check your connection and re-run with --resume.",
            file=sys.stderr,
        )
        sys.exit(1)
    print("Connected.")
    return client


# -- job execution ------------------------------------------------------------

def _print_job_result(checkpoint: CollectionCheckpoint) -> None:
    marker = {
        CollectionPhase.COMPLETE: "DONE",
        CollectionPhase.UNSUPPORTED: "SKIP",
        CollectionPhase.ERROR: "FAIL",
    }.get(checkpoint.phase, checkpoint.phase.value)
    print(
        f"  -> {marker:<5} candles_written={checkpoint.candles_written_total:,}  "
        f"corrupted={checkpoint.candles_corrupted_total}  "
        f"duplicates_avoided={checkpoint.candles_duplicate_total}  "
        f"retries={checkpoint.retries_total}"
        + (f"  error={checkpoint.error_message}" if checkpoint.error_message else "")
    )


def run_single(collector: MassOTCCollector, pair: str, timeframe: Timeframe) -> int:
    print(f"Collecting {pair} / {timeframe.value}")
    try:
        checkpoint = collector.collect_pair_timeframe(pair, timeframe)
    except CollectionAbortedError as e:
        collector.on_progress.finish_job() if isinstance(collector.on_progress, ProgressReporter) else None
        print(f"  -> FAIL {e}", file=sys.stderr)
        return 1
    if isinstance(collector.on_progress, ProgressReporter):
        collector.on_progress.finish_job()
    _print_job_result(checkpoint)
    return 0 if checkpoint.phase != CollectionPhase.ERROR else 1


def run_retry_unsupported(collector: MassOTCCollector) -> int:
    """Resets every job currently marked UNSUPPORTED back to PENDING and
    re-attempts it. UNSUPPORTED is treated as 'done' by every other
    mode (--all, --resume, --retry-errors), which is correct in
    general -- but a verdict reached before a fix like the asset-ID-
    table refresh may simply have been wrong at the time. This is the
    explicit, deliberate way to re-open those verdicts; nothing else
    does it automatically."""
    unsupported = [
        cp for cp in collector.checkpoint_db.all_checkpoints()
        if cp.phase == CollectionPhase.UNSUPPORTED
    ]
    if not unsupported:
        print("No jobs are currently marked UNSUPPORTED -- nothing to retry.")
        return 0

    print(f"Re-checking {len(unsupported)} job(s) previously marked UNSUPPORTED "
          f"(skipping live pair discovery).\n")

    had_failure = False
    newly_supported = 0
    started_at = time.monotonic()
    for i, cp in enumerate(unsupported, start=1):
        timeframe = Timeframe(cp.timeframe)
        # Reset to a fresh PENDING checkpoint so collect_pair_timeframe
        # doesn't short-circuit on the old UNSUPPORTED/COMPLETE check.
        fresh = CollectionCheckpoint(pair=cp.pair, timeframe=cp.timeframe, phase=CollectionPhase.PENDING)
        collector.checkpoint_db.save(fresh)
        # Also clear the cached scan verdict -- otherwise the scan
        # cache would just replay the old UNAVAILABLE result instead of
        # actually re-scanning with the fixed asset table.
        collector.scan_db.delete_scan_result(cp.pair, cp.timeframe)

        print(f"[{i}/{len(unsupported)}] {cp.pair} / {timeframe.value}")
        try:
            result = collector.collect_pair_timeframe(cp.pair, timeframe)
        except CollectionAbortedError as e:
            if isinstance(collector.on_progress, ProgressReporter):
                collector.on_progress.finish_job()
            print(f"  -> FAIL {e}", file=sys.stderr)
            had_failure = True
            continue
        if isinstance(collector.on_progress, ProgressReporter):
            collector.on_progress.finish_job()
        _print_job_result(result)
        if result.phase == CollectionPhase.ERROR:
            had_failure = True
        elif result.phase == CollectionPhase.COMPLETE:
            newly_supported += 1

    elapsed = time.monotonic() - started_at
    print(f"\nRe-check finished in {_format_duration(elapsed)}. "
          f"{newly_supported} job(s) newly have real data.")
    if had_failure:
        print("Some jobs failed -- re-run with --retry-errors once your connection is stable.")
    return 1 if had_failure else 0


def run_retry_errors(collector: MassOTCCollector) -> int:
    """Retries only jobs currently marked ERROR. Deliberately does NOT
    call pair_source.list_otc_pairs() -- the pairs to retry are already
    known from the checkpoint database (recorded during a previous
    successful discovery), so this works even when live discovery is
    currently timing out on a flaky connection."""
    error_checkpoints = [
        cp for cp in collector.checkpoint_db.all_checkpoints()
        if cp.phase == CollectionPhase.ERROR
    ]
    if not error_checkpoints:
        print("No jobs are currently marked ERROR -- nothing to retry.")
        return 0

    print(f"Retrying {len(error_checkpoints)} job(s) previously marked ERROR "
          f"(skipping live pair discovery).\n")

    had_failure = False
    started_at = time.monotonic()
    for i, cp in enumerate(error_checkpoints, start=1):
        timeframe = Timeframe(cp.timeframe)
        print(f"[{i}/{len(error_checkpoints)}] {cp.pair} / {timeframe.value}"
              + (f"  (previous error: {cp.error_message})" if cp.error_message else ""))
        try:
            result = collector.collect_pair_timeframe(cp.pair, timeframe)
        except CollectionAbortedError as e:
            if isinstance(collector.on_progress, ProgressReporter):
                collector.on_progress.finish_job()
            print(f"  -> FAIL {e}", file=sys.stderr)
            had_failure = True
            continue
        if isinstance(collector.on_progress, ProgressReporter):
            collector.on_progress.finish_job()
        _print_job_result(result)
        if result.phase == CollectionPhase.ERROR:
            had_failure = True

    elapsed = time.monotonic() - started_at
    print(f"\nRetry run finished in {_format_duration(elapsed)}.")
    if had_failure:
        print("Some jobs still failed -- re-run with --retry-errors again once your connection is stable.")
    return 1 if had_failure else 0


def run_all(collector: MassOTCCollector, resume: bool) -> int:
    print("Discovering OTC pairs..." if not resume else "Resuming collection -- discovering OTC pairs...")
    pairs = collector.pair_source.list_otc_pairs()
    timeframes = collector.timeframes
    jobs = [(pair, tf.value) for pair in pairs for tf in timeframes]
    pending = collector.checkpoint_db.jobs_needing_work(jobs)

    already_done = len(jobs) - len(pending)
    print(
        f"{len(jobs)} total (pair, timeframe) combinations across {len(pairs)} pairs "
        f"and {len(timeframes)} timeframes -- {already_done} already complete/unsupported, "
        f"{len(pending)} remaining.\n"
    )

    had_failure = False
    started_at = time.monotonic()
    for i, (pair, tf_value) in enumerate(pending, start=1):
        timeframe = Timeframe(tf_value)
        print(f"[{i}/{len(pending)}] {pair} / {timeframe.value}")
        try:
            checkpoint = collector.collect_pair_timeframe(pair, timeframe)
        except CollectionAbortedError as e:
            if isinstance(collector.on_progress, ProgressReporter):
                collector.on_progress.finish_job()
            print(f"  -> FAIL {e}", file=sys.stderr)
            had_failure = True
            continue
        if isinstance(collector.on_progress, ProgressReporter):
            collector.on_progress.finish_job()
        _print_job_result(checkpoint)
        if checkpoint.phase == CollectionPhase.ERROR:
            had_failure = True

    elapsed = time.monotonic() - started_at
    print(f"\nRun finished in {_format_duration(elapsed)}.")
    if had_failure:
        print("Some jobs did not complete -- re-run with --resume (or --all) to retry them.")
    return 1 if had_failure else 0


# -- status ---------------------------------------------------------------

def print_status(checkpoint_db: CollectionCheckpointDatabase, engine: HistoricalDataEngine) -> None:
    checkpoints = checkpoint_db.all_checkpoints()
    if not checkpoints:
        print("No collection jobs recorded yet. Run --all or --pair/--timeframe first.")
        return

    checkpoints.sort(key=lambda cp: (cp.pair, cp.timeframe))
    header = (
        f"{'PAIR':<14}{'TF':<5}{'PHASE':<12}{'CANDLES':>12}"
        f"{'EARLIEST_TARGET':>18}{'CURSOR_AT':>18}{'CORRUPT':>9}{'DUPES':>8}{'RETRIES':>9}"
    )
    print(header)
    print("-" * len(header))

    by_phase: dict[str, int] = {}
    total_candles = 0
    for cp in checkpoints:
        by_phase[cp.phase.value] = by_phase.get(cp.phase.value, 0) + 1
        total_candles += cp.candles_written_total
        target_str = cp.target_earliest_ts.strftime("%Y-%m-%d %H:%M") if cp.target_earliest_ts else "-"
        cursor_str = cp.cursor_ts.strftime("%Y-%m-%d %H:%M") if cp.cursor_ts else "-"
        print(
            f"{cp.pair:<14}{cp.timeframe:<5}{cp.phase.value:<12}"
            f"{cp.candles_written_total:>12,}{target_str:>18}{cursor_str:>18}"
            f"{cp.candles_corrupted_total:>9}{cp.candles_duplicate_total:>8}{cp.retries_total:>9}"
        )

    print("-" * len(header))
    print(f"Total candles stored: {total_candles:,}")
    print("By phase: " + ", ".join(f"{phase}={count}" for phase, count in sorted(by_phase.items())))

    summary = engine.summary()
    if not summary.empty:
        print(f"\nHistorical Data Engine: {len(summary)} (pair, timeframe) datasets on disk, "
              f"{int(summary['candles'].sum()):,} candles total.")


# -- verify ---------------------------------------------------------------

def verify_storage(engine: HistoricalDataEngine) -> bool:
    pairs = engine.available_pairs()
    if not pairs:
        print("No data stored yet -- nothing to verify.")
        return True

    all_ok = True
    checked = 0
    for pair in pairs:
        for tf_str in engine.available_timeframes(pair):
            timeframe = Timeframe(tf_str)
            checked += 1
            df = engine.get_candles(pair, timeframe)
            problems = []

            if df.empty:
                problems.append("no rows despite being listed")
            else:
                if not df["timestamp"].is_monotonic_increasing:
                    problems.append("timestamps not sorted ascending")
                dup_count = int(df["timestamp"].duplicated().sum())
                if dup_count:
                    problems.append(f"{dup_count} duplicate timestamps")
                nan_count = int(df[["open", "high", "low", "close"]].isna().sum().sum())
                if nan_count:
                    problems.append(f"{nan_count} NaN OHLC values")
                bad_high_low = int((df["high"] < df["low"]).sum())
                if bad_high_low:
                    problems.append(f"{bad_high_low} rows with high < low")
                bad_open = int((~df["open"].between(df["low"], df["high"])).sum())
                if bad_open:
                    problems.append(f"{bad_open} rows with open outside [low, high]")
                bad_close = int((~df["close"].between(df["low"], df["high"])).sum())
                if bad_close:
                    problems.append(f"{bad_close} rows with close outside [low, high]")

                meta_count = engine.candle_count(pair, timeframe)
                if meta_count != len(df):
                    problems.append(f"meta count ({meta_count}) != actual rows ({len(df)})")

            status = "PASS" if not problems else "FAIL"
            print(f"  [{status}] {pair}/{tf_str}  ({len(df):,} candles)" + (f" -- {'; '.join(problems)}" if problems else ""))
            if problems:
                all_ok = False

    print(f"\nVerified {checked} (pair, timeframe) datasets: {'all OK' if all_ok else 'PROBLEMS FOUND'}.")
    return all_ok


# -- CLI ------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Mass OTC Historical Data Collector")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--all", action="store_true", help="Collect every OTC pair and every supported timeframe.")
    mode.add_argument("--resume", action="store_true", help="Resume an interrupted --all run (equivalent to --all: unfinished jobs resume automatically either way).")
    mode.add_argument("--retry-errors", action="store_true", help="Retry only jobs currently marked ERROR, using pairs already known from the checkpoint DB -- skips live pair discovery entirely, so it works even when that's timing out.")
    mode.add_argument("--retry-unsupported", action="store_true", help="Re-check jobs currently marked UNSUPPORTED (e.g. after a fix that unlocks previously-inaccessible pairs). Skips live pair discovery.")
    mode.add_argument("--status", action="store_true", help="Print collection progress; touches no network.")
    mode.add_argument("--verify", action="store_true", help="Verify integrity of everything currently stored; touches no network.")
    mode.add_argument("--pair", type=str, help="Collect a single pair (requires --timeframe).")

    parser.add_argument("--timeframe", type=str, choices=[tf.value for tf in Timeframe], help="Required with --pair.")
    parser.add_argument("--data-dir", type=str, default="data", help="Root directory for stored candles and checkpoint databases (default: ./data).")
    parser.add_argument("--batch-size", type=int, default=1000, help="Candles requested per API call (default: 1000).")
    parser.add_argument("--max-retries", type=int, default=5, help="Retries per failed API call before giving up on a job (default: 5).")
    parser.add_argument("--pacing", type=float, default=0.2, help="Seconds to sleep between API calls, for rate limiting (default: 0.2).")
    parser.add_argument("--account-type", type=str, default=os.environ.get("IQ_OPTION_ACCOUNT_TYPE", "PRACTICE"), choices=["PRACTICE", "REAL"], help="IQ Option account type to connect with (default: from IQ_OPTION_ACCOUNT_TYPE in .env, else PRACTICE).")
    parser.add_argument("--max-batches-per-job", type=int, default=200_000, help="Hard safety cap on API calls per (pair, timeframe) in a single run.")
    parser.add_argument("--pair-discovery-timeout", type=float, default=20.0, help="Seconds to wait for live OTC pair discovery before falling back to the static pair list (default: 20).")
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if bool(args.pair) != bool(args.timeframe):
        parser.error("--pair and --timeframe must be given together.")

    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)

    engine = build_engine(data_dir)
    checkpoint_db = CollectionCheckpointDatabase(str(data_dir / "collector_checkpoints.db"))

    if args.status:
        print_status(checkpoint_db, engine)
        return 0

    if args.verify:
        return 0 if verify_storage(engine) else 1

    # Everything below actually talks to IQ Option.
    client = build_client(args.account_type)
    scan_db = ScanResultsDatabase(str(data_dir / "scan_results.db"))
    pair_source = ClientBackedOTCPairSource(client, fallback=StaticOTCPairList(), timeout_seconds=args.pair_discovery_timeout)

    collector = MassOTCCollector(
        client=client,
        engine=engine,
        checkpoint_db=checkpoint_db,
        pair_source=pair_source,
        scan_db=scan_db,
        batch_size=args.batch_size,
        request_pacing_seconds=args.pacing,
        max_retries=args.max_retries,
        max_batches_per_job=args.max_batches_per_job,
        on_progress=ProgressReporter(),
    )

    try:
        if args.pair:
            return run_single(collector, args.pair, Timeframe(args.timeframe))
        if args.retry_errors:
            return run_retry_errors(collector)
        if args.retry_unsupported:
            return run_retry_unsupported(collector)
        return run_all(collector, resume=args.resume)
    except KeyboardInterrupt:
        print("\n\nInterrupted -- progress has been checkpointed after every batch. "
              "Re-run with --resume (or --all) to continue exactly where this left off.")
        return 130


if __name__ == "__main__":
    sys.exit(main())