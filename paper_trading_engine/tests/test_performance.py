"""Performance/benchmark tests: multi-pair, multi-strategy throughput,
and confirmation that memory (open trade count, candle history) stays
bounded as expected rather than leaking across a long run."""

import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from paper_trading_engine import PaperTradingEngine, ReplayLiveCandleSource

from .helpers import make_seed_and_live


def test_throughput_multi_pair_multi_strategy():
    """Not a strict pass/fail on wall-clock time (environment-dependent),
    but proves the engine processes a realistic multi-day, multi-pair,
    multi-strategy workload without errors and reports achieved
    throughput for visibility."""
    pairs = ["EURUSD", "GBPUSD", "USDJPY"]
    engine = PaperTradingEngine(
        strategy_configs=[{"strategy_name": "MACD_CROSS"}, {"strategy_name": "TREND_FOLLOW"}, {"strategy_name": "ATR_FILTER" if False else "EMA_PULLBACK"}],
        filter_names=["ATR_FILTER"],
    )
    total_candles = 0
    for i, pair in enumerate(pairs):
        seed, live = make_seed_and_live(seed_n=300, live_n=200, seed_seed=i + 1, live_seed=i + 10, pair=pair)
        engine.register_pair(pair, "M5", ReplayLiveCandleSource(live), seed_candles=seed)
        total_candles += len(live)

    t0 = time.perf_counter()
    for pair in pairs:
        engine.run_until_exhausted(pair)
    elapsed = time.perf_counter() - t0

    candles_per_sec = total_candles / elapsed if elapsed > 0 else float("inf")
    print(f"\nProcessed {total_candles} live candles across {len(pairs)} pairs x 3 strategies in {elapsed:.2f}s ({candles_per_sec:.1f} candles/sec)")

    assert elapsed < 120  # generous ceiling -- this is a correctness/sanity bound, not a tight perf target
    df = engine.all_closed_trades_dataframe()
    if not df.empty:
        assert set(df["pair"].unique()).issubset(set(pairs))


def test_open_trades_do_not_accumulate_unboundedly():
    """With non-overlapping trades enabled (the default), open trade
    count per (strategy, pair) should never exceed 1 -- a sanity check
    against unbounded memory growth from stuck/leaked open trades."""
    seed, live = make_seed_and_live(seed_n=300, live_n=400, trend=0.00002)
    engine = PaperTradingEngine(strategy_configs=[{"strategy_name": "MACD_CROSS"}], filter_names=[])
    engine.register_pair("EURUSD", "M5", ReplayLiveCandleSource(live), seed_candles=seed)

    max_open_seen = 0
    for _ in range(len(live)):
        engine.tick("EURUSD")
        max_open_seen = max(max_open_seen, engine.open_trade_count())

    assert max_open_seen <= 1  # one strategy, one pair, non-overlapping


def test_candle_history_length_matches_ticks_processed():
    seed, live = make_seed_and_live(seed_n=200, live_n=75)
    engine = PaperTradingEngine(strategy_configs=[{"strategy_name": "MACD_CROSS"}], filter_names=[])
    engine.register_pair("EURUSD", "M5", ReplayLiveCandleSource(live), seed_candles=seed)
    engine.run_until_exhausted("EURUSD")
    assert len(engine.pairs["EURUSD"].candles) == 200 + 75
