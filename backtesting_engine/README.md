# Backtesting Engine

The core of the research platform: replays history exactly as if the
strategy had been running live, and ties together every module built
so far.

Historical Data -> Indicator Engine -> Strategy Engine -> Filter Engine
-> Trade Simulation -> Trade Result -> Database -> Analytics

## Layout

- models.py: TradeRecord, TradeOutcome, RunMetadata
- simulator.py: TradeSimulator (entry/exit pricing, WIN/LOSS/TIE)
- engine.py: BacktestEngine (chronological replay, THE look-ahead guarantee)
- database.py: ResultsDatabase (SQLite-backed permanent storage)
- metrics.py: PerformanceMetrics (win rate, streaks, profitability, breakdowns)
- reports.py: daily / weekly / monthly reports
- walk_forward.py: train -> validate -> forward-test splitting
- monte_carlo.py: bootstrap resampling (win-rate CI, ruin probability)
- comparison.py: multi-strategy leaderboard
- optimization.py: parameter grid sweep + ranking
- replay.py: candle-by-candle "movie" replay data
- dashboard/replay_dashboard.html: standalone HTML/JS replay viewer
- tests/: 75 tests

## The look-ahead guarantee

This is the single most important property of the engine, enforced
structurally rather than by convention. At replay step i:

    window = candles.iloc[: i + 1]   # the entire guarantee lives in this one line
    signal = strategy_engine.run(strategy_name, window, ...)
    pipeline_result = filter_pipeline.run(window, signal, ...)

The strategy and every filter physically cannot see row i+1 or beyond
-- the rows aren't there. This holds even for indicators that aren't
purely causal (e.g. Ichimoku's chikou span intentionally references
future closes) -- it doesn't matter what an indicator's formula does,
because it's never given data past i to operate on in the first place.

The Trade Simulator is the one place that legitimately looks past i --
to resolve what happens to a trade already placed at i (entry at i+1's
open, exit after expiry_candles more candles). That is not a decision,
it's an outcome, and it isn't fed back into any subsequent decision.

Two independent tests prove this (tests/test_lookahead_and_engine.py):
1. Truncation equivalence -- running the same strategy on the full
   dataset vs. a truncated prefix produces byte-identical trades for
   everything that resolves within the truncated range.
2. Direct instrumentation -- monkeypatching StrategyEngine.run to
   record the exact window passed at every step, asserting it's always
   an exact, strictly-growing prefix of the real timestamps.

## Trade Simulator

    sim = TradeSimulator()
    trade = sim.simulate(candles, signal_index=42, direction=SignalDirection.BUY, expiry_candles=5)
    # entry: candles[43].open   exit: candles[43+5].close   outcome: WIN/LOSS/TIE

Configurable expiry in candles (1, 2, 5, 15, ...). TIE (exit price
exactly equals entry price) is modeled as a broker refund by default.

## TradeRecord -- nothing discarded

Trade/run ID, strategy name+version, filter configuration,
pair/timeframe, signal/entry/exit timestamps+prices, expiry, direction,
outcome, confidence + breakdown, every filter's decision
(filter_results), indicators at entry, market session/weekday/hour, a
market_state heuristic (TRENDING if generic ADX(14) > 25, else RANGING
-- documented as a heuristic, not a discovered regime classifier), and
generic ATR(14)/ADX(14) attached to every trade for cross-strategy
comparability.

## Results Database

SQLite-backed (stdlib sqlite3, no extra dependency). Every run and
every trade persisted permanently, with enough metadata to reproduce
any experiment exactly (strategy, version, exact params, filter config,
dataset, pair, timeframe, expiry).

## Performance metrics & reports

compute_metrics() gives win rate, win/loss ratio, longest win/loss
streaks, average confidence, trades-per-hour/session/pair/weekday
(and win rate broken down the same way), and profitability(payout_pct)
which models P&L under a configurable broker payout (TIE = refund).

daily_report / weekly_report / monthly_report aggregate a trades
DataFrame by calendar period (best/worst hour, best/worst pair,
streaks, weekly best strategy/pair/session, monthly rankings + trend
vs. prior month).

## Walk-forward testing

WalkForwardRunner splits data into contiguous train/validate/
forward_test windows and runs the same configuration independently on
each -- report.is_stable() checks whether forward-test win rate holds
up versus train, the standard overfitting sanity check.

## Monte Carlo simulation

MonteCarloSimulator bootstrap-resamples the trade sequence WITH
REPLACEMENT (not just reordering -- a caught bug: reordering alone can
never change the aggregate win rate, which made an earlier draft's
confidence interval degenerate). Reports win-rate mean/CI, loss-streak
distribution, and probability of ruin under a configurable threshold.

## Multi-strategy comparison & optimization

MultiStrategyComparison runs several strategies on the same dataset and
ranks them by win rate. ParameterSweep runs a full cartesian grid of a
single strategy's params and ranks results with a minimum-trade-count
floor (so a lucky 3-trade 100% win rate can't outrank a robust 200-trade
65% configuration) -- the exact interface a future dedicated Parameter
Optimizer would connect to.

## Filter & strategy feedback loops -- now with REAL outcomes

The Filter Engine's ABTestRunner.compare_with_outcomes() and
rank_filters() took a pluggable outcome_lookup callable when that
module shipped, specifically because no real trade outcomes existed
yet. They exist now -- build an outcome_lookup from this engine's
TradeRecord.outcome values and rank_filters() is backed by real
backtest results, closing the loop the Filter Engine's README
explicitly left open.

## Replay mode + dashboard

ReplayEngine.to_json(trades) exports a JSON file consumed by
dashboard/replay_dashboard.html -- a standalone, single-file HTML/JS
viewer (no server or build step) that steps through every trade
candle-by-candle: signal fired -> trade opened -> trade resolved, with
confidence score, every filter's PASS/FAIL, indicators at entry, and
why the signal fired, all visible per step with Prev/Next/Play controls.

## Known, documented limitations

- Throughput: ~250 candles/sec for one strategy + one filter on this
  environment (profiled -- dominant cost is per-step pandas
  object-construction overhead, not an algorithmic inefficiency). Fine
  for research-scale backtests; budget accordingly for large
  walk-forward runs or hundred-way parameter sweeps.
- market_state is a simple ADX(14)>25 heuristic, not a learned regime
  classifier.
- Non-overlapping trades by default (realistic single-position-account
  behavior); pass allow_overlapping_trades=True for signal-level
  analysis regardless of position overlap.

## Two real bugs found and fixed while building this

1. Performance: profiling a 1500-candle backtest showed
   expected_indicator_columns (in the already-shipped strategy_engine
   and filter_engine) re-instantiating indicator classes on every
   single validation call -- fixed with memoization in both modules.
2. Monte Carlo was statistically broken in an earlier draft: resampling
   by permutation (reordering only) can never change the aggregate win
   rate of a fixed set of trades, producing a zero-width confidence
   interval. Fixed to bootstrap resample with replacement.

## Tests

    python -m pytest backtesting_engine/tests/ -v

75 tests, ~70s. Covers look-ahead bias prevention (2 independent
proofs), expiry handling, trade simulation (WIN/LOSS/TIE both
directions), win/loss calculation, database persistence +
reproducibility, report generation, parameter sweeps, strategy
comparison, walk-forward window correctness, Monte Carlo statistical
correctness, and replay frame accuracy.

## What's next

A dedicated Parameter Optimizer (Bayesian/genetic search on top of
ParameterSweep's grid interface), and eventually Paper Trading --
running the same StrategyEngine + FilterPipeline on live-streaming
candles instead of historical ones, reusing every module built so far
unchanged.
