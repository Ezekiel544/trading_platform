# Paper Trading Engine

The bridge between historical backtesting and live trading. Validates
strategies against live market data while risking absolutely no money
-- no broker orders are ever placed, every trade is entirely virtual.

## The core design principle: reuse, never duplicate

The only difference between this module and the Backtesting Engine is
the data source -- historical candles all at once vs. live candles one
at a time. Everything else is the exact same code:

- **Indicator Engine**: unchanged, same incremental-caching engine
- **Strategy Engine**: unchanged, same `StrategyEngine.run()`
- **Filter Engine**: unchanged, same `FilterPipeline.run()`
- **WIN/LOSS/TIE logic**: unchanged -- `backtesting_engine.TradeSimulator.determine_outcome()`
  was made public specifically so this module could call the exact
  same rule instead of re-implementing it
- **Closed trades ARE `backtesting_engine.TradeRecord` objects** -- not
  a parallel model. This means `backtesting_engine.ReplayEngine`,
  `analytics_engine.StrategyIntelligenceEngine`,
  `analytics_engine.TradeExplorer`, and every other downstream module
  work on paper trades with **zero new code**, verified directly in
  tests (`test_reuses_backtesting_replay_engine_unchanged_on_paper_trades`,
  `test_reuses_analytics_engine_strategy_intelligence_unchanged`).

## Layout

- models.py: VirtualTradeStatus, AlertType, ValidationStatus, Alert, OpenVirtualTrade
- candle_stream.py: LiveCandleSource (pluggable) + ReplayLiveCandleSource (stand-in)
- virtual_trade_manager.py: VirtualTradeManager -- the trade lifecycle state machine
- engine.py: PaperTradingEngine -- the orchestrator, multi-strategy + multi-pair
- validation.py: StrategyValidator -- backtest-vs-paper drift detection
- alerts.py: AlertManager + pluggable AlertChannel interface
- dashboard_data.py: PaperTradingDashboard -- snapshot builder, reuses Analytics Engine
- dashboard/live_dashboard.html: standalone HTML/JS live dashboard
- tests/: 39 tests

## Live Candle Source -- honest about what's real today

IQ Option has no official public API (the same limitation noted when
the Historical Data Engine was built). `LiveCandleSource` is the
pluggable interface a real WebSocket/polling feed implements later;
`ReplayLiveCandleSource` stands in for one today by replaying a
historical DataFrame one candle at a time -- which is also exactly what
makes this module fully testable without a live feed existing yet.

    from paper_trading_engine import ReplayLiveCandleSource
    source = ReplayLiveCandleSource(live_candles_df, pace_seconds=0)  # pace_seconds>0 for a real-time demo

## Trade Lifecycle -- PENDING_ENTRY -> OPEN -> CLOSED

A signal generated from candle N can't be acted on until candle N+1
opens (matching the Backtesting Engine's exact convention -- the
decision only knows what was true as of candle N's close). So a virtual
trade has three states:

1. **PENDING_ENTRY**: signal accepted, filters passed, waiting for the next candle
2. **OPEN**: the next candle arrived -- entry price/time set, expiry countdown begins
3. **CLOSED**: expiry reached -- exit price/time set, WIN/LOSS/TIE determined, converted to a `TradeRecord`

```python
from paper_trading_engine import PaperTradingEngine, ReplayLiveCandleSource

engine = PaperTradingEngine(
    strategy_configs=[{"strategy_name": "MACD_CROSS"}, {"strategy_name": "TREND_FOLLOW"}],
    filter_names=["ATR_FILTER", "TREND_FILTER"],
    expiry_candles=5,
)
engine.register_pair("EURUSD", "M5", ReplayLiveCandleSource(live_candles), seed_candles=recent_history)
results = engine.run_until_exhausted("EURUSD")   # or engine.tick("EURUSD") one candle at a time
```

`seed_candles` is recent historical candles (from the Historical Data
Engine) so strategies have warmup history from tick one instead of
needing to accumulate `min_history_required` candles live first --
this is the "Historical Data Engine (Live Stream Mode)" step in the
spec's architecture diagram.

## Multi-Strategy & Multi-Pair

Every registered pair keeps **fully independent** candle history and
virtual trades (`engine.pairs[pair].candles`,
`engine.pairs[pair].trade_manager`) -- verified in tests that trades
and candle counts never cross-contaminate between pairs. Every
strategy config runs independently each tick, with its own
non-overlap tracking (a strategy won't open a second concurrent trade
on the same pair until its first resolves, matching the Backtesting
Engine's default -- `allow_overlapping_trades=True` to disable).

The Indicator/Strategy/Filter Engine instances ARE shared across pairs
-- purely a compute optimization, since they already key every
computation by `(pair, timeframe)` internally, so sharing them causes
no cross-contamination (the Indicator Engine's cache actually benefits
from this: it's the same cache infrastructure proven in earlier
modules, just serving more pair/timeframe keys).

## Strategy Validation -- drift detection

```python
from paper_trading_engine import StrategyValidator
validator = StrategyValidator(warning_threshold=0.05, critical_threshold=0.12, min_paper_trades=20)
report = validator.validate("MACD_CROSS", backtest_trades_df, paper_trades_df)
report.status   # VALIDATED / DRIFT_WARNING / DRIFT_CRITICAL / INSUFFICIENT_DATA
```

Reuses `backtesting_engine.compute_metrics` for both sides -- no
separate metric computation. `INSUFFICIENT_DATA` guards against
drawing a drift conclusion from too few live trades.

## Strategy Health Monitoring

Not reimplemented -- this is exactly `analytics_engine.StrategyIntelligenceEngine`
run against `engine.all_closed_trades_dataframe()`. Lifetime/30d/14d/
7d/today win rates, stability/robustness scores, and the EXCELLENT/
GOOD/STABLE/WEAKENING/CRITICAL classification all come from the
Analytics Engine module unchanged.

## Alerts -- pluggable

```python
from paper_trading_engine import AlertManager, AlertChannel, LogAlertChannel

class TelegramChannel(AlertChannel):
    def send(self, alert):
        ...  # post alert.message to a Telegram bot

manager = AlertManager(channels=[LogAlertChannel(), TelegramChannel()])
```

All 8 spec'd alert types are implemented: new trade opened, trade
closed, winning/losing streak, strategy health change, performance
drift, filter failure, strategy disabled. Streak alerts fire
automatically as trades close (tracked per strategy+pair); the engine
fires `new_trade_opened`/`trade_closed` automatically during `tick()`.

## Trade Explorer & Replay

Not reimplemented. Paper trades are `TradeRecord` objects, so
`analytics_engine.TradeExplorer` and `backtesting_engine.ReplayEngine`
work on them exactly as they do on backtest results -- verified
directly in tests, not just asserted.

## Live Dashboard

`dashboard/live_dashboard.html` is a standalone HTML/JS page that polls
a `snapshot.json` file every 3 seconds (there's no persistent server
process in this environment for a real WebSocket/SSE push -- documented
as a stand-in, same honesty as the live candle source and alert
channels). `PaperTradingDashboard.to_json_file()` writes that snapshot,
built entirely from Analytics Engine modules (`StrategyIntelligenceEngine`,
`StrategyRankingEngine`, `PairIntelligenceEngine`, `SessionIntelligenceEngine`,
`MarketRegimeDetector`) plus the Filter Engine's own `FilterAnalytics`
-- nothing computed twice.

```python
from paper_trading_engine import PaperTradingDashboard
dashboard = PaperTradingDashboard(engine)
dashboard.to_json_file("dashboard/snapshot.json")
```

## Performance

Benchmarked at ~33 candles/sec across 3 pairs x 3 strategies x 1 filter
on this environment (`test_throughput_multi_pair_multi_strategy`). For
context: a real M5 feed produces one candle per pair every 5 minutes --
this throughput has enormous headroom even running dozens of pairs and
strategies simultaneously. Open-trade count is verified to stay bounded
(never exceeding 1 per strategy+pair with the default non-overlap
setting) rather than accumulating unboundedly over a long-running
session.

## Tests

    python -m pytest paper_trading_engine/tests/ -v

39 tests: candle source mechanics, virtual trade lifecycle (PENDING/OPEN/
CLOSED transitions, WIN/LOSS logic for both directions, non-overlap
enforcement, multi-pair isolation), the pluggable alert system (all 8
alert types, custom channel implementations), strategy validation drift
thresholds, engine integration (multi-strategy, multi-pair, insufficient-
history graceful handling, reuse of Analytics Engine and Backtesting
Engine's ReplayEngine verified directly), dashboard snapshot structure
and JSON serializability, and throughput/memory-boundedness benchmarks.

## What's next

The Paper Trading Engine is the final validation stage before any
live-execution module. From here: a **Strategy Validation Pipeline**
orchestrator that formally chains Historical Backtest -> Parameter
Optimization -> Analytics Evaluation -> Strategy Intelligence Review ->
Paper Trading -> Performance Comparison -> Final Validation (each stage
already exists as a module; this would be the thin orchestration layer
tying them together with pass/fail gates), and a unified **Dashboard**
surfacing everything across backtesting and paper trading in one view.
