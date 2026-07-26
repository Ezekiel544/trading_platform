# Analytics Engine

The "brain" of the platform. It doesn't generate signals -- it
continuously analyzes every strategy, filter, parameter set, and
market condition, and explains why performance changes over time. The
single source of truth for performance reporting across the whole
research platform.

## Layout

- models.py: MarketRegime, StrategyHealth, PerformanceTrend, and report dataclasses
- regime.py: MarketRegimeDetector -- rule-based market classification
- periodic.py: daily_analytics, weekly_analytics, monthly_analytics
- strategy_intelligence.py: StrategyIntelligenceEngine -- rolling win rates, health, deterioration flagging
- ranking.py: StrategyRankingEngine -- multi-factor composite ranking
- filter_intelligence.py: FilterIntelligenceEngine -- real-outcome filter evaluation
- parameter_intelligence.py: ParameterIntelligenceEngine -- per-parameter leaderboards from optimizer sweeps
- pair_session_hour_intelligence.py: Pair/Session/Hour Intelligence engines
- trade_explorer.py: TradeExplorer -- full per-trade inspection and filtering
- tests/: 52 tests

Everything here operates on the trades DataFrame shape produced by
`backtesting_engine` (`BacktestResult.trades_dataframe` /
`ResultsDatabase.trades_dataframe`) -- this module is a pure analysis
layer on top of completed backtests, not a new data source.

## Market Regime Detection

Rule-based (NOT machine-learned), using indicators already built:
ADX for trend strength, ATR relative to its own trailing average for
volatility regime, Bollinger bandwidth for consolidation, and a recent
Donchian breakout check. Classifies into TRENDING / RANGING / BREAKOUT /
HIGH_VOLATILITY / LOW_VOLATILITY / CHOPPY / CONSOLIDATION with an
explicit priority order (documented in `classify()`) for when a market
satisfies more than one condition at once.

    from analytics_engine import MarketRegimeDetector
    detector = MarketRegimeDetector()
    detector.detect(candles)                          # single classification
    detector.annotate_trades(trades_df, candles)         # adds a market_regime column, per trade

`annotate_trades` respects the same no-look-ahead discipline as the
Backtesting Engine: each trade's regime is computed only from candles
up to (and including) its own signal timestamp -- tested directly.

## Daily / Weekly / Monthly Analytics

`daily_analytics()` produces every field the spec calls out: trades,
accepted/rejected signals, wins/losses/win rate, profitability under a
configurable payout, streaks, average confidence/duration/volatility/
trend strength, best/worst strategy/pair/hour/session, and the most
common rejection reason (pulled from `FilterAnalytics`). Weekly and
monthly add strategy/pair/session rankings and trend vs. the prior
period; monthly includes a market behavior summary when trades are
annotated with `market_regime`.

## Strategy Intelligence

Rolling win rates (lifetime/30d/14d/7d/today), a stability score (1
minus normalized weekly win-rate variance), a robustness score (sample
size adequacy x drawdown manageability), trend classification
(IMPROVING/STABLE/DECLINING via 7d-vs-30d comparison), and health
classification (EXCELLENT/GOOD/STABLE/WEAKENING/CRITICAL).

**A real bug caught by testing**: the first version of health
classification let ANY declining trend -- even a single recent trade
nudging the 7-day window a hair below the 30-day window -- downgrade
an otherwise 93%-win-rate strategy all the way to WEAKENING. Fixed so
WEAKENING/CRITICAL require the win rate itself to actually be
mediocre-or-worse, not just a small trend blip. See
`_classify_health`'s docstring for the reasoning.

## Strategy Ranking Engine

Multi-factor composite score (recent performance, long-term
performance, consistency, drawdown, trade frequency, confidence
accuracy, robustness), each weight configurable via `RankingWeights`.
`confidence_accuracy` specifically rewards a strategy whose high-
confidence signals actually win more (comparing mean confidence on
wins vs. losses) -- a strategy with well-calibrated confidence should
outrank one where confidence is just noise.

## Filter Intelligence

Compares two completed backtests of the same strategy/data (with vs.
without a filter) using REAL trade outcomes -- this is the real-data
counterpart to `filter_engine.ABTestRunner`, which could only accept a
synthetic `outcome_lookup` because no backtester existed yet when it
shipped.

**A real bug caught by testing**: the recommendation logic checked
win-rate/profitability improvement BEFORE checking whether there was
enough data to trust the comparison -- a lucky 3-trade 100%-win sample
could produce a confident "KEEP" recommendation. Fixed so statistical
reliability is checked first.

## Parameter Intelligence

Takes an `optimizer.OptimizationReport.ranked()` DataFrame and produces
a leaderboard PER PARAMETER (not just the single best combination) --
"best RSI period," "best EMA length" -- by averaging score across every
combination that used each value, so a whole consistently-good range
is visible, not just one lucky joint combination.

## Pair / Session / Hour Intelligence

Each slices trades by that dimension and ranks by win rate/
profitability, with best strategy/filter per slice where applicable.
`HourlyIntelligenceEngine.recommend_best_hours()` also reports
highest/lowest signal-frequency hours, with a minimum-trade-count floor
so a single lucky trade at 3am doesn't top the leaderboard.

## Trade Explorer

Full per-trade inspection -- nothing hidden. `find()` filters by
strategy/pair/outcome/session/regime/date/confidence; `inspect(trade_id)`
returns every field the spec calls out (strategy, version, pair, time,
direction, entry/exit, confidence + breakdown, indicator values, filter
decisions, market regime, outcome) in one structured record.

The candle-by-candle "Backtest Explorer" (replay a whole run visually)
is `backtesting_engine.replay.ReplayEngine` +
`dashboard/replay_dashboard.html`, already built in the Backtesting
Engine -- this module is the per-trade query/filter counterpart, not a
duplicate of it.

## Tests

    python -m pytest analytics_engine/tests/ -v

52 tests. Two real bugs were caught and fixed during testing (not just
written and assumed correct) -- see Strategy Intelligence and Filter
Intelligence sections above. Also fixed a latent bug in the shared test
helper itself (`make_trades_df` silently generating fewer rows than
requested for odd `n`), caught because a test's own assertion on row
count failed.

## Honest scope note: what's NOT in this delivery

This request bundled three large deliverables: the Analytics Engine
(built here, in full), a **Paper Trading Engine**, and a **unified
Dashboard**. Building all three at the same tested, production-grade
bar as everything else in this platform in one pass would mean
shortchanging at least one of them. This delivery is the Analytics
Engine complete; Paper Trading and the Dashboard are natural next
requests, each substantial enough to warrant their own dedicated build
(Paper Trading needs a live-candle-streaming abstraction reusing
Indicator/Strategy/Filter Engines unchanged; the Dashboard needs to
aggregate every ranking/report this module now produces into one
continuously-updating view).

## What's next

**Paper Trading Engine**: reuses Indicator Engine, Strategy Engine, and
Filter Engine unchanged, replacing historical candles with live-
streaming ones, feeding results back into this Analytics Engine exactly
like a completed backtest does today. Then the **unified Dashboard**
surfacing everything: strategy/filter/pair/session/hour rankings, daily/
weekly/monthly reports, current paper trades, strategy health, market
regime, and parameter rankings, all updating automatically.
