# Strategy Engine

Answers exactly one question: **given candles + indicators, should this
strategy return BUY, SELL, or NO SIGNAL?** Nothing here touches brokers,
execution, backtesting, analytics, or storage — those are separate
modules downstream that only ever consume a `Signal`.

## Layout

```
strategy_engine/
  models.py            Signal, SignalDirection, ConfidenceComponent, StrategyMetadata
  confidence.py          ConfidenceScorer -- rule-based, configurable point weights
  validation.py          Input validation (candles/indicators shape, alignment, NaN, history)
  base.py                Strategy ABC -- the interface every strategy follows
  registry.py             Auto-discovery -- drop a file in strategies/, it's registered
  engine.py               StrategyEngine facade: run one/all strategies, auto-computes indicators
  strategies/
    bb_reversal.py        Reversal: Bollinger Band extreme + RSI + engulfing + trend + ATR
    ema_pullback.py        Trend: pullback to fast EMA within an ADX-confirmed trend
    trend_follow.py         Trend: SuperTrend flip confirmed by ADX + momentum
    macd_cross.py            Momentum: MACD/signal crossover + histogram + trend alignment
    breakout.py               Breakout: Donchian Channel break + ATR expansion + volume
    support_resistance.py      Reversal: rejection wick at a rolling key level + fading RSI
  tests/
    test_registry.py        Auto-discovery proof
    test_framework.py         Generic contract tests, parametrized across every strategy
    test_strategies.py         Hand-built scenarios that actually trigger each strategy
    test_engine.py             StrategyEngine facade tests
```

## The standard interface

Every strategy subclasses `Strategy` and implements:

- `initialize()` — optional one-time setup hook (default: no-op)
- `validate_inputs(candles, indicators)` — generic checks by default; extend with `super()` for extra rules
- `generate_signal(candles, indicators)` — **required**: returns a `Signal`
- `calculate_confidence(conditions)` — **required**: rule-based `(score, components)`, not ML/random
- `explain_signal(components)` — default: reason text for every component that fired; override to customize

Plus declarative class-level metadata: `name`, `version`, `description`,
`author`, `category`, `default_params`, `required_indicators`,
`supported_timeframes`, `supported_expiries`, `min_history_required`,
`typical_trade_frequency`, `recommended_sessions`, `supported_pairs`.

## The Signal object

Not a bare string — a structured, JSON-serializable object:

```python
Signal(
    direction=SignalDirection.SELL,
    confidence=90.0,
    reasons=["Price touched upper Bollinger Band", "RSI above 74 (76.2)", ...],
    strategy_name="BB_REVERSAL",
    strategy_version="1.0.0",
    pair="EURUSD",
    timeframe="M5",
    timestamp=...,
    confidence_breakdown=[ConfidenceComponent(name="bb_touch", points=25, reason=..., triggered=True), ...],
    params={...},
)
```

`signal.to_dict()` gives the flat representation the eventual Trade
Database record will be built from.

## Confidence scoring — rule-based, not ML

Every strategy exposes a `confidence_weights` param (part of its
configurable params, so nothing is hardcoded):

```python
"confidence_weights": {
    "bb_touch": 25, "rsi_confirm": 25, "trend_weakening": 20,
    "engulfing_confirmed": 20, "atr_confirm": 10,
}
```

`ConfidenceScorer` accumulates points for whichever named conditions
actually fired, capped at 100:

```python
scorer = ConfidenceScorer(self.confidence_weights)
scorer.add("bb_touch", touched_upper, "Price touched upper Bollinger Band")
scorer.add("rsi_confirm", rsi_overbought, f"RSI above 74 ({rsi_value:.1f})")
...
confidence, components = scorer.total, scorer.components
```

Same inputs and weights always produce the same score — fully
reproducible and fully explainable, which is what `explain_signal`
turns into the human-readable `reasons` list.

## Auto-discovery — no manual registration

`strategies/__init__.py` has no import list. `registry.discover_strategies()`
walks the `strategies/` package with `pkgutil`, imports every module,
and registers any `Strategy` subclass it finds defined there. **Adding
a new strategy is one new file** — nothing else in the platform changes:

```python
# strategies/my_new_strategy.py
class MyNewStrategy(Strategy):
    name = "MY_NEW_STRATEGY"
    ...
```

`list_strategies()` immediately includes it.

## Auto-computed indicators

`StrategyEngine.run()` looks up a strategy, and if you don't already
have an `indicators` DataFrame, computes exactly what that strategy
declared it needs via `required_indicators` (using the Indicator
Engine) before validating and calling the strategy:

```python
from strategy_engine import StrategyEngine

engine = StrategyEngine()
signal = engine.run("BB_REVERSAL", candles)          # auto-computes BB/RSI/EMA/ATR
signal = engine.run("BB_REVERSAL", candles, rsi_overbought=80)  # override any param

signals = engine.run_all(candles)                      # every registered strategy
```

`required_indicators` is a `@property` computed from the strategy's
*current* params (not a fixed class constant) — changing `rsi_period`
on an instance changes both which indicator gets computed and which
column name (`rsi_21` vs `rsi_14`) the strategy reads, automatically.

`run_all()` skips strategies whose requirements aren't met (e.g. not
enough history) rather than aborting the whole batch — pass
`skip_on_error=False` to surface those failures instead.

## Validation

Before any strategy's `generate_signal` runs, `validate_inputs` checks:
- candles/indicators are DataFrames, OHLC columns present, `pair`/`timeframe` present
- enough history (`min_history_required`, itself often a property that scales with the strategy's own params)
- candles and indicators cover the exact same rows (aligned length)
- every indicator column the strategy declared it needs is present
- **the latest row** (the one the decision is actually based on) has no NaNs in required indicator columns — earlier warmup-period NaNs are fine
- no NaNs in candle OHLC, ascending timestamp order

All of this raises `StrategyInputError` with a specific, actionable message.

## Versioning

Every `Signal` carries `strategy_version`. Running `BBReversal.version =
"2.0.0"` (i.e. shipping BB Reversal V2 as a new file/class, e.g.
`BB_REVERSAL_V2`) means backtest records naturally distinguish which
version of the logic actually produced a given historical signal — the
version travels with the signal, not just the strategy name.

## Future compatibility

Because the entire contract is `candles + indicators -> Signal` behind
one abstract base class discovered automatically, a future
AI-generated strategy or an optimized parameter set for an existing one
plugs in exactly the same way as everything here — drop a file, or
instantiate an existing class with different params. Nothing about the
engine, registry, or validation needs to change.

## Tests

```
python -m pytest strategy_engine/tests/ -v
```

121 tests (3 skips where a sampled random seed simply never produced a
directional signal for that strategy — not a failure). Covers, per the
spec: invalid input, missing indicators, insufficient history, NaN
handling (both "must reject NaN in the decision row" and "must tolerate
NaN during indicator warmup elsewhere"), confidence calculation,
metadata validation, and signal consistency (determinism, NO_SIGNAL
always confidence=0/reasons=[], pair/timeframe propagation) — all
parametrized generically across every discovered strategy, plus
hand-built scenarios per strategy proving each one's specific logic
actually fires when it should.

## What's next

The **Filter Engine**: sits between strategy signals and the trade
simulator, deciding whether to allow or reject a signal (trend filter,
volatility filter, session filter, etc.), with every rejection recording
its reason — same philosophy as this module's `Signal.reasons`.
