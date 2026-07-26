# Filter Engine

Evaluates every signal produced by the Strategy Engine and decides
ACCEPT or REJECT. **Never generates signals itself** — it only
validates ones that already exist. Fully independent of brokers and of
how a strategy arrived at its signal.

## Layout

```
filter_engine/
  models.py             FilterOutcome, FilterResult, FilterMetadata
  validation.py          Input validation (candles/indicators/signal shape, alignment, NaN, history)
  base.py                 Filter ABC -- initialize/validate_inputs/evaluate/explain/metadata
  registry.py              Auto-discovery -- drop a file in filters/, it's registered
  pipeline.py               FilterPipeline: sequential execution, confidence adjustment, rejection reports
  analytics.py               FilterAnalytics: records every decision, daily/all-time pass/reject stats
  ab_testing.py               ABTestRunner: strategy-only vs filter-combo variants, win-rate ranking
  filters/                    17 filters (see below)
  tests/
    test_registry.py           Auto-discovery proof
    test_framework.py           Generic contract tests, parametrized across all 17 filters
    test_pipeline.py             Sequential execution, confidence math, rejection reporting
    test_analytics.py             Decision recording, daily/all stats, rejection-reason breakdown
    test_ab_testing.py            Variant comparison, outcome-based win rate, ranking
```

Plus `full_stack_demo.py` at the project root: data -> indicators ->
strategies -> filters -> analytics -> A/B testing, all real modules,
nothing stubbed except the trade-outcome function (see below).

## The 17 filters

| Filter | What it checks |
|---|---|
| `trend_filter` | Rejects signals fighting a clear EMA/ADX trend |
| `volatility_filter` | ATR within an acceptable min/max band |
| `atr_filter` | ATR above a simple minimum (enough room to move) |
| `bollinger_filter` | Rejects chasing price already past a Bollinger Band |
| `session_filter` | Only allows configured trading sessions |
| `spread_filter` | Rejects wide estimated spread (proxied from candle range -- no live bid/ask feed exists yet) |
| `fake_breakout_filter` | Confirms a breakout hasn't already snapped back |
| `support_resistance_filter` | Rejects trades with too little room before an opposing level |
| `consecutive_candle_filter` | Requires N confirmation candles in the signal direction |
| `market_structure_filter` | Requires HH/HL (or LH/LL) swing structure to support the direction |
| `momentum_filter` | Raw Momentum indicator agrees with signal direction |
| `reversal_confirmation_filter` | RSI must be turning back from its extreme, not still accelerating |
| `strong_trend_skip` | Rejects counter-trend signals when ADX/EMA slope show an extreme one-directional trend |
| `low_volatility_skip` | Rejects when ATR has contracted well below its own recent average |
| `middle_band_skip` | Rejects when price sits in the indecisive Bollinger middle-band zone |
| `news_filter` | Rejects inside configured blackout windows (no-op until a real economic calendar feed is wired in) |
| `liquidity_filter` | Rejects thin volume relative to its recent average (proxy for liquidity) |

Three filters (`spread_filter`, `news_filter`, `liquidity_filter`) are
explicitly documented as **proxies pending real data feeds** -- IQ
Option has no official bid/ask or news API, so these use the best
available signal (candle range, configurable blackout windows, traded
volume) rather than fabricate data that doesn't exist. Swapping in a
real feed later only changes that one filter's internals.

## The standard interface

Every filter subclasses `Filter` and implements:
- `initialize()` -- optional setup hook (default: no-op)
- `validate_inputs(candles, indicators, signal)` -- generic checks by default, extend with `super()`
- `evaluate(candles, indicators, signal)` -- **required**: returns a `FilterResult`
- `explain(result)` -- default: the result's own explanation list; override to customize
- `metadata()` -- name, version, description, params, required indicators, dependencies, supported timeframes/pairs

## FilterResult -- not a bare boolean

```python
FilterResult(
    filter_name="STRONG_TREND_SKIP", filter_version="1.0.0",
    outcome=FilterOutcome.FAIL,
    reason="Strong Trend Skip",
    score=92.0,                       # the filter's own confidence in this decision
    confidence_contribution=-30.0,     # signed adjustment to the signal's overall confidence
    explanation=[
        "ADX above threshold (44.2 > 40)", "EMA slope too strong",
        "Market moving in one direction", "Expected reversal probability too low",
    ],
)
```

## Pipeline -- sequential, stops at first FAIL

```python
from filter_engine import FilterPipeline

pipeline = FilterPipeline()  # every registered filter, in order
result = pipeline.run(candles, signal)

result.accepted          # bool
result.rejected_by        # the failing filter's name, or None
result.final_signal.confidence   # original confidence + every filter's confidence_contribution, clamped [0, 100]
result.rejection_report()          # {"rejected": True, "reason": ..., "confidence": ..., "explanation": [...]}
```

Matches the spec's example exactly: Trend Filter PASS -> ATR Filter PASS
-> Session Filter PASS -> Strong Trend Skip FAIL -> reject, with the
`rejection_report()` giving the "Signal Rejected / Reason / Confidence
/ Explanation" shape directly.

Pick a specific subset and order:
```python
FilterPipeline(filter_names=["TREND_FILTER", "ATR_FILTER", "SESSION_FILTER", "STRONG_TREND_SKIP"])
```

## Auto-discovery -- no manual registration

Identical mechanism to the Strategy Engine: `filters/__init__.py` has
no import list; `registry.discover_filters()` walks the directory with
`pkgutil` and registers any `Filter` subclass it finds. Drop in an 18th
file, it's live -- nothing else changes.

## Analytics

```python
pipeline.analytics.all_stats()      # per-filter passed/rejected/pass_rate, all time
pipeline.analytics.daily_stats()     # same, for one calendar day (keyed off signal timestamp)
pipeline.analytics.rejection_reasons("ATR_FILTER")   # breakdown of *why* a filter rejects
```

Every decision is recorded automatically as the pipeline runs -- no
separate logging step needed.

## Filter effectiveness, ranking, and A/B testing

**Honest scope note:** measuring whether a filter actually improves win
rate requires trade OUTCOMES (win/loss), which only exist once the
Backtesting Engine / Trade Simulator runs accepted signals to
completion. That module doesn't exist yet. So:

- `FilterAnalytics` records PASS/FAIL decisions and pass rates today -- that part is fully real.
- `ABTestRunner` compares **signal-level** acceptance across variants today (real, no outcomes needed):
  ```python
  from filter_engine import ABTestRunner

  runner = ABTestRunner()
  results = runner.run(candles, signals, {
      "strategy_only": [],
      "with_atr_filter": ["ATR_FILTER"],
      "with_all_filters": list_filters(),
  })
  runner.compare(results)   # accepted/rejected counts and rates per variant
  ```
- Win-rate effectiveness and filter ranking take a **pluggable
  `outcome_lookup(signal) -> True/False/None`** callable:
  ```python
  runner.compare_with_outcomes(results, outcome_lookup, baseline_variant="strategy_only")
  ABTestRunner.rank_filters(candles, signals, outcome_lookup)
  ```
  Once the Backtesting Engine exists, it supplies `outcome_lookup` from
  real trade results -- the interface doesn't change. `full_stack_demo.py`
  and the test suite exercise this today with a synthetic outcome
  function so the mechanism is proven, not just declared.

This directly answers the spec's callout: *"did this filter actually
improve the strategy, or did it just reduce the number of trades?"* --
`compare()` shows trade volume, `compare_with_outcomes()` shows win
rate; you need both, side by side, to tell the difference.

## Validation

Same rigor as the Strategy Engine: candles/indicators/signal type
checks, required OHLC columns, minimum history, aligned candles/
indicators, every declared indicator column present, **the latest row**
free of NaN in required indicator columns (warmup-period NaN elsewhere
is fine), no NaN in candle OHLC, ascending timestamp order. All raise
`FilterInputError` with a specific message.

## Tests

```
python -m pytest filter_engine/tests/ -v
```

272 tests (9 benign skips -- e.g. filters like `SESSION_FILTER` that
genuinely only need 1 candle of history don't get the
insufficient-history check). Covers exactly what the spec asked for,
parametrized across all 17 real filters: missing indicators, invalid
input, NaN handling, parameter validation, metadata validation,
deterministic behaviour, and explainability -- plus dedicated pipeline
tests (sequential stop-at-first-FAIL, confidence math, rejection
reports), analytics tests (recording, daily/all stats, rejection-reason
breakdown), and A/B-testing tests (variant comparison, outcome-based win
rate and delta, ranking).

## What's next

The **Backtesting Engine**: runs Historical Data -> Indicator Engine ->
Strategy Engine -> Filter Engine end-to-end over real history, simulates
trades on every accepted signal, and is what finally supplies real
`outcome_lookup` data back into this module's A/B testing and
effectiveness reporting.
