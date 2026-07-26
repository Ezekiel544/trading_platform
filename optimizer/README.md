# Parameter Optimizer

Connects to backtesting_engine.ParameterSweep's grid-search interface
with smarter search strategies and pluggable objectives -- "run a
strategy through 100 parameter sets and rank the results," but able to
search larger and continuous spaces than a full cartesian grid allows.

## Layout

- space.py: parameter space spec (lists, ranges, continuous tuples) + sampling
- objectives.py: win_rate_objective, profitability_objective, robust_score_objective
- search_strategies.py: GridSearch, RandomSearch, GeneticSearch (common interface)
- optimizer.py: ParameterOptimizer -- ties a search strategy + objective to BacktestEngine
- tests/: 27 tests

## Parameter spaces

    space = {
        "rsi_period": [10, 14, 21],       # discrete choices
        "adx_threshold": range(15, 35, 5), # discrete range
        "atr_multiplier": (1.5, 3.0),       # continuous range (random/genetic only)
    }

GridSearch expands ranges/lists into a full cartesian product (a
continuous tuple has no natural grid and raises an error there --
use RandomSearch or GeneticSearch for continuous params).

## Search strategies

- GridSearch: exhaustive, deterministic. Only sensible for small/fully-discrete spaces.
- RandomSearch: samples `budget` combinations, avoiding duplicates where possible.
  Often finds a near-optimum faster than grid search on larger spaces.
- GeneticSearch: evolves a population toward higher-scoring regions
  (elitism + crossover + mutation). Better than random search when good
  parameter regions are contiguous -- usually true for period-like
  trading parameters. Verified in tests to actually improve its best
  score across generations, not just sample randomly forever.

All three share one interface (`SearchStrategy.run(param_space, evaluate, budget)`),
so swapping strategies is a one-line change.

## Objectives

Raw win rate is available (`win_rate_objective`) but it rewards a lucky
3-trade 100%-win-rate config over a robust 300-trade 65%-win-rate one.
`robust_score_objective(min_trades=20, loss_streak_penalty=0.01)` is
the recommended default: win rate, penalized for long losing streaks
and for not clearing a minimum trade-count floor.

    from optimizer import ParameterOptimizer, RandomSearch, robust_score_objective

    opt = ParameterOptimizer(objective=robust_score_objective(min_trades=30))
    report = opt.optimize(
        candles, "MACD_CROSS",
        {"macd_fast_period": range(6, 20, 2), "macd_slow_period": range(20, 40, 2)},
        search_strategy=RandomSearch(seed=1), budget=40, filter_names=["ATR_FILTER"],
    )
    report.best.params, report.best.score
    report.ranked()   # full leaderboard as a DataFrame

## Invalid parameter combinations are handled, not fatal

Several strategies have inter-parameter constraints (MACD requires
`fast_period < slow_period`, Parabolic SAR requires `step <= max_step`).
A search strategy sampling freely across ranges WILL generate invalid
combinations sometimes. These are caught, scored `-inf`, and ranked
last -- the search keeps going instead of crashing. `report.best`
automatically excludes them. This was a real gap found and fixed during
testing: an early version let one invalid MACD combo (fast >= slow)
raise uncaught and take down the whole optimization run.

## Tests

    python -m pytest optimizer/tests/ -v

27 tests: parameter space sampling/grid expansion, all three objective
functions (including the loss-streak and low-trade-count penalties),
search strategy mechanics tested against a fast fake evaluator
(deterministic behavior, budget respected, genetic search's best score
improving across generations), and integration tests against the real
BacktestEngine (including the invalid-parameter-combo robustness fix).

## What's next

This is the last piece the earlier modules' "what's next" sections
pointed to. From here: **Paper Trading** -- running the same
StrategyEngine + FilterPipeline this optimizer just tuned on
live-streaming candles instead of historical ones, reusing every
module built across this whole platform unchanged.
