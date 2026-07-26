"""
Search strategies: given a parameter space and an evaluation function,
decide which parameter combinations to actually try, within a fixed
budget (number of backtests to run -- each backtest is the expensive
step, so the budget is what matters for wall-clock time).

- GridSearch: exhaustive, deterministic, only sensible for small/discrete
  spaces (reuses backtesting_engine.ParameterSweep under the hood).
- RandomSearch: samples `budget` random combinations -- often finds a
  near-optimum faster than grid search on larger spaces, since it
  doesn't waste budget on a full cartesian product.
- GeneticSearch: evolves a population toward higher-scoring regions of
  the space -- better than random search when good parameter regions
  are contiguous (usually true for period-like trading parameters).
"""

from __future__ import annotations

import random
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Callable, Optional

from backtesting_engine.engine import BacktestResult
from .space import ParamSpace, grid_values, sample_param, sample_params


@dataclass
class EvalResult:
    params: dict[str, Any]
    score: float
    result: Optional[BacktestResult]  # None if this parameter combination was structurally invalid


EvaluateFn = Callable[[dict[str, Any]], EvalResult]


class SearchStrategy(ABC):
    @abstractmethod
    def run(self, param_space: ParamSpace, evaluate: EvaluateFn, budget: int) -> list[EvalResult]:
        raise NotImplementedError


class GridSearch(SearchStrategy):
    def run(self, param_space: ParamSpace, evaluate: EvaluateFn, budget: int) -> list[EvalResult]:
        keys = list(param_space.keys())
        value_lists = [grid_values(param_space[k]) for k in keys]

        combos = [{}]
        for key, values in zip(keys, value_lists):
            combos = [dict(c, **{key: v}) for c in combos for v in values]

        if len(combos) > budget:
            combos = combos[:budget]  # deterministic truncation -- caller asked for a hard cap

        return [evaluate(params) for params in combos]


class RandomSearch(SearchStrategy):
    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)

    def run(self, param_space: ParamSpace, evaluate: EvaluateFn, budget: int) -> list[EvalResult]:
        seen = set()
        results = []
        attempts = 0
        max_attempts = budget * 5  # allow some retries to avoid duplicate param sets, but don't loop forever
        while len(results) < budget and attempts < max_attempts:
            attempts += 1
            params = sample_params(param_space, self.rng)
            key = tuple(sorted(params.items()))
            if key in seen:
                continue
            seen.add(key)
            results.append(evaluate(params))
        return results


class GeneticSearch(SearchStrategy):
    def __init__(self, seed: int = 42, population_size: int = 10, elite_frac: float = 0.3, mutation_rate: float = 0.2):
        self.rng = random.Random(seed)
        self.population_size = population_size
        self.elite_frac = elite_frac
        self.mutation_rate = mutation_rate

    def _crossover(self, parent_a: dict, parent_b: dict) -> dict:
        return {k: (parent_a[k] if self.rng.random() < 0.5 else parent_b[k]) for k in parent_a}

    def _mutate(self, params: dict, param_space: ParamSpace) -> dict:
        mutated = dict(params)
        for key, spec in param_space.items():
            if self.rng.random() < self.mutation_rate:
                mutated[key] = sample_param(spec, self.rng)
        return mutated

    def run(self, param_space: ParamSpace, evaluate: EvaluateFn, budget: int) -> list[EvalResult]:
        generations = max(1, budget // self.population_size)
        all_results: list[EvalResult] = []

        population = [sample_params(param_space, self.rng) for _ in range(self.population_size)]

        for _ in range(generations):
            scored = [evaluate(p) for p in population]
            all_results.extend(scored)

            scored.sort(key=lambda r: r.score, reverse=True)
            n_elite = max(1, int(len(scored) * self.elite_frac))
            elites = [r.params for r in scored[:n_elite]]

            next_population = list(elites)  # elitism: carry the best forward unchanged
            while len(next_population) < self.population_size:
                if len(elites) >= 2:
                    parent_a, parent_b = self.rng.sample(elites, k=2)
                else:
                    parent_a = parent_b = elites[0]
                child = self._crossover(parent_a, parent_b)
                child = self._mutate(child, param_space)
                next_population.append(child)

            population = next_population[: self.population_size]

        return all_results
