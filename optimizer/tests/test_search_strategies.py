"""Tests for GridSearch, RandomSearch, GeneticSearch -- using a fake,
cheap evaluate function (no real backtests) to test search MECHANICS in
isolation, fast."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from optimizer.search_strategies import GridSearch, RandomSearch, GeneticSearch, EvalResult


def _fake_evaluate(params):
    # deterministic "quality" function: higher a, lower b is better --
    # gives search strategies something real to climb toward
    score = params["a"] - params.get("b", 0)
    return EvalResult(params=params, score=score, result=None)


def test_grid_search_evaluates_full_cartesian_product():
    space = {"a": [1, 2, 3], "b": [10, 20]}
    results = GridSearch().run(space, _fake_evaluate, budget=100)
    assert len(results) == 6


def test_grid_search_respects_budget_cap():
    space = {"a": [1, 2, 3], "b": [10, 20]}
    results = GridSearch().run(space, _fake_evaluate, budget=3)
    assert len(results) == 3


def test_random_search_respects_budget():
    space = {"a": range(0, 100), "b": [1, 2, 3]}
    results = RandomSearch(seed=1).run(space, _fake_evaluate, budget=15)
    assert len(results) == 15


def test_random_search_avoids_duplicate_param_sets_when_possible():
    space = {"a": [1, 2, 3], "b": [10, 20]}  # only 6 possible combos
    results = RandomSearch(seed=1).run(space, _fake_evaluate, budget=6)
    seen = {tuple(sorted(r.params.items())) for r in results}
    assert len(seen) == 6  # all 6 unique combos found, none repeated


def test_random_search_is_deterministic_with_fixed_seed():
    space = {"a": range(0, 50), "b": [1, 2, 3, 4]}
    r1 = RandomSearch(seed=7).run(space, _fake_evaluate, budget=10)
    r2 = RandomSearch(seed=7).run(space, _fake_evaluate, budget=10)
    assert [r.params for r in r1] == [r.params for r in r2]


def test_genetic_search_respects_approximate_budget():
    space = {"a": range(0, 20), "b": range(0, 10)}
    results = GeneticSearch(seed=1, population_size=5).run(space, _fake_evaluate, budget=20)
    assert len(results) == 20  # population_size(5) * generations(20//5=4)


def test_genetic_search_improves_over_generations():
    """The best score seen should trend upward across generations for
    a smooth, climbable objective -- proves selection/crossover/mutation
    are actually doing something, not just randomly sampling forever."""
    space = {"a": range(0, 100), "b": range(0, 5)}
    search = GeneticSearch(seed=3, population_size=8, elite_frac=0.25, mutation_rate=0.3)
    results = search.run(space, _fake_evaluate, budget=64)  # 8 generations

    generation_size = 8
    generations = [results[i:i + generation_size] for i in range(0, len(results), generation_size)]
    best_per_gen = [max(r.score for r in gen) for gen in generations]

    assert best_per_gen[-1] >= best_per_gen[0]


def test_genetic_search_is_deterministic_with_fixed_seed():
    space = {"a": range(0, 30), "b": range(0, 10)}
    r1 = GeneticSearch(seed=5, population_size=4).run(space, _fake_evaluate, budget=16)
    r2 = GeneticSearch(seed=5, population_size=4).run(space, _fake_evaluate, budget=16)
    assert [r.params for r in r1] == [r.params for r in r2]
