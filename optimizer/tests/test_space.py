"""Tests for parameter space sampling and grid expansion."""

import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from optimizer.space import sample_param, sample_params, grid_values, is_continuous_range


def test_is_continuous_range_detects_numeric_tuple():
    assert is_continuous_range((1.0, 5.0)) is True
    assert is_continuous_range([1.0, 5.0]) is False
    assert is_continuous_range((1, 2, 3)) is False


def test_sample_param_from_list():
    rng = random.Random(1)
    for _ in range(20):
        assert sample_param([1, 2, 3], rng) in {1, 2, 3}


def test_sample_param_from_range():
    rng = random.Random(1)
    for _ in range(20):
        assert sample_param(range(10, 20, 2), rng) in {10, 12, 14, 16, 18}


def test_sample_param_from_continuous_range():
    rng = random.Random(1)
    for _ in range(20):
        v = sample_param((1.0, 5.0), rng)
        assert 1.0 <= v <= 5.0


def test_sample_param_rejects_unsupported_spec():
    with pytest.raises(ValueError):
        sample_param({"not": "supported"}, random.Random(1))


def test_sample_params_covers_every_key():
    space = {"a": [1, 2], "b": range(0, 10, 2), "c": (0.0, 1.0)}
    result = sample_params(space, random.Random(1))
    assert set(result.keys()) == {"a", "b", "c"}


def test_grid_values_from_range():
    assert grid_values(range(0, 10, 2)) == [0, 2, 4, 6, 8]


def test_grid_values_from_list():
    assert grid_values([1, 2, 3]) == [1, 2, 3]


def test_grid_values_rejects_continuous_range():
    with pytest.raises(ValueError):
        grid_values((1.0, 5.0))
