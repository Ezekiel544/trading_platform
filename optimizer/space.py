"""
Parameter space definitions shared by every search strategy.

A space maps param name -> one of:
  - a plain list of choices:      {"rsi_period": [10, 14, 21]}
  - a numeric range (low, high):  {"adx_threshold": (15.0, 35.0)}   -- sampled continuously
  - an integer range with step:   {"rsi_period": range(10, 30, 2)}  -- sampled from the range

Grid search expands ranges into discrete steps (see grid()); random and
genetic search sample directly from choices/continuous ranges.
"""

from __future__ import annotations

import random
from typing import Any

ParamSpace = dict[str, Any]


def is_continuous_range(spec: Any) -> bool:
    return isinstance(spec, tuple) and len(spec) == 2 and all(isinstance(v, (int, float)) for v in spec)


def sample_param(spec: Any, rng: random.Random) -> Any:
    if isinstance(spec, range):
        return rng.choice(list(spec))
    if is_continuous_range(spec):
        low, high = spec
        value = rng.uniform(low, high)
        return round(value, 6) if isinstance(low, float) or isinstance(high, float) else int(value)
    if isinstance(spec, (list, tuple)):
        return rng.choice(list(spec))
    raise ValueError(f"Unsupported parameter space spec: {spec!r}")


def sample_params(space: ParamSpace, rng: random.Random) -> dict[str, Any]:
    return {name: sample_param(spec, rng) for name, spec in space.items()}


def grid_values(spec: Any) -> list[Any]:
    """Discrete values a spec expands to for grid search."""
    if isinstance(spec, range):
        return list(spec)
    if is_continuous_range(spec):
        raise ValueError(
            f"Continuous range {spec!r} has no natural grid -- use RandomSearch/GeneticSearch, "
            f"or provide an explicit list/range instead for grid search."
        )
    return list(spec)
