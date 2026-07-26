"""
Automatic strategy discovery.

Adding a new strategy is: drop one file into `strategies/` that defines
a `Strategy` subclass with a `name`. That's it -- no central list to
edit, no decorator required, nothing else in the platform changes.
`discover_strategies()` walks the `strategies` package, imports every
module in it, and picks up every `Strategy` subclass it finds defined
there.
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil
from typing import Type

from .base import Strategy

_REGISTRY: dict[str, Type[Strategy]] = {}
_DISCOVERED = False


def discover_strategies(force: bool = False) -> dict[str, Type[Strategy]]:
    """Import every module under `strategy_engine.strategies` and
    register any `Strategy` subclass defined there. Idempotent -- safe
    to call repeatedly; pass force=True to re-scan (e.g. after adding a
    file at runtime)."""
    global _DISCOVERED
    if _DISCOVERED and not force:
        return _REGISTRY

    if force:
        _REGISTRY.clear()

    from . import strategies as strategies_pkg

    for _, module_name, is_pkg in pkgutil.iter_modules(strategies_pkg.__path__):
        if is_pkg:
            continue
        full_name = f"{strategies_pkg.__name__}.{module_name}"
        module = importlib.import_module(full_name)

        for _, obj in inspect.getmembers(module, inspect.isclass):
            if (
                issubclass(obj, Strategy)
                and obj is not Strategy
                and obj.__module__ == full_name
                and getattr(obj, "name", None)
            ):
                key = obj.name.upper()
                if key in _REGISTRY and _REGISTRY[key] is not obj:
                    raise ValueError(
                        f"Duplicate strategy name '{obj.name}' found in "
                        f"{full_name} (already registered from {_REGISTRY[key].__module__})"
                    )
                _REGISTRY[key] = obj

    _DISCOVERED = True
    return _REGISTRY


def get_strategy_class(name: str) -> Type[Strategy]:
    registry = discover_strategies()
    key = name.upper()
    if key not in registry:
        raise KeyError(f"Unknown strategy '{name}'. Available: {sorted(registry)}")
    return registry[key]


def list_strategies() -> list[str]:
    return sorted(discover_strategies())


def list_metadata() -> list[dict]:
    """Metadata for every discovered strategy, instantiated with
    default params -- a catalog of what's available and what each one
    needs."""
    return [get_strategy_class(name)().metadata().to_dict() for name in list_strategies()]
