"""
Automatic filter discovery -- identical philosophy to the Strategy
Engine's registry. Drop a file into `filters/` that defines a `Filter`
subclass with a `name`, and it's available everywhere. No central list,
no decorator, nothing else in the platform changes.
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil
from typing import Type

from .base import Filter

_REGISTRY: dict[str, Type[Filter]] = {}
_DISCOVERED = False


def discover_filters(force: bool = False) -> dict[str, Type[Filter]]:
    global _DISCOVERED
    if _DISCOVERED and not force:
        return _REGISTRY

    if force:
        _REGISTRY.clear()

    from . import filters as filters_pkg

    for _, module_name, is_pkg in pkgutil.iter_modules(filters_pkg.__path__):
        if is_pkg:
            continue
        full_name = f"{filters_pkg.__name__}.{module_name}"
        module = importlib.import_module(full_name)

        for _, obj in inspect.getmembers(module, inspect.isclass):
            if (
                issubclass(obj, Filter)
                and obj is not Filter
                and obj.__module__ == full_name
                and getattr(obj, "name", None)
            ):
                key = obj.name.upper()
                if key in _REGISTRY and _REGISTRY[key] is not obj:
                    raise ValueError(
                        f"Duplicate filter name '{obj.name}' found in {full_name} "
                        f"(already registered from {_REGISTRY[key].__module__})"
                    )
                _REGISTRY[key] = obj

    _DISCOVERED = True
    return _REGISTRY


def get_filter_class(name: str) -> Type[Filter]:
    registry = discover_filters()
    key = name.upper()
    if key not in registry:
        raise KeyError(f"Unknown filter '{name}'. Available: {sorted(registry)}")
    return registry[key]


def list_filters() -> list[str]:
    return sorted(discover_filters())


def list_metadata() -> list[dict]:
    return [get_filter_class(name)().metadata().to_dict() for name in list_filters()]
