"""
Central registry mapping indicator name -> Indicator class.

Strategies and the engine refer to indicators by name/string (e.g.
"RSI", "EMA") so they never need to import concrete indicator classes
directly. New indicators register themselves with `@register_indicator`
and are immediately available everywhere -- no other file needs edits.
"""

from __future__ import annotations

from typing import Type

from .base import Indicator

_REGISTRY: dict[str, Type[Indicator]] = {}


def register_indicator(cls: Type[Indicator]) -> Type[Indicator]:
    key = cls.name.upper()
    if key in _REGISTRY and _REGISTRY[key] is not cls:
        raise ValueError(f"Indicator name '{cls.name}' is already registered")
    _REGISTRY[key] = cls
    return cls


def get_indicator_class(name: str) -> Type[Indicator]:
    key = name.upper()
    if key not in _REGISTRY:
        raise KeyError(
            f"Unknown indicator '{name}'. Available: {sorted(_REGISTRY)}"
        )
    return _REGISTRY[key]


def list_indicators() -> list[str]:
    return sorted(_REGISTRY)


def list_metadata() -> list[dict]:
    """Metadata for every registered indicator, using default params --
    useful for building a UI/CLI catalog of what's available."""
    out = []
    for name in list_indicators():
        cls = _REGISTRY[name]
        out.append(cls().metadata().__dict__)
    return out
