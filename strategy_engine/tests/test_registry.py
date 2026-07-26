"""Tests for the strategy registry: auto-discovery, no manual
registration required."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from strategy_engine import discover_strategies, get_strategy_class, list_strategies, list_metadata
from strategy_engine.base import Strategy


EXPECTED_STRATEGIES = {
    "BB_REVERSAL", "EMA_PULLBACK", "TREND_FOLLOW", "MACD_CROSS", "BREAKOUT", "SUPPORT_RESISTANCE",
}


def test_all_strategy_files_are_auto_discovered():
    """No manual registration list anywhere -- every .py file dropped
    into strategies/ should show up here purely from its own class
    definition."""
    assert EXPECTED_STRATEGIES.issubset(set(list_strategies()))


def test_discovered_classes_are_strategy_subclasses():
    registry = discover_strategies()
    for name, cls in registry.items():
        assert issubclass(cls, Strategy)
        assert cls is not Strategy


def test_get_strategy_class_case_insensitive():
    assert get_strategy_class("bb_reversal") is get_strategy_class("BB_REVERSAL")


def test_unknown_strategy_raises():
    with pytest.raises(KeyError):
        get_strategy_class("NOT_A_REAL_STRATEGY")


def test_list_metadata_returns_one_entry_per_strategy():
    meta = list_metadata()
    names = {m["name"] for m in meta}
    assert EXPECTED_STRATEGIES.issubset(names)


def test_discovery_is_idempotent():
    first = discover_strategies()
    second = discover_strategies()
    assert first is second  # cached, not re-scanned every call
