"""Tests for the filter registry: auto-discovery, no manual
registration required."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from filter_engine import discover_filters, get_filter_class, list_filters, list_metadata
from filter_engine.base import Filter

EXPECTED_FILTERS = {
    "TREND_FILTER", "VOLATILITY_FILTER", "ATR_FILTER", "BOLLINGER_FILTER",
    "SESSION_FILTER", "SPREAD_FILTER", "FAKE_BREAKOUT_FILTER",
    "SUPPORT_RESISTANCE_FILTER", "CONSECUTIVE_CANDLE_FILTER",
    "MARKET_STRUCTURE_FILTER", "MOMENTUM_FILTER", "REVERSAL_CONFIRMATION_FILTER",
    "STRONG_TREND_SKIP", "LOW_VOLATILITY_SKIP", "MIDDLE_BAND_SKIP",
    "NEWS_FILTER", "LIQUIDITY_FILTER",
}


def test_all_filter_files_are_auto_discovered():
    assert EXPECTED_FILTERS == set(list_filters())


def test_discovered_classes_are_filter_subclasses():
    registry = discover_filters()
    for name, cls in registry.items():
        assert issubclass(cls, Filter)
        assert cls is not Filter


def test_get_filter_class_case_insensitive():
    assert get_filter_class("trend_filter") is get_filter_class("TREND_FILTER")


def test_unknown_filter_raises():
    with pytest.raises(KeyError):
        get_filter_class("NOT_A_REAL_FILTER")


def test_list_metadata_returns_one_entry_per_filter():
    meta = list_metadata()
    names = {m["name"] for m in meta}
    assert names == EXPECTED_FILTERS


def test_discovery_is_idempotent():
    first = discover_filters()
    second = discover_filters()
    assert first is second
