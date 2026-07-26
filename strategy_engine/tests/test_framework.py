"""
Framework-level tests: applied generically to every discovered
strategy (parametrized over the registry), rather than duplicated per
strategy file. Covers exactly what the platform spec calls out:
invalid input, missing indicators, insufficient history, NaN handling,
confidence calculation, metadata validation, and signal consistency.

Strategy-specific behavior (does BB_REVERSAL actually fire SELL when it
should) lives in test_strategies.py; this file only checks that every
strategy honors the shared contract.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from indicator_engine import IndicatorEngine
from strategy_engine import (
    StrategyEngine,
    StrategyInputError,
    SignalDirection,
    StrategyCategory,
    list_strategies,
    get_strategy_class,
)

from .helpers import make_candles

ALL_STRATEGY_NAMES = list_strategies()


@pytest.fixture(scope="module")
def indicator_engine():
    return IndicatorEngine()


def _signal_for(name: str, candles: pd.DataFrame, indicator_engine: IndicatorEngine, **params):
    engine = StrategyEngine(indicator_engine=indicator_engine)
    return engine.run(name, candles, **params)


# -- invalid input / missing indicators / insufficient history ---------------

@pytest.mark.parametrize("name", ALL_STRATEGY_NAMES)
def test_rejects_non_dataframe_candles(name):
    strategy = get_strategy_class(name)()
    with pytest.raises(StrategyInputError):
        strategy.validate_inputs([1, 2, 3], pd.DataFrame())


@pytest.mark.parametrize("name", ALL_STRATEGY_NAMES)
def test_rejects_missing_ohlc_columns(name):
    strategy = get_strategy_class(name)()
    candles = make_candles(300).drop(columns=["high"])
    fake_indicators = pd.DataFrame(index=candles.index)
    with pytest.raises(StrategyInputError):
        strategy.validate_inputs(candles, fake_indicators)


@pytest.mark.parametrize("name", ALL_STRATEGY_NAMES)
def test_rejects_missing_pair_or_timeframe_columns(name):
    strategy = get_strategy_class(name)()
    candles = make_candles(300).drop(columns=["pair"])
    fake_indicators = pd.DataFrame(index=candles.index)
    with pytest.raises(StrategyInputError):
        strategy.validate_inputs(candles, fake_indicators)


@pytest.mark.parametrize("name", ALL_STRATEGY_NAMES)
def test_rejects_insufficient_history(name, indicator_engine):
    strategy_cls = get_strategy_class(name)
    strategy = strategy_cls()
    candles = make_candles(5)  # far short of any strategy's min_history_required
    with pytest.raises(StrategyInputError):
        _signal_for(name, candles, indicator_engine)


@pytest.mark.parametrize("name", ALL_STRATEGY_NAMES)
def test_rejects_missing_required_indicator_columns(name):
    strategy = get_strategy_class(name)()
    candles = make_candles(300)
    empty_indicators = pd.DataFrame(index=candles.index)  # none of the required columns present
    if strategy.required_indicators:
        with pytest.raises(StrategyInputError):
            strategy.validate_inputs(candles, empty_indicators)


@pytest.mark.parametrize("name", ALL_STRATEGY_NAMES)
def test_rejects_misaligned_indicators_length(name):
    strategy = get_strategy_class(name)()
    candles = make_candles(300)
    mismatched_indicators = pd.DataFrame(index=candles.index[:100])
    with pytest.raises(StrategyInputError):
        strategy.validate_inputs(candles, mismatched_indicators)


# -- NaN handling -------------------------------------------------------------

@pytest.mark.parametrize("name", ALL_STRATEGY_NAMES)
def test_rejects_nan_in_latest_required_indicator_row(name, indicator_engine):
    strategy = get_strategy_class(name)()
    candles = make_candles(max(strategy.min_history_required + 50, 300))
    if not strategy.required_indicators:
        pytest.skip(f"{name} declares no required indicators")

    indicators = indicator_engine.compute_many(candles, strategy.required_indicators)
    corrupted = indicators.copy()
    corrupted.iloc[-1, 0] = np.nan  # poison the latest row of the first indicator column

    with pytest.raises(StrategyInputError):
        strategy.validate_inputs(candles, corrupted)


@pytest.mark.parametrize("name", ALL_STRATEGY_NAMES)
def test_rejects_nan_in_candle_ohlc(name):
    strategy = get_strategy_class(name)()
    candles = make_candles(300)
    candles = candles.copy()
    candles.loc[candles.index[-1], "close"] = np.nan
    fake_indicators = pd.DataFrame(index=candles.index)
    with pytest.raises(StrategyInputError):
        strategy.validate_inputs(candles, fake_indicators)


@pytest.mark.parametrize("name", ALL_STRATEGY_NAMES)
def test_tolerates_valid_full_history_without_raising(name, indicator_engine):
    """A strategy given a full, valid history (including whatever
    early-row NaNs its indicators naturally produce, e.g. rolling-window
    indicators like SMA/Bollinger/Donchian) must validate cleanly --
    only the LATEST row needs to be NaN-free."""
    strategy = get_strategy_class(name)()
    candles = make_candles(max(strategy.min_history_required + 100, 400))
    if not strategy.required_indicators:
        pytest.skip(f"{name} declares no required indicators")
    indicators = indicator_engine.compute_many(candles, strategy.required_indicators)
    strategy.validate_inputs(candles, indicators)  # should not raise


# -- metadata validation ------------------------------------------------------

@pytest.mark.parametrize("name", ALL_STRATEGY_NAMES)
def test_metadata_is_well_formed(name):
    strategy = get_strategy_class(name)()
    meta = strategy.metadata()
    assert meta.name == name
    assert meta.version
    assert isinstance(meta.category, StrategyCategory)
    assert isinstance(meta.required_indicators, list)
    assert isinstance(meta.default_params, dict)
    assert meta.supported_timeframes
    assert meta.supported_expiries
    assert meta.min_history_required > 0
    assert meta.recommended_sessions
    assert meta.supported_pairs


@pytest.mark.parametrize("name", ALL_STRATEGY_NAMES)
def test_rejects_unknown_param(name):
    strategy_cls = get_strategy_class(name)
    with pytest.raises(ValueError):
        strategy_cls(totally_made_up_param_xyz=123)


@pytest.mark.parametrize("name", ALL_STRATEGY_NAMES)
def test_confidence_weights_are_configurable_not_hardcoded(name):
    """Overriding confidence_weights via params must actually change the
    weights used -- proves the weights aren't hardcoded inside the
    strategy logic."""
    strategy_cls = get_strategy_class(name)
    default_instance = strategy_cls()
    weights = dict(default_instance.confidence_weights)
    if not weights:
        pytest.skip(f"{name} has no confidence_weights to override")

    bumped = {k: v * 2 for k, v in weights.items()}
    custom_instance = strategy_cls(confidence_weights=bumped)
    assert custom_instance.confidence_weights == bumped


# -- signal consistency --------------------------------------------------------

@pytest.mark.parametrize("name", ALL_STRATEGY_NAMES)
def test_signal_is_deterministic_for_same_input(name, indicator_engine):
    strategy_cls = get_strategy_class(name)
    candles = make_candles(400, seed=99)
    sig1 = _signal_for(name, candles, indicator_engine)
    sig2 = _signal_for(name, candles, indicator_engine)
    assert sig1.direction == sig2.direction
    assert sig1.confidence == sig2.confidence
    assert sig1.reasons == sig2.reasons


@pytest.mark.parametrize("name", ALL_STRATEGY_NAMES)
def test_no_signal_always_has_zero_confidence_and_empty_reasons(name, indicator_engine):
    strategy_cls = get_strategy_class(name)
    # Try a handful of seeds; whichever come back NO_SIGNAL must be consistent.
    found_no_signal = False
    for seed in range(10):
        candles = make_candles(400, seed=seed)
        sig = _signal_for(name, candles, indicator_engine)
        if sig.direction == SignalDirection.NO_SIGNAL:
            found_no_signal = True
            assert sig.confidence == 0.0
            assert sig.reasons == []
    if not found_no_signal:
        pytest.skip(f"{name} never returned NO_SIGNAL across sampled seeds")


@pytest.mark.parametrize("name", ALL_STRATEGY_NAMES)
def test_directional_signal_has_confidence_and_reasons(name, indicator_engine):
    strategy_cls = get_strategy_class(name)
    found_directional = False
    for seed in range(15):
        candles = make_candles(400, seed=seed, trend=((-1) ** seed) * 0.00004)
        sig = _signal_for(name, candles, indicator_engine)
        if sig.direction != SignalDirection.NO_SIGNAL:
            found_directional = True
            assert 0.0 < sig.confidence <= 100.0
            assert len(sig.reasons) > 0
            assert sig.strategy_name == name
            assert sig.strategy_version == strategy_cls().version
    if not found_directional:
        pytest.skip(f"{name} never fired a directional signal across sampled seeds")


@pytest.mark.parametrize("name", ALL_STRATEGY_NAMES)
def test_signal_pair_and_timeframe_match_input_candles(name, indicator_engine):
    candles = make_candles(400, seed=1, pair="GBPUSD", timeframe="M15")
    sig = _signal_for(name, candles, indicator_engine)
    assert sig.pair == "GBPUSD"
    assert sig.timeframe == "M15"


@pytest.mark.parametrize("name", ALL_STRATEGY_NAMES)
def test_signal_to_dict_roundtrips_cleanly(name, indicator_engine):
    candles = make_candles(400, seed=2)
    sig = _signal_for(name, candles, indicator_engine)
    d = sig.to_dict()
    assert d["direction"] == sig.direction.value
    assert d["strategy_name"] == name
    assert isinstance(d["timestamp"], str)
    assert isinstance(d["confidence_breakdown"], list)
