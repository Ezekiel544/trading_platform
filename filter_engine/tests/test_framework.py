"""
Framework-level tests: applied generically to every discovered filter.
Covers exactly what the spec calls out: missing indicators, invalid
input, NaN handling, parameter validation, metadata validation,
deterministic behaviour, and explainability.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from indicator_engine import IndicatorEngine
from filter_engine import FilterOutcome, FilterInputError, list_filters, get_filter_class
from strategy_engine import SignalDirection

from .helpers import make_candles, make_signal

ALL_FILTER_NAMES = list_filters()


@pytest.fixture(scope="module")
def indicator_engine():
    return IndicatorEngine()


def _indicators_for(filt, candles, indicator_engine):
    if not filt.required_indicators:
        return pd.DataFrame(index=candles.index)
    return indicator_engine.compute_many(candles, filt.required_indicators)


# -- invalid input -------------------------------------------------------------

@pytest.mark.parametrize("name", ALL_FILTER_NAMES)
def test_rejects_non_dataframe_candles(name):
    filt = get_filter_class(name)()
    signal = make_signal(make_candles(300))
    with pytest.raises(FilterInputError):
        filt.validate_inputs([1, 2, 3], pd.DataFrame(), signal)


@pytest.mark.parametrize("name", ALL_FILTER_NAMES)
def test_rejects_non_signal_object(name):
    filt = get_filter_class(name)()
    candles = make_candles(300)
    with pytest.raises(FilterInputError):
        filt.validate_inputs(candles, pd.DataFrame(index=candles.index), {"direction": "BUY"})


@pytest.mark.parametrize("name", ALL_FILTER_NAMES)
def test_rejects_missing_ohlc_columns(name):
    filt = get_filter_class(name)()
    candles = make_candles(300).drop(columns=["high"])
    signal = make_signal(make_candles(300))
    with pytest.raises(FilterInputError):
        filt.validate_inputs(candles, pd.DataFrame(index=candles.index), signal)


# -- missing indicators / insufficient history --------------------------------

@pytest.mark.parametrize("name", ALL_FILTER_NAMES)
def test_rejects_missing_required_indicator_columns(name):
    filt = get_filter_class(name)()
    candles = make_candles(300)
    signal = make_signal(candles)
    empty_indicators = pd.DataFrame(index=candles.index)
    if filt.required_indicators:
        with pytest.raises(FilterInputError):
            filt.validate_inputs(candles, empty_indicators, signal)


@pytest.mark.parametrize("name", ALL_FILTER_NAMES)
def test_rejects_insufficient_history(name):
    filt = get_filter_class(name)()
    if filt.min_history_required <= 3:
        pytest.skip(f"{name} genuinely only needs {filt.min_history_required} candle(s)")
    candles = make_candles(3)
    signal = make_signal(candles)
    with pytest.raises(FilterInputError):
        filt.validate_inputs(candles, pd.DataFrame(index=candles.index), signal)


@pytest.mark.parametrize("name", ALL_FILTER_NAMES)
def test_rejects_misaligned_indicators_length(name):
    filt = get_filter_class(name)()
    candles = make_candles(300)
    signal = make_signal(candles)
    mismatched = pd.DataFrame(index=candles.index[:100])
    with pytest.raises(FilterInputError):
        filt.validate_inputs(candles, mismatched, signal)


# -- NaN handling ---------------------------------------------------------------

@pytest.mark.parametrize("name", ALL_FILTER_NAMES)
def test_rejects_nan_in_latest_required_indicator_row(name, indicator_engine):
    filt = get_filter_class(name)()
    candles = make_candles(max(filt.min_history_required + 50, 300))
    signal = make_signal(candles)
    if not filt.required_indicators:
        pytest.skip(f"{name} declares no required indicators")

    indicators = indicator_engine.compute_many(candles, filt.required_indicators)
    corrupted = indicators.copy()
    corrupted.iloc[-1, 0] = np.nan
    with pytest.raises(FilterInputError):
        filt.validate_inputs(candles, corrupted, signal)


@pytest.mark.parametrize("name", ALL_FILTER_NAMES)
def test_rejects_nan_in_candle_ohlc(name):
    filt = get_filter_class(name)()
    candles = make_candles(300).copy()
    candles.loc[candles.index[-1], "close"] = np.nan
    signal = make_signal(make_candles(300))
    with pytest.raises(FilterInputError):
        filt.validate_inputs(candles, pd.DataFrame(index=candles.index), signal)


@pytest.mark.parametrize("name", ALL_FILTER_NAMES)
def test_tolerates_valid_full_history_without_raising(name, indicator_engine):
    filt = get_filter_class(name)()
    candles = make_candles(max(filt.min_history_required + 100, 400))
    signal = make_signal(candles)
    indicators = _indicators_for(filt, candles, indicator_engine)
    filt.validate_inputs(candles, indicators, signal)  # should not raise


# -- parameter validation --------------------------------------------------------

@pytest.mark.parametrize("name", ALL_FILTER_NAMES)
def test_rejects_unknown_param(name):
    cls = get_filter_class(name)
    with pytest.raises(ValueError):
        cls(totally_made_up_param_xyz=123)


@pytest.mark.parametrize("name", ALL_FILTER_NAMES)
def test_custom_params_are_applied(name):
    cls = get_filter_class(name)
    default_instance = cls()
    if not default_instance.params:
        pytest.skip(f"{name} has no params to override")
    key = next(iter(default_instance.params))
    default_value = default_instance.params[key]
    if isinstance(default_value, (int, float)) and not isinstance(default_value, bool):
        custom_value = default_value * 2 if default_value else 1.0
        custom_instance = cls(**{key: custom_value})
        assert custom_instance.params[key] == custom_value


# -- metadata validation ----------------------------------------------------------

@pytest.mark.parametrize("name", ALL_FILTER_NAMES)
def test_metadata_is_well_formed(name):
    filt = get_filter_class(name)()
    meta = filt.metadata()
    assert meta.name == name
    assert meta.version
    assert isinstance(meta.default_params, dict)
    assert isinstance(meta.required_indicators, list)
    assert isinstance(meta.dependencies, list)
    assert meta.supported_timeframes
    assert meta.supported_pairs


# -- deterministic behaviour --------------------------------------------------------

@pytest.mark.parametrize("name", ALL_FILTER_NAMES)
def test_evaluate_is_deterministic(name, indicator_engine):
    filt = get_filter_class(name)()
    candles = make_candles(max(filt.min_history_required + 100, 400), seed=7)
    signal = make_signal(candles)
    indicators = _indicators_for(filt, candles, indicator_engine)

    r1 = filt.evaluate(candles, indicators, signal)
    r2 = filt.evaluate(candles, indicators, signal)
    assert r1.outcome == r2.outcome
    assert r1.score == r2.score
    assert r1.confidence_contribution == r2.confidence_contribution
    assert r1.reason == r2.reason


# -- explainability -----------------------------------------------------------------

@pytest.mark.parametrize("name", ALL_FILTER_NAMES)
def test_result_always_has_reason_and_explanation(name, indicator_engine):
    filt = get_filter_class(name)()
    candles = make_candles(max(filt.min_history_required + 100, 400), seed=3)
    signal = make_signal(candles)
    indicators = _indicators_for(filt, candles, indicator_engine)
    result = filt.evaluate(candles, indicators, signal)

    assert result.reason
    assert isinstance(result.explanation, list) and len(result.explanation) > 0
    assert filt.explain(result) == result.explanation
    assert result.outcome in (FilterOutcome.PASS, FilterOutcome.FAIL)
    assert 0.0 <= result.score <= 100.0


@pytest.mark.parametrize("name", ALL_FILTER_NAMES)
def test_result_to_dict_roundtrips(name, indicator_engine):
    filt = get_filter_class(name)()
    candles = make_candles(max(filt.min_history_required + 100, 400), seed=4)
    signal = make_signal(candles)
    indicators = _indicators_for(filt, candles, indicator_engine)
    result = filt.evaluate(candles, indicators, signal)
    d = result.to_dict()
    assert d["outcome"] == result.outcome.value
    assert d["filter_name"] == name
    assert isinstance(d["timestamp"], str)
