"""
Unit tests for every built-in indicator: shape/contract checks, known
mathematical properties, and edge-case handling (bad params, insufficient
history). Correctness is checked via invariants (bounds, ordering,
relative-to-price relationships) rather than hard-coded reference
values, since these are standard, well-known formulas.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from indicator_engine import (
    get_indicator_class,
    list_indicators,
    IndicatorInputError,
)
from indicator_engine.indicators.trend import (
    SMA, EMA, ADX, DonchianChannel, Ichimoku, SuperTrend, ParabolicSAR,
)
from indicator_engine.indicators.momentum import RSI, MACD, CCI, Momentum
from indicator_engine.indicators.volatility import ATR, BollingerBands
from indicator_engine.indicators.volume import VWAP

from .helpers import make_ohlcv


# -- registry ---------------------------------------------------------------

def test_all_expected_indicators_registered():
    expected = {
        "SMA", "EMA", "RSI", "MACD", "ATR", "BOLLINGER", "ADX", "CCI",
        "MOMENTUM", "VWAP", "ICHIMOKU", "SUPERTREND", "DONCHIAN", "PSAR",
    }
    assert expected.issubset(set(list_indicators()))


def test_get_indicator_class_case_insensitive():
    assert get_indicator_class("rsi") is RSI
    assert get_indicator_class("RSI") is RSI


def test_unknown_indicator_raises():
    with pytest.raises(KeyError):
        get_indicator_class("NOT_A_REAL_INDICATOR")


# -- shared contract checks --------------------------------------------------

ALL_INDICATOR_CLASSES = [SMA, EMA, RSI, MACD, ATR, BollingerBands, ADX, CCI,
                          Momentum, VWAP, Ichimoku, SuperTrend, ParabolicSAR, DonchianChannel]


@pytest.mark.parametrize("cls", ALL_INDICATOR_CLASSES)
def test_output_shape_matches_input(cls):
    df = make_ohlcv(400)
    indicator = cls()
    result = indicator.compute(df)
    assert len(result) == len(df)
    assert list(result.columns) == indicator.output_columns
    assert list(result.index) == list(df.index)


@pytest.mark.parametrize("cls", ALL_INDICATOR_CLASSES)
def test_rejects_insufficient_history(cls):
    indicator = cls()
    if indicator.warmup_periods <= 3:
        pytest.skip(f"{cls.name} genuinely only needs {indicator.warmup_periods} candle(s)")
    df = make_ohlcv(3)  # far too little history for any of these
    with pytest.raises(IndicatorInputError):
        indicator.compute(df)


@pytest.mark.parametrize("cls", ALL_INDICATOR_CLASSES)
def test_rejects_missing_columns(cls):
    df = make_ohlcv(200).drop(columns=["high"])
    indicator = cls()
    if "high" in indicator.required_columns:
        with pytest.raises(IndicatorInputError):
            indicator.compute(df)


@pytest.mark.parametrize("cls", ALL_INDICATOR_CLASSES)
def test_rejects_unknown_param(cls):
    with pytest.raises(ValueError):
        cls(totally_made_up_param=123)


@pytest.mark.parametrize("cls", ALL_INDICATOR_CLASSES)
def test_metadata_is_well_formed(cls):
    meta = cls().metadata()
    assert meta.name == cls.name
    assert meta.category in {"trend", "momentum", "volatility", "volume"}
    assert isinstance(meta.output_columns, list) and meta.output_columns
    assert meta.warmup_periods > 0


# -- indicator-specific correctness -----------------------------------------

def test_sma_of_constant_series_equals_the_constant():
    df = make_ohlcv(100)
    df["close"] = 42.0
    result = SMA(period=10).compute(df)
    assert np.allclose(result.iloc[20:]["sma_10"], 42.0)


def test_ema_reacts_faster_than_sma_to_a_shock():
    df = make_ohlcv(200)
    df.loc[150:, "close"] = df.loc[150:, "close"] + 50  # shock upward
    sma = SMA(period=20).compute(df)["sma_20"]
    ema = EMA(period=20).compute(df)["ema_20"]
    # a few bars after the shock, EMA should have moved further toward
    # the new level than SMA (it weights recent bars more heavily)
    post_shock_close = df["close"].iloc[155]
    assert abs(ema.iloc[155] - post_shock_close) < abs(sma.iloc[155] - post_shock_close)


def test_rsi_bounded_0_100():
    df = make_ohlcv(300)
    rsi = RSI(period=14).compute(df)["rsi_14"].dropna()
    assert (rsi >= 0).all() and (rsi <= 100).all()


def test_rsi_monotonic_uptrend_is_high():
    df = make_ohlcv(100)
    df["close"] = np.linspace(100, 200, 100)  # strictly increasing
    rsi = RSI(period=14).compute(df)["rsi_14"]
    assert rsi.iloc[-1] > 90  # pure uptrend -> RSI near 100


def test_macd_fast_must_be_less_than_slow():
    with pytest.raises(ValueError):
        MACD(fast_period=26, slow_period=12)


def test_macd_histogram_equals_line_minus_signal():
    df = make_ohlcv(300)
    result = MACD().compute(df)
    diff = result["macd_line"] - result["macd_signal"]
    assert np.allclose(diff, result["macd_histogram"], equal_nan=True)


def test_atr_is_non_negative():
    df = make_ohlcv(300)
    atr = ATR(period=14).compute(df)["atr_14"].dropna()
    assert (atr >= 0).all()


def test_bollinger_band_ordering():
    df = make_ohlcv(300)
    result = BollingerBands(period=20, std_mult=2).compute(df).dropna()
    assert (result["bb_upper_20"] >= result["bb_middle_20"]).all()
    assert (result["bb_middle_20"] >= result["bb_lower_20"]).all()


def test_bollinger_rejects_non_positive_std_mult():
    with pytest.raises(ValueError):
        BollingerBands(std_mult=0)


def test_adx_bounded_0_100():
    df = make_ohlcv(300)
    adx = ADX(period=14).compute(df)["adx_14"].dropna()
    assert (adx >= 0).all() and (adx <= 100).all()


def test_donchian_upper_gte_lower():
    df = make_ohlcv(200)
    result = DonchianChannel(period=20).compute(df).dropna()
    assert (result["donchian_upper_20"] >= result["donchian_lower_20"]).all()


def test_momentum_zero_for_flat_price():
    df = make_ohlcv(100)
    df["close"] = 50.0
    result = Momentum(period=10).compute(df)["momentum_10"].dropna()
    assert np.allclose(result, 0.0)


def test_vwap_between_low_and_high_extremes():
    df = make_ohlcv(200)
    vwap = VWAP().compute(df)["vwap"]
    # cumulative VWAP must stay within the overall observed price range
    assert vwap.iloc[-1] <= df["high"].max()
    assert vwap.iloc[-1] >= df["low"].min()


def test_vwap_requires_volume_column():
    df = make_ohlcv(200).drop(columns=["volume"])
    with pytest.raises(IndicatorInputError):
        VWAP().compute(df)


def test_supertrend_direction_is_plus_or_minus_one():
    df = make_ohlcv(300)
    direction = SuperTrend().compute(df)["supertrend_direction"]
    assert set(direction.unique()).issubset({1, -1})


def test_psar_step_must_not_exceed_max_step():
    with pytest.raises(ValueError):
        ParabolicSAR(step=0.5, max_step=0.2)


def test_ichimoku_chikou_is_close_shifted_backward():
    df = make_ohlcv(300)
    result = Ichimoku(displacement=26).compute(df)
    # chikou[i] should equal close[i + displacement] where that exists
    shifted_close = df["close"].shift(-26)
    valid = shifted_close.notna()
    assert np.allclose(
        result["ichimoku_chikou"][valid], shifted_close[valid]
    )
