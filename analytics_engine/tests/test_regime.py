"""Tests for MarketRegimeDetector classification rules and no-look-ahead
trade annotation."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analytics_engine.regime import MarketRegimeDetector, RegimeFeatures
from analytics_engine.models import MarketRegime

from .helpers import make_candles


import pandas as pd


def test_high_adx_classifies_trending():
    detector = MarketRegimeDetector()
    features = RegimeFeatures(adx=45.0, atr_ratio=1.0, bb_bandwidth=0.02, recent_breakout=False)
    assert detector.classify(features) == MarketRegime.TRENDING


def test_breakout_takes_priority_over_volatility_when_not_trending():
    detector = MarketRegimeDetector()
    features = RegimeFeatures(adx=10.0, atr_ratio=1.5, bb_bandwidth=0.02, recent_breakout=True)
    assert detector.classify(features) == MarketRegime.BREAKOUT


def test_high_volatility_classification():
    detector = MarketRegimeDetector()
    features = RegimeFeatures(adx=10.0, atr_ratio=1.5, bb_bandwidth=0.02, recent_breakout=False)
    assert detector.classify(features) == MarketRegime.HIGH_VOLATILITY


def test_low_volatility_classification():
    detector = MarketRegimeDetector()
    features = RegimeFeatures(adx=20.0, atr_ratio=0.5, bb_bandwidth=0.02, recent_breakout=False)
    assert detector.classify(features) == MarketRegime.LOW_VOLATILITY


def test_consolidation_classification():
    detector = MarketRegimeDetector()
    features = RegimeFeatures(adx=20.0, atr_ratio=1.0, bb_bandwidth=0.005, recent_breakout=False)
    assert detector.classify(features) == MarketRegime.CONSOLIDATION


def test_choppy_classification():
    detector = MarketRegimeDetector()
    features = RegimeFeatures(adx=8.0, atr_ratio=1.0, bb_bandwidth=0.02, recent_breakout=False)
    assert detector.classify(features) == MarketRegime.CHOPPY


def test_default_falls_back_to_ranging():
    detector = MarketRegimeDetector()
    features = RegimeFeatures(adx=20.0, atr_ratio=1.0, bb_bandwidth=0.02, recent_breakout=False)
    assert detector.classify(features) == MarketRegime.RANGING


def test_detect_raises_on_insufficient_history():
    detector = MarketRegimeDetector()
    candles = make_candles(10)
    with pytest.raises(ValueError):
        detector.detect(candles)


def test_annotate_trades_only_uses_candles_up_to_signal_time():
    """No-look-ahead check: annotating a trade whose signal falls near
    the start of the dataset must not crash or silently use later
    data -- it should either classify using only the available prefix
    or return None if there isn't enough history yet."""
    candles = make_candles(400, seed=2, trend=0.00002)
    trades_df = pd.DataFrame({
        "signal_timestamp": [candles["timestamp"].iloc[50], candles["timestamp"].iloc[300]],
    })
    detector = MarketRegimeDetector()
    annotated = detector.annotate_trades(trades_df, candles)
    assert "market_regime" in annotated.columns
    # too little history at index 50 (< _MIN_HISTORY=100) -> missing
    assert pd.isna(annotated["market_regime"].iloc[0])
    # plenty of history at index 300 -> a real regime classification
    assert annotated["market_regime"].iloc[1] in {r.value for r in MarketRegime}
