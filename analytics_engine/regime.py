"""
Market Regime Detection: a rule-based classifier (NOT machine-learned)
over a small set of already-existing indicators -- ADX for trend
strength, ATR relative to its own recent average for volatility regime,
Bollinger bandwidth for consolidation, and a recent Donchian breakout
check. Documented explicitly as a heuristic ruleset, not a discovered
regime model -- swapping in a learned classifier later doesn't change
where regimes get attached to trades (`annotate_trades`).

Respects the same no-look-ahead discipline as the Backtesting Engine:
`annotate_trades` only ever computes regime from candles up to (and
including) each trade's own signal candle.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from indicator_engine import IndicatorEngine

from .models import MarketRegime

_REGIME_INDICATORS = [
    {"indicator": "ADX", "period": 14},
    {"indicator": "ATR", "period": 14},
    {"indicator": "BOLLINGER", "period": 20, "std_mult": 2},
    {"indicator": "DONCHIAN", "period": 20},
]

_MIN_HISTORY = 100


@dataclass
class RegimeFeatures:
    adx: float
    atr_ratio: float  # current ATR vs its own trailing average
    bb_bandwidth: float
    recent_breakout: bool


class MarketRegimeDetector:
    def __init__(
        self,
        indicator_engine: "IndicatorEngine | None" = None,
        adx_trend_threshold: float = 30.0,
        adx_choppy_threshold: float = 15.0,
        atr_high_ratio: float = 1.3,
        atr_low_ratio: float = 0.7,
        bandwidth_consolidation_threshold: float = 0.015,
        atr_lookback: int = 50,
    ):
        self.indicator_engine = indicator_engine or IndicatorEngine()
        self.adx_trend_threshold = adx_trend_threshold
        self.adx_choppy_threshold = adx_choppy_threshold
        self.atr_high_ratio = atr_high_ratio
        self.atr_low_ratio = atr_low_ratio
        self.bandwidth_consolidation_threshold = bandwidth_consolidation_threshold
        self.atr_lookback = atr_lookback

    def compute_features(self, candles: pd.DataFrame, pair: str = None, timeframe: str = None) -> RegimeFeatures:
        if len(candles) < _MIN_HISTORY:
            raise ValueError(f"need at least {_MIN_HISTORY} candles to detect regime, got {len(candles)}")

        indicators = self.indicator_engine.compute_many(candles, _REGIME_INDICATORS, pair=pair, timeframe=timeframe)

        adx = float(indicators["adx_14"].iloc[-1])
        atr_series = indicators["atr_14"].iloc[-self.atr_lookback:]
        current_atr = atr_series.iloc[-1]
        avg_atr = atr_series.mean()
        atr_ratio = float(current_atr / avg_atr) if avg_atr else 1.0

        upper, middle, lower = indicators["bb_upper_20"].iloc[-1], indicators["bb_middle_20"].iloc[-1], indicators["bb_lower_20"].iloc[-1]
        bandwidth = float((upper - lower) / middle) if middle else 0.0

        donchian_upper_prior = indicators["donchian_upper_20"].iloc[-2]
        donchian_lower_prior = indicators["donchian_lower_20"].iloc[-2]
        latest_close = candles["close"].iloc[-1]
        recent_breakout = bool(latest_close > donchian_upper_prior or latest_close < donchian_lower_prior)

        return RegimeFeatures(adx=adx, atr_ratio=atr_ratio, bb_bandwidth=bandwidth, recent_breakout=recent_breakout)

    def classify(self, features: RegimeFeatures) -> MarketRegime:
        """Priority-ordered rules -- order matters, since a market can
        satisfy more than one condition at once (e.g. a strong trend
        during a volatility spike is classified TRENDING first, since
        that's the more actionable signal for strategy selection)."""
        if features.adx > self.adx_trend_threshold:
            return MarketRegime.TRENDING
        if features.recent_breakout:
            return MarketRegime.BREAKOUT
        if features.atr_ratio > self.atr_high_ratio:
            return MarketRegime.HIGH_VOLATILITY
        if features.atr_ratio < self.atr_low_ratio:
            return MarketRegime.LOW_VOLATILITY
        if features.bb_bandwidth < self.bandwidth_consolidation_threshold:
            return MarketRegime.CONSOLIDATION
        if features.adx < self.adx_choppy_threshold:
            return MarketRegime.CHOPPY
        return MarketRegime.RANGING

    def detect(self, candles: pd.DataFrame, pair: str = None, timeframe: str = None) -> MarketRegime:
        return self.classify(self.compute_features(candles, pair, timeframe))

    def annotate_trades(self, trades_df: pd.DataFrame, candles: pd.DataFrame, pair: str = None, timeframe: str = None) -> pd.DataFrame:
        """Adds a `market_regime` column to a copy of `trades_df`, one
        regime per trade, computed ONLY from candles up to (and
        including) that trade's signal_timestamp -- never later data."""
        candles = candles.reset_index(drop=True)
        ts_to_index = {ts: i for i, ts in enumerate(candles["timestamp"])}

        regimes = []
        for signal_ts in trades_df["signal_timestamp"]:
            idx = ts_to_index.get(pd.Timestamp(signal_ts))
            if idx is None or idx + 1 < _MIN_HISTORY:
                regimes.append(None)
                continue
            window = candles.iloc[: idx + 1]
            try:
                regimes.append(self.detect(window, pair, timeframe).value)
            except ValueError:
                regimes.append(None)

        out = trades_df.copy()
        out["market_regime"] = regimes
        return out
