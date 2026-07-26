"""Momentum / oscillator indicators."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from ..base import Indicator
from ..registry import register_indicator


def _rolling_mean_abs_deviation(values: np.ndarray, period: int) -> np.ndarray:
    """Vectorized rolling mean absolute deviation.

    A naive `rolling(period).apply(lambda w: (w - w.mean()).abs().mean())`
    calls a Python function once per window, which is roughly 1000x
    slower at millions of rows than doing the same computation with
    numpy's sliding_window_view (no per-window Python overhead)."""
    n = len(values)
    result = np.full(n, np.nan)
    if n < period:
        return result
    windows = sliding_window_view(values, window_shape=period)  # (n-period+1, period)
    means = windows.mean(axis=1, keepdims=True)
    mad = np.abs(windows - means).mean(axis=1)
    result[period - 1:] = mad
    return result


@register_indicator
class RSI(Indicator):
    name = "RSI"
    category = "momentum"
    description = "Relative Strength Index (Wilder's smoothing)"
    default_params = {"period": 14}
    required_columns = ("close",)

    @property
    def output_columns(self) -> list[str]:
        return [f"rsi_{self.params['period']}"]

    @property
    def warmup_periods(self) -> int:
        return int(self.params["period"]) * 5

    def _compute(self, df: pd.DataFrame) -> pd.DataFrame:
        p = int(self.params["period"])
        delta = df["close"].diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)

        avg_gain = gain.ewm(alpha=1 / p, adjust=False).mean()
        avg_loss = loss.ewm(alpha=1 / p, adjust=False).mean()

        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))
        rsi = rsi.where(avg_loss != 0, 100.0)  # no losses -> RSI = 100
        return pd.DataFrame({self.output_columns[0]: rsi})


@register_indicator
class MACD(Indicator):
    name = "MACD"
    category = "momentum"
    description = "Moving Average Convergence Divergence"
    default_params = {"fast_period": 12, "slow_period": 26, "signal_period": 9}
    required_columns = ("close",)

    @property
    def output_columns(self) -> list[str]:
        return ["macd_line", "macd_signal", "macd_histogram"]

    @property
    def warmup_periods(self) -> int:
        return int(self.params["slow_period"]) * 5

    def _validate_params(self) -> None:
        super()._validate_params()
        if self.params["fast_period"] >= self.params["slow_period"]:
            raise ValueError("MACD: 'fast_period' must be less than 'slow_period'")

    def _compute(self, df: pd.DataFrame) -> pd.DataFrame:
        fast = int(self.params["fast_period"])
        slow = int(self.params["slow_period"])
        signal = int(self.params["signal_period"])

        ema_fast = df["close"].ewm(span=fast, adjust=False).mean()
        ema_slow = df["close"].ewm(span=slow, adjust=False).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal, adjust=False).mean()
        histogram = macd_line - signal_line

        cols = self.output_columns
        return pd.DataFrame({cols[0]: macd_line, cols[1]: signal_line, cols[2]: histogram})


@register_indicator
class CCI(Indicator):
    name = "CCI"
    category = "momentum"
    description = "Commodity Channel Index"
    default_params = {"period": 20}
    required_columns = ("high", "low", "close")

    @property
    def output_columns(self) -> list[str]:
        return [f"cci_{self.params['period']}"]

    @property
    def warmup_periods(self) -> int:
        return int(self.params["period"])

    def _compute(self, df: pd.DataFrame) -> pd.DataFrame:
        p = int(self.params["period"])
        typical_price = (df["high"] + df["low"] + df["close"]) / 3
        sma_tp = typical_price.rolling(window=p, min_periods=p).mean()
        mean_dev = pd.Series(
            _rolling_mean_abs_deviation(typical_price.to_numpy(), p), index=df.index
        )
        cci = (typical_price - sma_tp) / (0.015 * mean_dev)
        return pd.DataFrame({self.output_columns[0]: cci})


@register_indicator
class Momentum(Indicator):
    name = "MOMENTUM"
    category = "momentum"
    description = "Rate of change: close vs. close N periods ago"
    default_params = {"period": 10}
    required_columns = ("close",)

    @property
    def output_columns(self) -> list[str]:
        return [f"momentum_{self.params['period']}"]

    @property
    def warmup_periods(self) -> int:
        return int(self.params["period"]) + 1

    def _compute(self, df: pd.DataFrame) -> pd.DataFrame:
        p = int(self.params["period"])
        out = df["close"] - df["close"].shift(p)
        return pd.DataFrame({self.output_columns[0]: out})
