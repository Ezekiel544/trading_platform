"""Volatility indicators."""

from __future__ import annotations

import pandas as pd

from ..base import Indicator
from ..registry import register_indicator


@register_indicator
class ATR(Indicator):
    name = "ATR"
    category = "volatility"
    description = "Average True Range (Wilder's smoothing)"
    default_params = {"period": 14}
    required_columns = ("high", "low", "close")

    @property
    def output_columns(self) -> list[str]:
        return [f"atr_{self.params['period']}"]

    @property
    def warmup_periods(self) -> int:
        return int(self.params["period"]) * 5

    def _compute(self, df: pd.DataFrame) -> pd.DataFrame:
        p = int(self.params["period"])
        high, low, close = df["high"], df["low"], df["close"]
        prev_close = close.shift(1)

        tr = pd.concat(
            [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
            axis=1,
        ).max(axis=1)
        atr = tr.ewm(alpha=1 / p, adjust=False).mean()
        return pd.DataFrame({self.output_columns[0]: atr})


@register_indicator
class BollingerBands(Indicator):
    name = "BOLLINGER"
    category = "volatility"
    description = "Bollinger Bands (SMA +/- N standard deviations)"
    default_params = {"period": 20, "std_mult": 2}
    required_columns = ("close",)

    @property
    def output_columns(self) -> list[str]:
        p = self.params["period"]
        return [f"bb_upper_{p}", f"bb_middle_{p}", f"bb_lower_{p}", f"bb_bandwidth_{p}"]

    @property
    def warmup_periods(self) -> int:
        return int(self.params["period"])

    def _validate_params(self) -> None:
        super()._validate_params()
        if self.params["std_mult"] <= 0:
            raise ValueError("BOLLINGER: 'std_mult' must be positive")

    def _compute(self, df: pd.DataFrame) -> pd.DataFrame:
        p = int(self.params["period"])
        mult = float(self.params["std_mult"])

        middle = df["close"].rolling(window=p, min_periods=p).mean()
        std = df["close"].rolling(window=p, min_periods=p).std(ddof=0)
        upper = middle + mult * std
        lower = middle - mult * std
        bandwidth = (upper - lower) / middle

        cols = self.output_columns
        return pd.DataFrame(
            {cols[0]: upper, cols[1]: middle, cols[2]: lower, cols[3]: bandwidth}
        )
