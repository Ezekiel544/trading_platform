"""Volume-based indicators."""

from __future__ import annotations

import pandas as pd

from ..base import Indicator
from ..registry import register_indicator


@register_indicator
class VWAP(Indicator):
    name = "VWAP"
    category = "volume"
    description = "Volume-Weighted Average Price, optionally reset per session/day"
    default_params = {"reset": 0}  # 0 = anchored (never resets), 1 = reset daily
    required_columns = ("high", "low", "close", "volume")

    @property
    def output_columns(self) -> list[str]:
        return ["vwap"]

    @property
    def warmup_periods(self) -> int:
        return 1

    def _validate_params(self) -> None:
        if self.params["reset"] not in (0, 1):
            raise ValueError("VWAP: 'reset' must be 0 (anchored) or 1 (daily reset)")

    def _compute(self, df: pd.DataFrame) -> pd.DataFrame:
        typical_price = (df["high"] + df["low"] + df["close"]) / 3
        pv = typical_price * df["volume"]

        if self.params["reset"] == 1 and "timestamp" in df.columns:
            day = pd.to_datetime(df["timestamp"]).dt.date
            cum_pv = pv.groupby(day).cumsum()
            cum_vol = df["volume"].groupby(day).cumsum()
        else:
            cum_pv = pv.cumsum()
            cum_vol = df["volume"].cumsum()

        vwap = cum_pv / cum_vol
        return pd.DataFrame({self.output_columns[0]: vwap})
