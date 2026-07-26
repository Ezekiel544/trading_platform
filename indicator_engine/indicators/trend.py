"""Trend-following indicators."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..base import Indicator
from ..registry import register_indicator


@register_indicator
class SMA(Indicator):
    name = "SMA"
    category = "trend"
    description = "Simple Moving Average"
    default_params = {"period": 20}
    required_columns = ("close",)

    @property
    def output_columns(self) -> list[str]:
        return [f"sma_{self.params['period']}"]

    @property
    def warmup_periods(self) -> int:
        return int(self.params["period"])

    def _compute(self, df: pd.DataFrame) -> pd.DataFrame:
        p = int(self.params["period"])
        out = df["close"].rolling(window=p, min_periods=p).mean()
        return pd.DataFrame({self.output_columns[0]: out})


@register_indicator
class EMA(Indicator):
    name = "EMA"
    category = "trend"
    description = "Exponential Moving Average"
    default_params = {"period": 20}
    required_columns = ("close",)

    @property
    def output_columns(self) -> list[str]:
        return [f"ema_{self.params['period']}"]

    def _compute(self, df: pd.DataFrame) -> pd.DataFrame:
        p = int(self.params["period"])
        out = df["close"].ewm(span=p, adjust=False).mean()
        return pd.DataFrame({self.output_columns[0]: out})


def _wilder_smooth(series: pd.Series, period: int) -> pd.Series:
    """Wilder's smoothing, equivalent to an EMA with alpha = 1/period."""
    return series.ewm(alpha=1 / period, adjust=False).mean()


@register_indicator
class ADX(Indicator):
    name = "ADX"
    category = "trend"
    description = "Average Directional Index (trend strength, 0-100)"
    default_params = {"period": 14}
    required_columns = ("high", "low", "close")

    @property
    def output_columns(self) -> list[str]:
        p = self.params["period"]
        return [f"adx_{p}", f"plus_di_{p}", f"minus_di_{p}"]

    @property
    def warmup_periods(self) -> int:
        return int(self.params["period"]) * 5

    def _compute(self, df: pd.DataFrame) -> pd.DataFrame:
        p = int(self.params["period"])
        high, low, close = df["high"], df["low"], df["close"]

        up_move = high.diff()
        down_move = -low.diff()

        plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
        minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)

        prev_close = close.shift(1)
        tr = pd.concat(
            [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
            axis=1,
        ).max(axis=1)

        atr = _wilder_smooth(tr, p)
        plus_di = 100 * _wilder_smooth(pd.Series(plus_dm, index=df.index), p) / atr
        minus_di = 100 * _wilder_smooth(pd.Series(minus_dm, index=df.index), p) / atr

        dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di)
        adx = _wilder_smooth(dx.fillna(0), p)

        cols = self.output_columns
        return pd.DataFrame({cols[0]: adx, cols[1]: plus_di, cols[2]: minus_di})


@register_indicator
class DonchianChannel(Indicator):
    name = "DONCHIAN"
    category = "trend"
    description = "Donchian Channel (highest high / lowest low over N periods)"
    default_params = {"period": 20}
    required_columns = ("high", "low")

    @property
    def output_columns(self) -> list[str]:
        p = self.params["period"]
        return [f"donchian_upper_{p}", f"donchian_lower_{p}", f"donchian_mid_{p}"]

    @property
    def warmup_periods(self) -> int:
        return int(self.params["period"])

    def _compute(self, df: pd.DataFrame) -> pd.DataFrame:
        p = int(self.params["period"])
        upper = df["high"].rolling(window=p, min_periods=p).max()
        lower = df["low"].rolling(window=p, min_periods=p).min()
        mid = (upper + lower) / 2
        cols = self.output_columns
        return pd.DataFrame({cols[0]: upper, cols[1]: lower, cols[2]: mid})


@register_indicator
class Ichimoku(Indicator):
    name = "ICHIMOKU"
    category = "trend"
    description = "Ichimoku Kinko Hyo"
    default_params = {
        "tenkan_period": 9,
        "kijun_period": 26,
        "senkou_b_period": 52,
        "displacement": 26,
    }
    required_columns = ("high", "low", "close")

    @property
    def output_columns(self) -> list[str]:
        return [
            "ichimoku_tenkan",
            "ichimoku_kijun",
            "ichimoku_senkou_a",
            "ichimoku_senkou_b",
            "ichimoku_chikou",
        ]

    @property
    def warmup_periods(self) -> int:
        return int(self.params["senkou_b_period"]) + int(self.params["displacement"])

    def _compute(self, df: pd.DataFrame) -> pd.DataFrame:
        high, low, close = df["high"], df["low"], df["close"]
        tenkan_p = int(self.params["tenkan_period"])
        kijun_p = int(self.params["kijun_period"])
        senkou_b_p = int(self.params["senkou_b_period"])
        disp = int(self.params["displacement"])

        tenkan = (
            high.rolling(tenkan_p, min_periods=tenkan_p).max()
            + low.rolling(tenkan_p, min_periods=tenkan_p).min()
        ) / 2
        kijun = (
            high.rolling(kijun_p, min_periods=kijun_p).max()
            + low.rolling(kijun_p, min_periods=kijun_p).min()
        ) / 2
        senkou_a = ((tenkan + kijun) / 2).shift(disp)
        senkou_b = (
            (
                high.rolling(senkou_b_p, min_periods=senkou_b_p).max()
                + low.rolling(senkou_b_p, min_periods=senkou_b_p).min()
            )
            / 2
        ).shift(disp)
        chikou = close.shift(-disp)

        cols = self.output_columns
        return pd.DataFrame(
            {
                cols[0]: tenkan,
                cols[1]: kijun,
                cols[2]: senkou_a,
                cols[3]: senkou_b,
                cols[4]: chikou,
            }
        )


@register_indicator
class SuperTrend(Indicator):
    name = "SUPERTREND"
    category = "trend"
    description = "SuperTrend (ATR-based trend-following overlay)"
    default_params = {"atr_period": 10, "multiplier": 3}
    required_columns = ("high", "low", "close")

    @property
    def output_columns(self) -> list[str]:
        return ["supertrend", "supertrend_direction"]

    @property
    def warmup_periods(self) -> int:
        return int(self.params["atr_period"]) * 5

    def _validate_params(self) -> None:
        super()._validate_params()
        if self.params["multiplier"] <= 0:
            raise ValueError("SUPERTREND: 'multiplier' must be positive")

    def _compute(self, df: pd.DataFrame) -> pd.DataFrame:
        period = int(self.params["atr_period"])
        mult = float(self.params["multiplier"])

        high, low, close = df["high"].to_numpy(), df["low"].to_numpy(), df["close"].to_numpy()
        prev_close = np.roll(close, 1)
        prev_close[0] = close[0]
        tr = np.maximum(high - low, np.maximum(np.abs(high - prev_close), np.abs(low - prev_close)))
        atr = pd.Series(tr).ewm(alpha=1 / period, adjust=False).mean().to_numpy()

        hl2 = (high + low) / 2
        basic_upper = hl2 + mult * atr
        basic_lower = hl2 - mult * atr

        n = len(df)
        final_upper = np.zeros(n)
        final_lower = np.zeros(n)
        trend = np.ones(n, dtype=int)  # 1 = up, -1 = down
        supertrend = np.zeros(n)

        final_upper[0] = basic_upper[0]
        final_lower[0] = basic_lower[0]
        supertrend[0] = basic_upper[0]

        # SuperTrend is inherently sequential (each bar depends on the
        # previous bar's band + trend state), so it's computed with an
        # explicit loop rather than vectorized -- this is standard for
        # this indicator.
        for i in range(1, n):
            final_upper[i] = (
                basic_upper[i]
                if basic_upper[i] < final_upper[i - 1] or close[i - 1] > final_upper[i - 1]
                else final_upper[i - 1]
            )
            final_lower[i] = (
                basic_lower[i]
                if basic_lower[i] > final_lower[i - 1] or close[i - 1] < final_lower[i - 1]
                else final_lower[i - 1]
            )

            if trend[i - 1] == 1:
                trend[i] = -1 if close[i] < final_lower[i] else 1
            else:
                trend[i] = 1 if close[i] > final_upper[i] else -1

            supertrend[i] = final_lower[i] if trend[i] == 1 else final_upper[i]

        cols = self.output_columns
        return pd.DataFrame({cols[0]: supertrend, cols[1]: trend}, index=df.index)


@register_indicator
class ParabolicSAR(Indicator):
    name = "PSAR"
    category = "trend"
    description = "Parabolic Stop-And-Reverse"
    default_params = {"step": 0.02, "max_step": 0.2}
    required_columns = ("high", "low")

    @property
    def output_columns(self) -> list[str]:
        return ["psar", "psar_trend"]

    @property
    def warmup_periods(self) -> int:
        return 30

    def _validate_params(self) -> None:
        # step/max_step are fractional, not period-like, so skip the
        # generic positive-integer check and do float-appropriate checks.
        if self.params["step"] <= 0 or self.params["max_step"] <= 0:
            raise ValueError("PSAR: 'step' and 'max_step' must be positive")
        if self.params["step"] > self.params["max_step"]:
            raise ValueError("PSAR: 'step' must not exceed 'max_step'")

    def _compute(self, df: pd.DataFrame) -> pd.DataFrame:
        step = float(self.params["step"])
        max_step = float(self.params["max_step"])
        high, low = df["high"].to_numpy(), df["low"].to_numpy()
        n = len(df)

        psar = np.zeros(n)
        trend = np.ones(n, dtype=int)  # 1 = up, -1 = down
        af = step
        ep = high[0]
        psar[0] = low[0]

        # Inherently sequential -- each point depends on the prior
        # extreme point (EP), acceleration factor (AF), and trend state.
        for i in range(1, n):
            prior_psar = psar[i - 1]
            if trend[i - 1] == 1:
                psar[i] = prior_psar + af * (ep - prior_psar)
                psar[i] = min(psar[i], low[i - 1], low[i - 2] if i >= 2 else low[i - 1])
                if low[i] < psar[i]:
                    trend[i] = -1
                    psar[i] = ep
                    ep = low[i]
                    af = step
                else:
                    trend[i] = 1
                    if high[i] > ep:
                        ep = high[i]
                        af = min(af + step, max_step)
            else:
                psar[i] = prior_psar + af * (ep - prior_psar)
                psar[i] = max(psar[i], high[i - 1], high[i - 2] if i >= 2 else high[i - 1])
                if high[i] > psar[i]:
                    trend[i] = 1
                    psar[i] = ep
                    ep = high[i]
                    af = step
                else:
                    trend[i] = -1
                    if low[i] < ep:
                        ep = low[i]
                        af = min(af + step, max_step)

        cols = self.output_columns
        return pd.DataFrame({cols[0]: psar, cols[1]: trend}, index=df.index)
