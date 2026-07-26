"""
Walk-forward testing: splits the historical dataset into successive
train -> validate -> forward-test windows (rather than one continuous
in-sample backtest) and runs the same strategy/filter configuration on
each, so you can see whether performance holds up out-of-sample instead
of just fitting noise in a single dataset.

This module doesn't fit/tune parameters itself (that's
`optimization.py`'s job) -- it runs the SAME configuration across
rolling windows and reports whether win rate is stable or degrades on
data the strategy hasn't "seen" (in the sense of being tuned to).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import pandas as pd

from .engine import BacktestEngine, BacktestResult
from .metrics import compute_metrics, PerformanceMetrics


@dataclass
class WalkForwardWindow:
    label: str
    start_index: int
    end_index: int
    result: BacktestResult
    metrics: PerformanceMetrics


@dataclass
class WalkForwardReport:
    windows: list[WalkForwardWindow]

    def summary(self) -> pd.DataFrame:
        return pd.DataFrame([
            {"label": w.label, "start": w.start_index, "end": w.end_index,
             "trades": w.metrics.total_trades, "win_rate": w.metrics.win_rate}
            for w in self.windows
        ])

    def is_stable(self, max_win_rate_drop: float = 0.10) -> bool:
        """Simple generalization check: does win rate on the
        forward-test window(s) hold up within `max_win_rate_drop` of
        the train window(s)? A strategy that looks great in-sample but
        collapses out-of-sample is overfit."""
        train = [w for w in self.windows if w.label == "train"]
        forward = [w for w in self.windows if w.label == "forward_test"]
        if not train or not forward:
            return True
        train_wr = sum(w.metrics.win_rate * w.metrics.total_trades for w in train) / max(
            sum(w.metrics.total_trades for w in train), 1
        )
        forward_wr = sum(w.metrics.win_rate * w.metrics.total_trades for w in forward) / max(
            sum(w.metrics.total_trades for w in forward), 1
        )
        return (train_wr - forward_wr) <= max_win_rate_drop


class WalkForwardRunner:
    def __init__(self, backtest_engine: Optional[BacktestEngine] = None):
        self.engine = backtest_engine or BacktestEngine()

    def run(
        self,
        candles: pd.DataFrame,
        strategy_name: str,
        train_frac: float = 0.5,
        validate_frac: float = 0.25,
        strategy_params: Optional[dict[str, Any]] = None,
        filter_names: Optional[list[str]] = None,
        filter_params: Optional[dict[str, dict]] = None,
        expiry_candles: int = 5,
        **run_kwargs,
    ) -> WalkForwardReport:
        """Splits `candles` into three contiguous, chronologically
        ordered windows: train (first `train_frac`), validate (next
        `validate_frac`), forward_test (the remainder). Runs the exact
        same strategy/filter configuration independently on each --
        each window gets its own full history for indicator warmup, so
        no window ever sees another window's candles during signal
        generation."""
        n = len(candles)
        train_end = int(n * train_frac)
        validate_end = train_end + int(n * validate_frac)

        splits = [
            ("train", 0, train_end),
            ("validate", train_end, validate_end),
            ("forward_test", validate_end, n),
        ]

        windows = []
        for label, start, end in splits:
            if end - start < 2:
                continue
            segment = candles.iloc[start:end].reset_index(drop=True)
            result = self.engine.run(
                segment, strategy_name, strategy_params=strategy_params,
                filter_names=filter_names, filter_params=filter_params,
                expiry_candles=expiry_candles, record_to_db=False, **run_kwargs,
            )
            all_stats = result.filter_analytics.all_stats()
            rejection_counts = all_stats.set_index("filter_name")["rejected"].to_dict() if not all_stats.empty else {}
            metrics = compute_metrics(result.trades_dataframe, result.accepted_signals, result.rejected_signals, rejection_counts)
            windows.append(WalkForwardWindow(label=label, start_index=start, end_index=end, result=result, metrics=metrics))

        return WalkForwardReport(windows=windows)
