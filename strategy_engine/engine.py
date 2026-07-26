"""
StrategyEngine: the entry point the rest of the platform uses to get
signals. Given candles (from the Historical Data Engine), it looks up a
strategy by name, auto-computes whatever indicators that strategy
declares it needs (via the Indicator Engine), validates everything, and
returns a Signal. It has no knowledge of brokers, execution,
backtesting, or storage -- those consume its output, they don't
influence how it works.
"""

from __future__ import annotations

from typing import Any, Optional

import pandas as pd

from indicator_engine import IndicatorEngine

from .base import Strategy
from .models import Signal
from .registry import get_strategy_class, list_strategies
from .validation import StrategyInputError


class StrategyEngine:
    def __init__(self, indicator_engine: Optional[IndicatorEngine] = None):
        self.indicator_engine = indicator_engine or IndicatorEngine()

    # -- public API -----------------------------------------------------------

    def run(
        self,
        strategy_name: str,
        candles: pd.DataFrame,
        indicators: Optional[pd.DataFrame] = None,
        pair: Optional[str] = None,
        timeframe: Optional[str] = None,
        **strategy_params: Any,
    ) -> Signal:
        """Run a single strategy and return its Signal.

        If `indicators` isn't supplied, it's computed automatically from
        `candles` using the strategy's declared `required_indicators`.
        `pair`/`timeframe` are only used to key the Indicator Engine's
        cache; if omitted they're inferred from the candles themselves.
        """
        strategy = self._instantiate(strategy_name, strategy_params)

        if len(candles) < strategy.min_history_required:
            raise StrategyInputError(
                f"{strategy.name} needs at least {strategy.min_history_required} candles, "
                f"got {len(candles)}"
            )

        pair = pair or (str(candles["pair"].iloc[-1]) if "pair" in candles.columns and len(candles) else None)
        timeframe = timeframe or (
            str(candles["timeframe"].iloc[-1]) if "timeframe" in candles.columns and len(candles) else None
        )

        if indicators is None:
            indicators = self._compute_required_indicators(strategy, candles, pair, timeframe)

        strategy.validate_inputs(candles, indicators)
        return strategy.generate_signal(candles, indicators)

    def run_all(
        self,
        candles: pd.DataFrame,
        strategy_names: Optional[list[str]] = None,
        pair: Optional[str] = None,
        timeframe: Optional[str] = None,
        skip_on_error: bool = True,
    ) -> list[Signal]:
        """Run every registered strategy (or a specified subset) against
        the same candles and return all resulting Signals. Strategies
        whose requirements aren't met (e.g. insufficient history for
        their indicators) are skipped rather than aborting the whole
        batch, unless `skip_on_error=False`."""
        names = strategy_names or list_strategies()
        signals: list[Signal] = []
        for name in names:
            try:
                signals.append(self.run(name, candles, pair=pair, timeframe=timeframe))
            except StrategyInputError:
                if skip_on_error:
                    continue
                raise
        return signals

    # -- internals ------------------------------------------------------------

    @staticmethod
    def _instantiate(strategy_name: str, params: dict[str, Any]) -> Strategy:
        cls = get_strategy_class(strategy_name)
        return cls(**params)

    def _compute_required_indicators(
        self, strategy: Strategy, candles: pd.DataFrame, pair: Optional[str], timeframe: Optional[str]
    ) -> pd.DataFrame:
        specs = strategy.required_indicators
        if not specs:
            return pd.DataFrame(index=candles.index)
        return self.indicator_engine.compute_many(candles, specs, pair=pair, timeframe=timeframe)
