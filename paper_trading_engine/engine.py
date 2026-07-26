"""
PaperTradingEngine: the orchestrator. Reuses the Indicator Engine,
Strategy Engine, and Filter Engine completely unchanged -- the only
thing this module adds is (a) a live candle source instead of a fixed
historical DataFrame, and (b) the Virtual Trade Manager's
entry-waits-for-next-candle / expiry-counts-down-per-candle bookkeeping,
which a one-shot backtest doesn't need because it already has every
future candle in hand.

Each registered pair keeps fully independent candle history and virtual
trades (per the spec's multi-pair requirement); the Indicator/Strategy/
Filter Engines are shared instances across pairs purely as a compute
optimization -- they already key every computation by (pair, timeframe),
so sharing them causes no cross-contamination between pairs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import pandas as pd

from indicator_engine import IndicatorEngine
from strategy_engine import StrategyEngine, SignalDirection, get_strategy_class
from strategy_engine.validation import StrategyInputError
from filter_engine import FilterPipeline
from backtesting_engine.engine import _DESCRIPTIVE_INDICATORS, _TRENDING_ADX_THRESHOLD

from .candle_stream import LiveCandleSource
from .virtual_trade_manager import VirtualTradeManager
from .models import OpenVirtualTrade
from .alerts import AlertManager


@dataclass
class TickResult:
    pair: str
    new_candle_timestamp: Any
    entered: list[OpenVirtualTrade] = field(default_factory=list)
    closed: list = field(default_factory=list)
    new_trades: list[OpenVirtualTrade] = field(default_factory=list)


@dataclass
class _PairState:
    pair: str
    timeframe: str
    source: LiveCandleSource
    candles: pd.DataFrame
    trade_manager: VirtualTradeManager


class PaperTradingEngine:
    def __init__(
        self,
        strategy_configs: list[dict[str, Any]],
        filter_names: Optional[list[str]] = None,
        filter_params: Optional[dict[str, dict]] = None,
        expiry_candles: int = 5,
        allow_overlapping_trades: bool = False,
        streak_alert_threshold: int = 3,
        indicator_engine: Optional[IndicatorEngine] = None,
        alert_manager: Optional[AlertManager] = None,
    ):
        """`strategy_configs`: [{"strategy_name": "MACD_CROSS", "strategy_params": {...}}, ...]"""
        self.strategy_configs = strategy_configs
        self.expiry_candles = expiry_candles
        self.allow_overlapping_trades = allow_overlapping_trades
        self.streak_alert_threshold = streak_alert_threshold

        self.indicator_engine = indicator_engine or IndicatorEngine()
        self.strategy_engine = StrategyEngine(indicator_engine=self.indicator_engine)
        self.filter_pipeline = FilterPipeline(
            filter_names=filter_names, filter_params=filter_params, indicator_engine=self.indicator_engine,
        )
        self.alert_manager = alert_manager or AlertManager()

        self.pairs: dict[str, _PairState] = {}
        self._streak_state: dict[tuple[str, str], tuple[str, int]] = {}  # (strategy, pair) -> (last_outcome, count)

    def register_pair(self, pair: str, timeframe: str, source: LiveCandleSource, seed_candles: Optional[pd.DataFrame] = None) -> None:
        """`seed_candles`: recent historical candles (e.g. from the
        Historical Data Engine) so indicators/strategies have warmup
        history from tick one instead of needing to accumulate it live
        for the first `min_history_required` candles."""
        history = seed_candles.reset_index(drop=True) if seed_candles is not None else pd.DataFrame(
            columns=["timestamp", "open", "high", "low", "close", "volume", "pair", "timeframe"]
        )
        self.pairs[pair] = _PairState(
            pair=pair, timeframe=timeframe, source=source, candles=history,
            trade_manager=VirtualTradeManager(allow_overlapping_trades=self.allow_overlapping_trades),
        )

    def tick(self, pair: str) -> Optional[TickResult]:
        """Polls the pair's live source once. Returns None if no new
        candle was ready; otherwise processes it fully (expiry checks,
        entries, new signal generation) and returns a TickResult."""
        state = self.pairs[pair]
        candle = state.source.poll()
        if candle is None:
            return None

        state.candles = pd.concat([state.candles, pd.DataFrame([candle.to_dict()])], ignore_index=True)

        entered, closed = state.trade_manager.process_new_candle(pair, candle)
        for record in closed:
            self._on_trade_closed(record)

        new_trades = self._generate_signals(state)

        return TickResult(pair=pair, new_candle_timestamp=candle["timestamp"], entered=entered, closed=closed, new_trades=new_trades)

    def run_until_exhausted(self, pair: str, max_ticks: Optional[int] = None) -> list[TickResult]:
        results = []
        while max_ticks is None or len(results) < max_ticks:
            result = self.tick(pair)
            if result is None:
                break
            results.append(result)
        return results

    # -- internals ------------------------------------------------------------

    def _generate_signals(self, state: _PairState) -> list[OpenVirtualTrade]:
        opened = []
        for cfg in self.strategy_configs:
            name, params = cfg["strategy_name"], cfg.get("strategy_params", {})
            try:
                signal = self.strategy_engine.run(name, state.candles, pair=state.pair, timeframe=state.timeframe, **params)
            except StrategyInputError:
                continue  # not enough history yet for this strategy

            if signal.direction == SignalDirection.NO_SIGNAL:
                continue

            pipeline_result = self.filter_pipeline.run(state.candles, signal, pair=state.pair, timeframe=state.timeframe)
            if not pipeline_result.accepted:
                continue

            descriptive = self.indicator_engine.compute_many(state.candles, _DESCRIPTIVE_INDICATORS, pair=state.pair, timeframe=state.timeframe)
            atr_val = float(descriptive["atr_14"].iloc[-1])
            adx_val = float(descriptive["adx_14"].iloc[-1])
            market_state = "TRENDING" if adx_val > _TRENDING_ADX_THRESHOLD else "RANGING"

            trade = state.trade_manager.open_trade(signal, pipeline_result, self.expiry_candles, market_state, atr_val, adx_val)
            if trade is None:
                continue  # a trade for this (strategy, pair) is already open -- non-overlap default

            specs = get_strategy_class(name)(**params).required_indicators
            if specs:
                snapshot = self.indicator_engine.compute_many(state.candles, specs, pair=state.pair, timeframe=state.timeframe)
                trade.indicators_at_entry = {c: float(snapshot[c].iloc[-1]) for c in snapshot.columns}

            self.alert_manager.new_trade_opened(name, state.pair, signal.direction.value, pipeline_result.final_signal.confidence)
            opened.append(trade)
        return opened

    def _on_trade_closed(self, record) -> None:
        self.alert_manager.trade_closed(record.strategy_name, record.pair, record.outcome.value)
        self._update_streak_and_maybe_alert(record)

    def _update_streak_and_maybe_alert(self, record) -> None:
        if record.outcome.value == "TIE":
            self._streak_state.pop((record.strategy_name, record.pair), None)
            return
        key = (record.strategy_name, record.pair)
        last_outcome, count = self._streak_state.get(key, (None, 0))
        count = count + 1 if record.outcome.value == last_outcome else 1
        self._streak_state[key] = (record.outcome.value, count)

        if count >= self.streak_alert_threshold:
            if record.outcome.value == "WIN":
                self.alert_manager.winning_streak(record.strategy_name, record.pair, count)
            else:
                self.alert_manager.losing_streak(record.strategy_name, record.pair, count)

    # -- aggregation across pairs -----------------------------------------------

    def all_closed_trades_dataframe(self) -> pd.DataFrame:
        frames = [state.trade_manager.trades_dataframe() for state in self.pairs.values()]
        frames = [f for f in frames if not f.empty]
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    def open_trade_count(self) -> int:
        return sum(len(state.trade_manager.open_trades) for state in self.pairs.values())
