"""
BacktestEngine: replays historical candles in chronological order,
generating strategy signals and running them through the Filter Engine
exactly as live trading would -- one candle at a time, never seeing the
future.

THE LOOK-AHEAD GUARANTEE, explicitly:
At step `i`, the strategy and every filter only ever receive
`candles.iloc[:i+1]` -- a truncated view ending at the candle whose
CLOSE was the last thing "known" at that moment. This is enforced
structurally (by literally slicing the DataFrame before it's handed to
the Strategy/Filter Engines), not by convention -- even if a future
indicator or strategy is added that isn't purely causal (e.g.
Ichimoku's chikou span, which is intentionally shifted to reference
FUTURE closes and must never be used as a live decision input), it
still cannot see past `i` because the rows simply aren't there.

The Trade Simulator is the one place that legitimately looks at rows
beyond `i` -- to resolve what happens AFTER a trade already placed at
`i`, which is not a decision, just an outcome.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Optional

import pandas as pd

from historical_data_engine.models import session_for_hour
from indicator_engine import IndicatorEngine
from strategy_engine import StrategyEngine, SignalDirection, get_strategy_class
from strategy_engine.validation import StrategyInputError
from filter_engine import FilterPipeline, FilterAnalytics
from filter_engine.validation import FilterInputError

from .database import ResultsDatabase
from .models import RunMetadata, TradeRecord
from .simulator import TradeSimulator

_DESCRIPTIVE_INDICATORS = [{"indicator": "ATR", "period": 14}, {"indicator": "ADX", "period": 14}]
_TRENDING_ADX_THRESHOLD = 25.0


@dataclass
class BacktestResult:
    run_id: str
    run_metadata: RunMetadata
    trades: list[TradeRecord]
    accepted_signals: int
    rejected_signals: int
    filter_analytics: FilterAnalytics

    @property
    def trades_dataframe(self) -> pd.DataFrame:
        if not self.trades:
            return pd.DataFrame()
        df = pd.DataFrame([t.to_dict() for t in self.trades])
        for col in ("signal_timestamp", "entry_time", "exit_time"):
            df[col] = pd.to_datetime(df[col])
        return df


class BacktestEngine:
    def __init__(
        self,
        indicator_engine: Optional[IndicatorEngine] = None,
        database: Optional[ResultsDatabase] = None,
        simulator: Optional[TradeSimulator] = None,
    ):
        self.indicator_engine = indicator_engine or IndicatorEngine()
        self.database = database
        self.simulator = simulator or TradeSimulator()

    def run(
        self,
        candles: pd.DataFrame,
        strategy_name: str,
        strategy_params: Optional[dict[str, Any]] = None,
        filter_names: Optional[list[str]] = None,
        filter_params: Optional[dict[str, dict]] = None,
        expiry_candles: int = 5,
        allow_overlapping_trades: bool = False,
        dataset_description: str = "",
        record_to_db: bool = True,
        run_id: Optional[str] = None,
    ) -> BacktestResult:
        candles = candles.reset_index(drop=True)
        strategy_params = strategy_params or {}
        strategy_cls = get_strategy_class(strategy_name)
        strategy = strategy_cls(**strategy_params)

        strategy_engine = StrategyEngine(indicator_engine=self.indicator_engine)
        analytics = FilterAnalytics()
        filter_pipeline = FilterPipeline(
            filter_names=filter_names, filter_params=filter_params,
            indicator_engine=self.indicator_engine, analytics=analytics,
        )

        pair = str(candles["pair"].iloc[0])
        timeframe = str(candles["timeframe"].iloc[0])
        min_history = strategy.min_history_required

        run_id = run_id or str(uuid.uuid4())
        trades: list[TradeRecord] = []
        accepted_count = 0
        rejected_count = 0

        max_start_index = len(candles) - expiry_candles - 2
        i = min_history - 1

        while i <= max_start_index:
            window = candles.iloc[: i + 1]

            try:
                signal = strategy_engine.run(strategy_name, window, pair=pair, timeframe=timeframe, **strategy_params)
            except StrategyInputError:
                i += 1
                continue

            if signal.direction == SignalDirection.NO_SIGNAL:
                i += 1
                continue

            try:
                pipeline_result = filter_pipeline.run(window, signal, pair=pair, timeframe=timeframe)
            except FilterInputError:
                # A filter can legitimately need more warmup history than
                # the strategy itself does (e.g. a 260-candle-minimum
                # confluence filter paired with a 50-candle strategy) --
                # that's not a rejection, it's "not enough data for this
                # filter yet", so skip ahead exactly like the strategy's
                # own StrategyInputError case above, rather than crashing.
                i += 1
                continue

            if not pipeline_result.accepted:
                rejected_count += 1
                i += 1
                continue

            accepted_count += 1

            simulated = self.simulator.simulate(candles, signal_index=i, direction=signal.direction, expiry_candles=expiry_candles)
            if simulated is None:
                i += 1
                continue

            trade = self._build_trade_record(
                run_id=run_id, window=window, signal=signal, pipeline_result=pipeline_result,
                simulated=simulated, expiry_candles=expiry_candles, pair=pair, timeframe=timeframe,
                filter_names=[f.name for f in filter_pipeline.filters],
            )
            trades.append(trade)

            i = i + 1 if allow_overlapping_trades else i + 1 + expiry_candles

        run_metadata = RunMetadata(
            run_id=run_id, created_at=datetime.now(timezone.utc),
            strategy_name=strategy.name, strategy_version=strategy.version, strategy_params=dict(strategy.params),
            filter_names=[f.name for f in filter_pipeline.filters], filter_params=filter_params or {},
            dataset_description=dataset_description, pair=pair, timeframe=timeframe,
            expiry_candles=expiry_candles,
            start_timestamp=candles["timestamp"].iloc[0], end_timestamp=candles["timestamp"].iloc[-1],
        )

        if record_to_db and self.database is not None:
            self.database.save_run(run_metadata)
            self.database.save_trades(trades)

        return BacktestResult(
            run_id=run_id, run_metadata=run_metadata, trades=trades,
            accepted_signals=accepted_count, rejected_signals=rejected_count,
            filter_analytics=analytics,
        )

    def _build_trade_record(
        self, run_id, window, signal, pipeline_result, simulated, expiry_candles, pair, timeframe, filter_names,
    ) -> TradeRecord:
        latest = window.iloc[-1]
        ts = latest["timestamp"]

        descriptive = self.indicator_engine.compute_many(window, _DESCRIPTIVE_INDICATORS, pair=pair, timeframe=timeframe)
        atr_val = float(descriptive["atr_14"].iloc[-1])
        adx_val = float(descriptive["adx_14"].iloc[-1])
        market_state = "TRENDING" if adx_val > _TRENDING_ADX_THRESHOLD else "RANGING"

        strategy_indicator_specs = get_strategy_class(signal.strategy_name)(**signal.params).required_indicators
        if strategy_indicator_specs:
            strategy_indicators = self.indicator_engine.compute_many(window, strategy_indicator_specs, pair=pair, timeframe=timeframe)
            indicators_at_entry = {col: float(strategy_indicators[col].iloc[-1]) for col in strategy_indicators.columns}
        else:
            indicators_at_entry = {}

        return TradeRecord(
            trade_id=TradeRecord.new_id(), run_id=run_id,
            strategy_name=signal.strategy_name, strategy_version=signal.strategy_version,
            filter_configuration=filter_names,
            pair=pair, timeframe=timeframe,
            signal_timestamp=ts,
            entry_time=simulated.entry_time, entry_price=simulated.entry_price,
            expiry_candles=expiry_candles,
            exit_time=simulated.exit_time, exit_price=simulated.exit_price,
            direction=signal.direction.value, outcome=simulated.outcome,
            confidence=pipeline_result.final_signal.confidence,
            confidence_breakdown=[c.to_dict() for c in signal.confidence_breakdown],
            filter_results=[r.to_dict() for r in pipeline_result.filter_results],
            indicators_at_entry=indicators_at_entry,
            market_session=session_for_hour(ts.hour).value,
            weekday=int(ts.weekday()), hour=int(ts.hour),
            market_state=market_state, volatility=atr_val, trend_strength=adx_val,
            params=dict(signal.params),
        )