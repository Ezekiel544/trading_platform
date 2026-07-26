"""
Virtual Trade Manager: opens, tracks, and closes virtual trades. No
broker orders are ever placed -- this only ever writes to in-memory
Python objects and, on close, a `backtesting_engine.TradeRecord`.

Reuses `backtesting_engine.TradeSimulator.determine_outcome` for the
WIN/LOSS/TIE rule (the exact same logic the Backtesting Engine uses),
and the same entry-at-next-candle-open / exit-after-N-candles-close
convention, so paper-trading results are directly comparable to
backtest results -- not a parallel, subtly-different simulation.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Optional

import pandas as pd

from historical_data_engine.models import session_for_hour
from strategy_engine import Signal, SignalDirection
from filter_engine import PipelineResult
from backtesting_engine import TradeRecord, TradeSimulator

from .models import OpenVirtualTrade, VirtualTradeStatus


class VirtualTradeManager:
    def __init__(self, run_id: Optional[str] = None, allow_overlapping_trades: bool = False, simulator: Optional[TradeSimulator] = None):
        self.run_id = run_id or str(uuid.uuid4())
        self.allow_overlapping_trades = allow_overlapping_trades
        self.simulator = simulator or TradeSimulator()
        self.open_trades: dict[str, OpenVirtualTrade] = {}  # keyed by trade_id
        self.closed_trades: list[TradeRecord] = []

    def has_open_trade(self, strategy_name: str, pair: str) -> bool:
        return any(
            t.strategy_name == strategy_name and t.pair == pair
            for t in self.open_trades.values()
        )

    def open_trade(
        self,
        signal: Signal,
        pipeline_result: PipelineResult,
        expiry_candles: int,
        market_state: str,
        volatility: float,
        trend_strength: float,
    ) -> Optional[OpenVirtualTrade]:
        """Registers a newly accepted signal as PENDING_ENTRY. Refuses
        to open a second concurrent trade for the same (strategy, pair)
        unless `allow_overlapping_trades=True` -- same non-overlap
        default the Backtesting Engine uses."""
        if not self.allow_overlapping_trades and self.has_open_trade(signal.strategy_name, signal.pair):
            return None

        trade = OpenVirtualTrade(
            trade_id=str(uuid.uuid4()), strategy_name=signal.strategy_name,
            strategy_version=signal.strategy_version,
            filter_configuration=[r.filter_name for r in pipeline_result.filter_results],
            pair=signal.pair, timeframe=signal.timeframe, direction=signal.direction.value,
            signal_timestamp=signal.timestamp, confidence=pipeline_result.final_signal.confidence,
            confidence_breakdown=[c.to_dict() for c in signal.confidence_breakdown],
            filter_results=[r.to_dict() for r in pipeline_result.filter_results],
            indicators_at_entry={},  # filled in by the engine, which has the indicator values on hand
            expiry_candles=expiry_candles, params=dict(signal.params),
            market_state=market_state, volatility=volatility, trend_strength=trend_strength,
        )
        self.open_trades[trade.trade_id] = trade
        return trade

    def process_new_candle(self, pair: str, candle: pd.Series) -> tuple[list[OpenVirtualTrade], list[TradeRecord]]:
        """Called once per new candle for a given pair. Advances every
        open/pending trade on that pair: PENDING_ENTRY trades enter at
        this candle's open; OPEN trades count down toward expiry and
        close (at this candle's close) once expiry is reached. Returns
        (trades that just entered, trades that just closed)."""
        entered, closed = [], []

        for trade in list(self.open_trades.values()):
            if trade.pair != pair:
                continue

            if trade.status == VirtualTradeStatus.PENDING_ENTRY:
                trade.entry_time = candle["timestamp"]
                trade.entry_price = float(candle["open"])
                trade.candles_remaining = trade.expiry_candles
                trade.status = VirtualTradeStatus.OPEN
                trade.market_session = session_for_hour(candle["timestamp"].hour).value
                entered.append(trade)
                continue

            if trade.status == VirtualTradeStatus.OPEN:
                trade.candles_remaining -= 1
                if trade.candles_remaining <= 0:
                    closed_record = self._close_trade(trade, candle)
                    closed.append(closed_record)
                    del self.open_trades[trade.trade_id]

        return entered, closed

    def _close_trade(self, trade: OpenVirtualTrade, exit_candle: pd.Series) -> TradeRecord:
        exit_price = float(exit_candle["close"])
        direction = SignalDirection(trade.direction)
        outcome = self.simulator.determine_outcome(direction, trade.entry_price, exit_price)

        record = TradeRecord(
            trade_id=trade.trade_id, run_id=self.run_id,
            strategy_name=trade.strategy_name, strategy_version=trade.strategy_version,
            filter_configuration=trade.filter_configuration, pair=trade.pair, timeframe=trade.timeframe,
            signal_timestamp=trade.signal_timestamp, entry_time=trade.entry_time, entry_price=trade.entry_price,
            expiry_candles=trade.expiry_candles, exit_time=exit_candle["timestamp"], exit_price=exit_price,
            direction=trade.direction, outcome=outcome, confidence=trade.confidence,
            confidence_breakdown=trade.confidence_breakdown, filter_results=trade.filter_results,
            indicators_at_entry=trade.indicators_at_entry, market_session=trade.market_session,
            weekday=int(trade.entry_time.weekday()), hour=int(trade.entry_time.hour),
            market_state=trade.market_state or "UNKNOWN", volatility=trade.volatility or 0.0,
            trend_strength=trade.trend_strength or 0.0, params=trade.params,
        )
        self.closed_trades.append(record)
        return record

    def trades_dataframe(self) -> pd.DataFrame:
        if not self.closed_trades:
            return pd.DataFrame()
        df = pd.DataFrame([t.to_dict() for t in self.closed_trades])
        for col in ("signal_timestamp", "entry_time", "exit_time"):
            df[col] = pd.to_datetime(df[col])
        return df
