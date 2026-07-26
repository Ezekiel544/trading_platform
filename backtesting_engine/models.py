"""
Core data models for the Backtesting Engine.

`TradeRecord` is the single most important artifact this module
produces -- every simulated trade, fully self-describing, so nothing
downstream (metrics, reports, filter/strategy feedback, the replay
dashboard) ever needs to re-derive context from raw candles again.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional
import uuid


class TradeOutcome(str, Enum):
    WIN = "WIN"
    LOSS = "LOSS"
    TIE = "TIE"  # exit price == entry price -- most binary-option brokers refund, some count as loss


@dataclass(frozen=True)
class TradeRecord:
    trade_id: str
    run_id: str

    strategy_name: str
    strategy_version: str
    filter_configuration: list[str]  # names of filters that ran in this pipeline

    pair: str
    timeframe: str

    signal_timestamp: datetime  # timestamp of the candle the signal was generated on
    entry_time: datetime
    entry_price: float
    expiry_candles: int
    exit_time: datetime
    exit_price: float
    direction: str  # "BUY" / "SELL"
    outcome: TradeOutcome

    confidence: float  # final, filter-adjusted confidence
    confidence_breakdown: list[dict]  # strategy's confidence components, as dicts
    filter_results: list[dict]  # every filter's FilterResult.to_dict(), in pipeline order

    indicators_at_entry: dict[str, float]
    market_session: str
    weekday: int
    hour: int
    market_state: str  # "TRENDING" / "RANGING" heuristic (see engine.py)
    volatility: float  # generic ATR(14) at entry, for cross-strategy comparability
    trend_strength: float  # generic ADX(14) at entry, for cross-strategy comparability

    params: dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def new_id() -> str:
        return str(uuid.uuid4())

    def pnl(self, payout_pct: float, stake: float = 1.0) -> float:
        """Profit/loss for this trade under a given broker payout
        percentage (e.g. 0.85 for 85% payout). TIE assumes a refund
        (net 0) -- the typical binary-option convention."""
        if self.outcome == TradeOutcome.WIN:
            return stake * payout_pct
        if self.outcome == TradeOutcome.LOSS:
            return -stake
        return 0.0

    def to_dict(self) -> dict:
        d = asdict(self)
        d["outcome"] = self.outcome.value
        d["signal_timestamp"] = self.signal_timestamp.isoformat()
        d["entry_time"] = self.entry_time.isoformat()
        d["exit_time"] = self.exit_time.isoformat()
        return d


@dataclass(frozen=True)
class RunMetadata:
    """Everything needed to reproduce a backtest run exactly."""

    run_id: str
    created_at: datetime
    strategy_name: str
    strategy_version: str
    strategy_params: dict[str, Any]
    filter_names: list[str]
    filter_params: dict[str, dict]
    dataset_description: str
    pair: str
    timeframe: str
    expiry_candles: int
    start_timestamp: datetime
    end_timestamp: datetime

    def to_dict(self) -> dict:
        d = asdict(self)
        d["created_at"] = self.created_at.isoformat()
        d["start_timestamp"] = self.start_timestamp.isoformat()
        d["end_timestamp"] = self.end_timestamp.isoformat()
        return d
