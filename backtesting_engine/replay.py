"""
Replay mode: turns completed trades back into a step-by-step "movie" --
signal generated -> trade opened -> trade resolved -- with enough
context at each step (candles around the trade, why the signal fired,
which filters passed/failed, indicators at entry) to debug a strategy
visually rather than only reading aggregate numbers.

`ReplayEngine.to_json()` is what the static HTML dashboard
(`dashboard/replay_dashboard.html`) consumes.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import pandas as pd

from .models import TradeRecord


@dataclass
class ReplayEvent:
    time: str
    label: str
    detail: str


@dataclass
class ReplayFrame:
    trade_id: str
    strategy_name: str
    pair: str
    timeframe: str
    direction: str
    outcome: str
    confidence: float
    reasons: list[str]
    filter_results: list[dict]
    indicators_at_entry: dict
    candles: list[dict]
    events: list[ReplayEvent] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "trade_id": self.trade_id, "strategy_name": self.strategy_name, "pair": self.pair,
            "timeframe": self.timeframe, "direction": self.direction, "outcome": self.outcome,
            "confidence": self.confidence, "reasons": self.reasons,
            "filter_results": self.filter_results, "indicators_at_entry": self.indicators_at_entry,
            "candles": self.candles,
            "events": [e.__dict__ for e in self.events],
        }


class ReplayEngine:
    def __init__(self, candles: pd.DataFrame, lookback: int = 20, lookahead_buffer: int = 3):
        self.candles = candles.reset_index(drop=True)
        self.lookback = lookback
        self.lookahead_buffer = lookahead_buffer

    def build_frame(self, trade: TradeRecord) -> ReplayFrame:
        ts_col = self.candles["timestamp"]
        signal_idx = ts_col[ts_col == trade.signal_timestamp].index
        if len(signal_idx) == 0:
            signal_idx = [(ts_col - trade.signal_timestamp).abs().idxmin()]
        idx = int(signal_idx[0])

        exit_ts_col = ts_col[ts_col == trade.exit_time].index
        exit_idx = int(exit_ts_col[0]) if len(exit_ts_col) else idx + trade.expiry_candles + 1

        start = max(0, idx - self.lookback)
        end = min(len(self.candles), exit_idx + self.lookahead_buffer + 1)
        window = self.candles.iloc[start:end]

        candle_dicts = [
            {
                "timestamp": row["timestamp"].isoformat(),
                "open": float(row["open"]), "high": float(row["high"]),
                "low": float(row["low"]), "close": float(row["close"]),
            }
            for _, row in window.iterrows()
        ]

        events = [
            ReplayEvent(
                time=trade.signal_timestamp.isoformat(), label=f"Signal: {trade.direction}",
                detail=f"{trade.strategy_name} v{trade.strategy_version}, confidence {trade.confidence:.0f}%",
            ),
            ReplayEvent(
                time=trade.entry_time.isoformat(), label="Trade Open",
                detail=f"Entry @ {trade.entry_price:.5f}",
            ),
            ReplayEvent(
                time=trade.exit_time.isoformat(), label=f"Trade {trade.outcome.value}",
                detail=f"Exit @ {trade.exit_price:.5f}",
            ),
        ]

        reasons = [c["reason"] for c in trade.confidence_breakdown if c.get("triggered") and c.get("points", 0) > 0]

        return ReplayFrame(
            trade_id=trade.trade_id, strategy_name=trade.strategy_name, pair=trade.pair,
            timeframe=trade.timeframe, direction=trade.direction, outcome=trade.outcome.value,
            confidence=trade.confidence, reasons=reasons, filter_results=trade.filter_results,
            indicators_at_entry=trade.indicators_at_entry, candles=candle_dicts, events=events,
        )

    def build_frames(self, trades: list[TradeRecord]) -> list[ReplayFrame]:
        return [self.build_frame(t) for t in sorted(trades, key=lambda t: t.signal_timestamp)]

    def to_json(self, trades: list[TradeRecord]) -> str:
        frames = self.build_frames(trades)
        return json.dumps([f.to_dict() for f in frames], indent=2)
