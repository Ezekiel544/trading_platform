"""
Trade Explorer: every trade fully inspectable, nothing hidden. A thin
query/inspection layer over trades data (typically from
ResultsDatabase.trades_dataframe) -- filter by strategy/pair/date/
outcome, and pull a complete, structured inspection record for any
single trade including its market regime if annotated.

The candle-by-candle "Backtest Explorer" (replay a whole run visually)
is backtesting_engine.replay.ReplayEngine + dashboard/replay_dashboard.html,
already built -- this module is the per-trade query/filter counterpart,
not a duplicate of it.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd


class TradeExplorer:
    def __init__(self, trades_df: pd.DataFrame):
        self.trades_df = trades_df.copy()
        if not self.trades_df.empty:
            self.trades_df["entry_time"] = pd.to_datetime(self.trades_df["entry_time"])

    def find(
        self,
        strategy_name: Optional[str] = None,
        pair: Optional[str] = None,
        outcome: Optional[str] = None,
        session: Optional[str] = None,
        market_regime: Optional[str] = None,
        start_date=None,
        end_date=None,
        min_confidence: Optional[float] = None,
    ) -> pd.DataFrame:
        df = self.trades_df
        if strategy_name is not None:
            df = df[df["strategy_name"] == strategy_name]
        if pair is not None:
            df = df[df["pair"] == pair]
        if outcome is not None:
            df = df[df["outcome"] == outcome]
        if session is not None:
            df = df[df["market_session"] == session]
        if market_regime is not None and "market_regime" in df.columns:
            df = df[df["market_regime"] == market_regime]
        if start_date is not None:
            df = df[df["entry_time"].dt.date >= start_date]
        if end_date is not None:
            df = df[df["entry_time"].dt.date <= end_date]
        if min_confidence is not None:
            df = df[df["confidence"] >= min_confidence]
        return df.reset_index(drop=True)

    def inspect(self, trade_id: str) -> dict:
        """Full inspection record for one trade -- everything the spec
        calls out, nothing hidden."""
        rows = self.trades_df[self.trades_df["trade_id"] == trade_id]
        if rows.empty:
            raise KeyError(f"no trade found with trade_id={trade_id!r}")
        row = rows.iloc[0]

        return {
            "trade_id": row["trade_id"],
            "strategy": row["strategy_name"], "version": row["strategy_version"],
            "pair": row["pair"], "timeframe": row["timeframe"],
            "signal_time": row["signal_timestamp"], "entry_time": row["entry_time"], "exit_time": row["exit_time"],
            "direction": row["direction"], "entry_price": row["entry_price"], "exit_price": row["exit_price"],
            "confidence": row["confidence"], "confidence_breakdown": row["confidence_breakdown"],
            "indicator_values": row["indicators_at_entry"],
            "filter_decisions": row["filter_results"],
            "market_regime": row.get("market_regime"),
            "market_session": row["market_session"], "market_state": row["market_state"],
            "outcome": row["outcome"],
        }

    def summary(self) -> dict:
        df = self.trades_df
        if df.empty:
            return {"total_trades": 0}
        decided = df[df["outcome"] != "TIE"]
        return {
            "total_trades": len(df),
            "strategies": sorted(df["strategy_name"].unique().tolist()),
            "pairs": sorted(df["pair"].unique().tolist()),
            "date_range": (str(df["entry_time"].min()), str(df["entry_time"].max())),
            "overall_win_rate": float((decided["outcome"] == "WIN").mean()) if not decided.empty else 0.0,
        }
