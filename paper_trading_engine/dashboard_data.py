"""
Paper Trading Dashboard data: builds a single JSON-serializable
snapshot of everything the live dashboard needs, reusing the Analytics
Engine's intelligence modules completely -- no metrics are
recomputed here.

There's no persistent server process in this environment, so
`dashboard/live_dashboard.html` polls a snapshot file written by
`to_json_file()` at a configurable interval rather than a real
WebSocket/SSE push -- documented as a stand-in exactly like this
module's other pluggable interfaces (live candle source, alert
channels); swapping in a real push mechanism later doesn't change how
the snapshot itself is built.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import pandas as pd

from analytics_engine import (
    StrategyIntelligenceEngine, StrategyRankingEngine, PairIntelligenceEngine,
    SessionIntelligenceEngine, MarketRegimeDetector, FilterIntelligenceEngine,
)

from .engine import PaperTradingEngine


class PaperTradingDashboard:
    def __init__(self, engine: PaperTradingEngine):
        self.engine = engine
        self.strategy_intelligence = StrategyIntelligenceEngine()
        self.strategy_ranking = StrategyRankingEngine()
        self.pair_intelligence = PairIntelligenceEngine()
        self.session_intelligence = SessionIntelligenceEngine()
        self.regime_detector = MarketRegimeDetector()

    def snapshot(self) -> dict:
        trades_df = self.engine.all_closed_trades_dataframe()

        active_trades = [
            t.to_dict()
            for state in self.engine.pairs.values()
            for t in state.trade_manager.open_trades.values()
        ]
        recently_closed = trades_df.tail(10).to_dict("records") if not trades_df.empty else []

        strategy_health = {
            name: report.to_dict()
            for name, report in self.strategy_intelligence.analyze_all(trades_df).items()
        } if not trades_df.empty else {}

        strategy_rankings = [e.to_dict() for e in self.strategy_ranking.rank(trades_df)] if not trades_df.empty else []
        pair_rankings = self.pair_intelligence.analyze(trades_df).to_dict("records") if not trades_df.empty else []
        session_rankings = self.session_intelligence.analyze(trades_df).to_dict("records") if not trades_df.empty else []

        confidence_distribution = (
            trades_df["confidence"].describe().to_dict() if not trades_df.empty else {}
        )

        current_regimes = {}
        for pair, state in self.engine.pairs.items():
            try:
                current_regimes[pair] = self.regime_detector.detect(state.candles, pair, state.timeframe).value
            except ValueError:
                current_regimes[pair] = None  # not enough history yet to classify

        filter_performance = self.engine.filter_pipeline.analytics.all_stats().to_dict("records")

        win_rate = None
        if not trades_df.empty:
            decided = trades_df[trades_df["outcome"] != "TIE"]
            win_rate = float((decided["outcome"] == "WIN").mean()) if not decided.empty else 0.0

        return {
            "active_trades": active_trades,
            "recently_closed_trades": recently_closed,
            "open_position_count": self.engine.open_trade_count(),
            "closed_trade_count": len(trades_df),
            "win_rate": win_rate,
            "strategy_health": strategy_health,
            "strategy_rankings": strategy_rankings,
            "pair_rankings": pair_rankings,
            "session_rankings": session_rankings,
            "confidence_distribution": confidence_distribution,
            "current_market_regime": current_regimes,
            "filter_performance": filter_performance,
        }

    def to_json(self) -> str:
        return json.dumps(self.snapshot(), indent=2, default=str)

    def to_json_file(self, path: str) -> None:
        Path(path).write_text(self.to_json())
