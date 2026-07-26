"""Tests for PaperTradingDashboard: snapshot structure and JSON export."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from paper_trading_engine import PaperTradingEngine, ReplayLiveCandleSource, PaperTradingDashboard

from .helpers import make_seed_and_live


def test_snapshot_has_all_required_keys():
    seed, live = make_seed_and_live(seed_n=300, live_n=200, trend=0.00001)
    engine = PaperTradingEngine(strategy_configs=[{"strategy_name": "MACD_CROSS"}], filter_names=["ATR_FILTER"])
    engine.register_pair("EURUSD", "M5", ReplayLiveCandleSource(live), seed_candles=seed)
    engine.run_until_exhausted("EURUSD")

    snapshot = PaperTradingDashboard(engine).snapshot()
    for key in (
        "active_trades", "recently_closed_trades", "open_position_count", "closed_trade_count",
        "win_rate", "strategy_health", "strategy_rankings", "pair_rankings", "session_rankings",
        "confidence_distribution", "current_market_regime", "filter_performance",
    ):
        assert key in snapshot


def test_snapshot_is_json_serializable():
    seed, live = make_seed_and_live(seed_n=300, live_n=150, trend=0.00002)
    engine = PaperTradingEngine(strategy_configs=[{"strategy_name": "MACD_CROSS"}], filter_names=[])
    engine.register_pair("EURUSD", "M5", ReplayLiveCandleSource(live), seed_candles=seed)
    engine.run_until_exhausted("EURUSD")

    dash = PaperTradingDashboard(engine)
    parsed = json.loads(dash.to_json())
    assert isinstance(parsed, dict)


def test_snapshot_reflects_open_trades():
    seed, live = make_seed_and_live(seed_n=300, live_n=30, trend=0.00003)
    engine = PaperTradingEngine(strategy_configs=[{"strategy_name": "MACD_CROSS"}], filter_names=[])
    engine.register_pair("EURUSD", "M5", ReplayLiveCandleSource(live), seed_candles=seed)
    engine.run_until_exhausted("EURUSD")

    snapshot = PaperTradingDashboard(engine).snapshot()
    assert snapshot["open_position_count"] == len(snapshot["active_trades"])


def test_to_json_file_writes_readable_file(tmp_path):
    seed, live = make_seed_and_live(seed_n=300, live_n=100, trend=0.00001)
    engine = PaperTradingEngine(strategy_configs=[{"strategy_name": "MACD_CROSS"}], filter_names=[])
    engine.register_pair("EURUSD", "M5", ReplayLiveCandleSource(live), seed_candles=seed)
    engine.run_until_exhausted("EURUSD")

    path = tmp_path / "snapshot.json"
    PaperTradingDashboard(engine).to_json_file(str(path))
    data = json.loads(path.read_text())
    assert "closed_trade_count" in data


def test_snapshot_with_no_trades_yet_does_not_crash():
    seed, live = make_seed_and_live(seed_n=300, live_n=1)
    engine = PaperTradingEngine(strategy_configs=[{"strategy_name": "MACD_CROSS"}], filter_names=[])
    engine.register_pair("EURUSD", "M5", ReplayLiveCandleSource(live), seed_candles=seed)
    # deliberately don't tick -- snapshot before any live candle has arrived
    snapshot = PaperTradingDashboard(engine).snapshot()
    assert snapshot["closed_trade_count"] == 0
    assert snapshot["win_rate"] is None
