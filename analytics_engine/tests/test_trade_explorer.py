"""Tests for TradeExplorer: filtering and full trade inspection."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analytics_engine.trade_explorer import TradeExplorer

from .helpers import make_trades_df


def test_find_filters_by_strategy_and_outcome():
    a = make_trades_df(n=10, outcomes=["WIN"] * 5 + ["LOSS"] * 5, strategy_name="A")
    b = make_trades_df(n=10, outcomes=["WIN"] * 10, strategy_name="B")
    combined = pd.concat([a, b], ignore_index=True)
    explorer = TradeExplorer(combined)

    result = explorer.find(strategy_name="A", outcome="WIN")
    assert len(result) == 5
    assert (result["strategy_name"] == "A").all()
    assert (result["outcome"] == "WIN").all()


def test_find_filters_by_pair_and_session():
    df = make_trades_df(n=10, pair="EURUSD", session="LONDON")
    explorer = TradeExplorer(df)
    assert len(explorer.find(pair="EURUSD", session="LONDON")) == 10
    assert len(explorer.find(pair="GBPUSD")) == 0


def test_find_filters_by_min_confidence():
    df = make_trades_df(outcomes=["WIN"] * 5, confidence=60.0)
    explorer = TradeExplorer(df)
    assert len(explorer.find(min_confidence=70.0)) == 0
    assert len(explorer.find(min_confidence=50.0)) == 5


def test_inspect_returns_complete_record_nothing_hidden():
    df = make_trades_df(n=3)
    explorer = TradeExplorer(df)
    trade_id = df.iloc[0]["trade_id"]
    record = explorer.inspect(trade_id)
    for field in ("trade_id", "strategy", "version", "pair", "timeframe", "signal_time",
                  "entry_time", "exit_time", "direction", "entry_price", "exit_price",
                  "confidence", "confidence_breakdown", "indicator_values",
                  "filter_decisions", "market_regime", "market_session", "outcome"):
        assert field in record


def test_inspect_unknown_trade_id_raises():
    df = make_trades_df(n=2)
    explorer = TradeExplorer(df)
    with pytest.raises(KeyError):
        explorer.inspect("does-not-exist")


def test_summary_reports_overall_stats():
    df = make_trades_df(n=10, outcomes=["WIN"] * 7 + ["LOSS"] * 3)
    explorer = TradeExplorer(df)
    summary = explorer.summary()
    assert summary["total_trades"] == 10
    assert summary["overall_win_rate"] == pytest.approx(0.7)


def test_summary_empty_trades():
    assert TradeExplorer(pd.DataFrame()).summary() == {"total_trades": 0}
