"""Tests for ResultsDatabase: run/trade persistence, reload, deletion."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from backtesting_engine.database import ResultsDatabase
from backtesting_engine.models import RunMetadata, TradeRecord, TradeOutcome


def _make_run(run_id="run-1"):
    now = datetime.now(timezone.utc)
    return RunMetadata(
        run_id=run_id, created_at=now, strategy_name="MACD_CROSS", strategy_version="1.0.0",
        strategy_params={"macd_fast_period": 12}, filter_names=["ATR_FILTER"], filter_params={},
        dataset_description="synthetic test data", pair="EURUSD", timeframe="M5",
        expiry_candles=5, start_timestamp=now, end_timestamp=now,
    )


def _make_trade(run_id="run-1", outcome=TradeOutcome.WIN):
    now = datetime.now(timezone.utc)
    return TradeRecord(
        trade_id=TradeRecord.new_id(), run_id=run_id, strategy_name="MACD_CROSS", strategy_version="1.0.0",
        filter_configuration=["ATR_FILTER"], pair="EURUSD", timeframe="M5",
        signal_timestamp=now, entry_time=now, entry_price=1.1000, expiry_candles=5,
        exit_time=now, exit_price=1.1010, direction="BUY", outcome=outcome,
        confidence=80.0, confidence_breakdown=[{"name": "x", "points": 10, "reason": "r", "triggered": True}],
        filter_results=[{"filter_name": "ATR_FILTER", "outcome": "PASS"}],
        indicators_at_entry={"rsi_14": 55.0}, market_session="LONDON", weekday=1, hour=9,
        market_state="TRENDING", volatility=0.001, trend_strength=30.0, params={"a": 1},
    )


@pytest.fixture
def db():
    return ResultsDatabase(":memory:")


def test_save_and_get_run(db):
    run = _make_run()
    db.save_run(run)
    fetched = db.get_run("run-1")
    assert fetched["strategy_name"] == "MACD_CROSS"
    assert fetched["strategy_params"] == {"macd_fast_period": 12}
    assert fetched["filter_names"] == ["ATR_FILTER"]


def test_get_missing_run_returns_none(db):
    assert db.get_run("does-not-exist") is None


def test_list_runs_returns_all_saved_runs(db):
    db.save_run(_make_run("run-1"))
    db.save_run(_make_run("run-2"))
    runs = db.list_runs()
    assert set(runs["run_id"]) == {"run-1", "run-2"}


def test_save_and_query_trades(db):
    db.save_run(_make_run())
    db.save_trades([_make_trade(outcome=TradeOutcome.WIN), _make_trade(outcome=TradeOutcome.LOSS)])
    df = db.trades_dataframe("run-1")
    assert len(df) == 2
    assert set(df["outcome"]) == {"WIN", "LOSS"}


def test_trades_dataframe_parses_nested_json_fields(db):
    db.save_run(_make_run())
    db.save_trades([_make_trade()])
    df = db.trades_dataframe("run-1")
    assert isinstance(df.iloc[0]["confidence_breakdown"], list)
    assert isinstance(df.iloc[0]["indicators_at_entry"], dict)
    assert df.iloc[0]["indicators_at_entry"]["rsi_14"] == 55.0


def test_trades_dataframe_filters_by_run_id(db):
    db.save_run(_make_run("run-1"))
    db.save_run(_make_run("run-2"))
    db.save_trades([_make_trade("run-1"), _make_trade("run-2"), _make_trade("run-2")])
    assert len(db.trades_dataframe("run-1")) == 1
    assert len(db.trades_dataframe("run-2")) == 2
    assert len(db.trades_dataframe()) == 3


def test_delete_run_removes_run_and_its_trades(db):
    db.save_run(_make_run())
    db.save_trades([_make_trade(), _make_trade()])
    db.delete_run("run-1")
    assert db.get_run("run-1") is None
    assert db.trades_dataframe("run-1").empty


def test_reproducibility_fields_present_on_run(db):
    run = _make_run()
    db.save_run(run)
    fetched = db.get_run("run-1")
    for field in ("run_id", "strategy_name", "strategy_version", "strategy_params",
                  "filter_names", "dataset_description", "pair", "timeframe", "expiry_candles"):
        assert field in fetched
