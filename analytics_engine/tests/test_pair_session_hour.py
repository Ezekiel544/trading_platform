"""Tests for Pair/Session/Hour Intelligence engines."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from analytics_engine.pair_session_hour_intelligence import (
    PairIntelligenceEngine, SessionIntelligenceEngine, HourlyIntelligenceEngine,
)

from .helpers import make_trades_df


def test_pair_intelligence_ranks_by_win_rate():
    strong = make_trades_df(n=30, outcomes=["WIN"] * 25 + ["LOSS"] * 5, pair="EURUSD")
    weak = make_trades_df(n=30, outcomes=["WIN"] * 5 + ["LOSS"] * 25, pair="GBPUSD")
    combined = pd.concat([strong, weak], ignore_index=True)
    result = PairIntelligenceEngine().analyze(combined)
    assert result.iloc[0]["pair"] == "EURUSD"
    assert result.iloc[0]["win_rate"] > result.iloc[1]["win_rate"]


def test_pair_intelligence_empty_returns_empty_frame():
    assert PairIntelligenceEngine().analyze(pd.DataFrame()).empty


def test_session_intelligence_ranks_sessions():
    london = make_trades_df(n=20, outcomes=["WIN"] * 15 + ["LOSS"] * 5, session="LONDON")
    tokyo = make_trades_df(n=20, outcomes=["WIN"] * 5 + ["LOSS"] * 15, session="TOKYO")
    combined = pd.concat([london, tokyo], ignore_index=True)
    result = SessionIntelligenceEngine().analyze(combined)
    assert result.iloc[0]["session"] == "LONDON"


def test_session_intelligence_missing_column_returns_empty():
    df = make_trades_df(n=5).drop(columns=["market_session"])
    assert SessionIntelligenceEngine().analyze(df).empty


def test_hourly_intelligence_recommends_best_hours():
    good_hour = make_trades_df(n=10, outcomes=["WIN"] * 9 + ["LOSS"], hour=9)
    bad_hour = make_trades_df(n=10, outcomes=["LOSS"] * 9 + ["WIN"], hour=15)
    combined = pd.concat([good_hour, bad_hour], ignore_index=True)
    recs = HourlyIntelligenceEngine().recommend_best_hours(combined, min_trades=5)
    assert recs["best_hours"][0] == 9
    assert recs["worst_hours"][-1] == 15


def test_hourly_intelligence_empty_returns_safe_defaults():
    recs = HourlyIntelligenceEngine().recommend_best_hours(pd.DataFrame())
    assert recs["best_hours"] == []
    assert recs["highest_frequency_hour"] is None
