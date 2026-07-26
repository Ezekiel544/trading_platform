"""Tests for StrategyValidator: backtest-vs-paper drift detection."""

import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from paper_trading_engine.validation import StrategyValidator
from paper_trading_engine.models import ValidationStatus


def _trades_df(outcomes, strategy_name="MACD_CROSS"):
    start = datetime(2024, 1, 1, tzinfo=timezone.utc)
    n = len(outcomes)
    return pd.DataFrame({
        "entry_time": [start + timedelta(hours=i) for i in range(n)],
        "outcome": outcomes, "strategy_name": [strategy_name] * n,
        "confidence": [75.0] * n, "hour": [9] * n, "pair": ["EURUSD"] * n,
        "market_session": ["LONDON"] * n, "weekday": [0] * n,
    })


def test_validated_when_win_rates_closely_match():
    backtest = _trades_df(["WIN"] * 75 + ["LOSS"] * 25)  # 75%
    paper = _trades_df(["WIN"] * 30 + ["LOSS"] * 10 + ["WIN"] * 5)  # ~35/40 -> ~74%... adjust below
    paper = _trades_df((["WIN"] * 3 + ["LOSS"]) * 10)  # exactly 75%, 40 trades... use 30
    validator = StrategyValidator(min_paper_trades=5)
    report = validator.validate("MACD_CROSS", backtest, paper)
    assert report.status == ValidationStatus.VALIDATED
    assert report.difference == pytest.approx(0.0, abs=1e-9)


def test_drift_warning_for_moderate_divergence():
    backtest = _trades_df(["WIN"] * 75 + ["LOSS"] * 25)  # 75%
    paper = _trades_df(["WIN"] * 34 + ["LOSS"] * 26)  # 34/60 = 56.7% -> diff ~18%... too big, use smaller
    paper = _trades_df(["WIN"] * 39 + ["LOSS"] * 21)  # 65% -> diff 10%, within warning band (5-12%)
    validator = StrategyValidator(min_paper_trades=5, warning_threshold=0.05, critical_threshold=0.12)
    report = validator.validate("MACD_CROSS", backtest, paper)
    assert report.status == ValidationStatus.DRIFT_WARNING


def test_drift_critical_for_large_divergence():
    backtest = _trades_df(["WIN"] * 80 + ["LOSS"] * 20)  # 80%
    paper = _trades_df(["WIN"] * 20 + ["LOSS"] * 30)  # 40% -> diff 40%
    validator = StrategyValidator(min_paper_trades=5)
    report = validator.validate("MACD_CROSS", backtest, paper)
    assert report.status == ValidationStatus.DRIFT_CRITICAL


def test_insufficient_data_when_too_few_paper_trades():
    backtest = _trades_df(["WIN"] * 75 + ["LOSS"] * 25)
    paper = _trades_df(["WIN", "WIN", "LOSS"])
    validator = StrategyValidator(min_paper_trades=20)
    report = validator.validate("MACD_CROSS", backtest, paper)
    assert report.status == ValidationStatus.INSUFFICIENT_DATA


def test_validate_filters_paper_trades_by_strategy_name():
    backtest = _trades_df(["WIN"] * 75 + ["LOSS"] * 25)
    a = _trades_df(["WIN"] * 30, strategy_name="A")
    b = _trades_df(["LOSS"] * 30, strategy_name="B")
    combined = pd.concat([a, b], ignore_index=True)
    validator = StrategyValidator(min_paper_trades=5)
    report = validator.validate("A", backtest, combined)
    assert report.paper_trade_count == 30
    assert report.paper_win_rate == 1.0
