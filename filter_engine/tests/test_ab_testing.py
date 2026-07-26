"""Tests for the A/B testing mode: comparing strategy-only vs
strategy+filter variants, and outcome-based win-rate ranking."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from strategy_engine import SignalDirection
from filter_engine import ABTestRunner
from filter_engine.base import Filter
from filter_engine.models import FilterOutcome, FilterResult

from .helpers import make_candles, make_signal


class _RejectHalf(Filter):
    """Deterministic stub: fails signals by a cheap discriminator
    (confidence parity), letting tests control acceptance without
    depending on real filter math."""

    name = "TEST_REJECT_HALF"
    version = "1.0.0"
    default_params = {}
    min_history_required = 1

    def evaluate(self, candles, indicators, signal):
        fail = int(signal.confidence) % 2 == 0
        return FilterResult(
            filter_name=self.name, filter_version=self.version,
            outcome=FilterOutcome.FAIL if fail else FilterOutcome.PASS,
            reason="even confidence rejected" if fail else "odd confidence accepted",
            score=80.0, confidence_contribution=-5.0 if fail else 2.0,
            explanation=["stub deterministic filter"],
        )


@pytest.fixture
def candles():
    return make_candles(400, seed=21)


@pytest.fixture
def signals(candles):
    return [make_signal(candles, confidence=float(60 + i)) for i in range(10)]


def _runner_with_stub(monkeypatch):
    """Patch the registry lookup used by FilterPipeline so our stub
    filter is resolvable by name without touching the real filters/ dir.
    Using monkeypatch.setitem ensures this is undone automatically after
    each test, so it never leaks into other test modules."""
    import filter_engine.registry as registry_module

    monkeypatch.setitem(registry_module._REGISTRY, "TEST_REJECT_HALF", _RejectHalf)
    monkeypatch.setattr(registry_module, "_DISCOVERED", True)
    return ABTestRunner()


def test_run_produces_a_result_per_variant(candles, signals, monkeypatch):
    runner = _runner_with_stub(monkeypatch)
    variants = {"strategy_only": [], "with_stub": ["TEST_REJECT_HALF"]}
    results = runner.run(candles, signals, variants)
    assert set(results.keys()) == {"strategy_only", "with_stub"}
    assert results["strategy_only"].accepted_count == len(signals)  # no filters -> everything accepted
    assert results["with_stub"].accepted_count == 5  # half rejected (odd confidences only, 60..69 -> 5 odd)


def test_compare_returns_dataframe_with_expected_columns(candles, signals, monkeypatch):
    runner = _runner_with_stub(monkeypatch)
    variants = {"strategy_only": [], "with_stub": ["TEST_REJECT_HALF"]}
    results = runner.run(candles, signals, variants)
    df = runner.compare(results)
    assert set(["variant", "filters_applied", "total_signals", "accepted", "rejected", "acceptance_rate"]).issubset(df.columns)
    assert len(df) == 2


def test_compare_with_outcomes_computes_win_rate_and_delta(candles, signals, monkeypatch):
    runner = _runner_with_stub(monkeypatch)
    variants = {"strategy_only": [], "with_stub": ["TEST_REJECT_HALF"]}
    results = runner.run(candles, signals, variants)

    # synthetic outcome: signals with odd confidence "win", even "lose" --
    # since the stub filter only lets odd-confidence signals through,
    # "with_stub" should show a HIGHER win rate than "strategy_only".
    def outcome_lookup(sig):
        return int(sig.confidence) % 2 == 1

    df = runner.compare_with_outcomes(results, outcome_lookup, baseline_variant="strategy_only")
    baseline_wr = df[df["variant"] == "strategy_only"]["win_rate"].iloc[0]
    filtered_wr = df[df["variant"] == "with_stub"]["win_rate"].iloc[0]
    assert filtered_wr > baseline_wr
    assert baseline_wr == 0.5  # half of 10 signals are "odd" (wins)
    assert filtered_wr == 1.0  # stub only accepts odd-confidence signals

    delta_row = df[df["variant"] == "with_stub"]["win_rate_delta_vs_baseline"].iloc[0]
    assert delta_row == pytest.approx(0.5)


def test_compare_with_outcomes_handles_unknown_outcomes(candles, signals, monkeypatch):
    runner = _runner_with_stub(monkeypatch)
    variants = {"strategy_only": []}
    results = runner.run(candles, signals, variants)

    def outcome_lookup(sig):
        return None  # no outcome known yet (e.g. backtester hasn't run)

    df = runner.compare_with_outcomes(results, outcome_lookup)
    assert df["win_rate"].iloc[0] is None
    assert df["known_outcomes"].iloc[0] == 0


def test_rank_filters_orders_by_win_rate_impact(candles, signals, monkeypatch):
    runner = _runner_with_stub(monkeypatch)

    def outcome_lookup(sig):
        return int(sig.confidence) % 2 == 1

    ranking = ABTestRunner.rank_filters(
        candles, signals, outcome_lookup, filter_names=["TEST_REJECT_HALF"]
    )
    assert list(ranking.columns[:2]) == ["rank", "filter_name"]
    assert ranking.iloc[0]["filter_name"] == "TEST_REJECT_HALF"
    assert ranking.iloc[0]["rank"] == 1
