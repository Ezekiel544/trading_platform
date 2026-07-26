"""Tests for FilterPipeline: sequential execution stopping at first
FAIL, confidence adjustment, rejection reporting, and NO_SIGNAL
pass-through."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from strategy_engine import SignalDirection
from filter_engine import FilterPipeline, FilterOutcome
from filter_engine.base import Filter
from filter_engine.models import FilterResult

from .helpers import make_candles, make_signal


class _AlwaysPass(Filter):
    name = "TEST_ALWAYS_PASS"
    version = "1.0.0"
    default_params = {"contribution": 5.0}
    min_history_required = 1

    def evaluate(self, candles, indicators, signal):
        return FilterResult(
            filter_name=self.name, filter_version=self.version, outcome=FilterOutcome.PASS,
            reason="always passes", score=90.0, confidence_contribution=self.params["contribution"],
            explanation=["stub filter always passes"],
        )


class _AlwaysFail(Filter):
    name = "TEST_ALWAYS_FAIL"
    version = "1.0.0"
    default_params = {"contribution": -30.0}
    min_history_required = 1

    def evaluate(self, candles, indicators, signal):
        return FilterResult(
            filter_name=self.name, filter_version=self.version, outcome=FilterOutcome.FAIL,
            reason="always fails", score=95.0, confidence_contribution=self.params["contribution"],
            explanation=["stub filter always fails", "for pipeline testing"],
        )


def _stub_pipeline(*filter_classes):
    """Build a FilterPipeline using hand-registered stub filters instead
    of the real registry, so pipeline behavior can be tested in
    isolation from actual filter logic."""
    pipeline = FilterPipeline(filter_names=[])  # start empty, inject manually
    pipeline.filters = [cls() for cls in filter_classes]
    return pipeline


def test_no_signal_passes_through_untouched():
    candles = make_candles(50)
    signal = make_signal(candles, direction=SignalDirection.NO_SIGNAL, confidence=0.0)
    pipeline = _stub_pipeline(_AlwaysFail)
    result = pipeline.run(candles, signal)
    assert result.accepted is True
    assert result.filter_results == []
    assert result.final_signal is signal


def test_all_pass_accepts_and_adjusts_confidence():
    candles = make_candles(50)
    signal = make_signal(candles, confidence=80.0)
    pipeline = _stub_pipeline(_AlwaysPass, _AlwaysPass)
    result = pipeline.run(candles, signal)
    assert result.accepted is True
    assert result.rejected_by is None
    assert result.final_signal.confidence == 90.0  # 80 + 5 + 5
    assert len(result.filter_results) == 2


def test_stops_at_first_failure():
    candles = make_candles(50)
    signal = make_signal(candles, confidence=80.0)
    pipeline = _stub_pipeline(_AlwaysPass, _AlwaysFail, _AlwaysPass)
    result = pipeline.run(candles, signal)
    assert result.accepted is False
    assert result.rejected_by == "TEST_ALWAYS_FAIL"
    # only 2 filters should have run -- the pass, then the fail; the
    # third PASS filter never executes
    assert len(result.filter_results) == 2
    assert result.final_signal.confidence == 55.0  # 80 + 5 - 30


def test_confidence_never_goes_below_zero_or_above_100():
    candles = make_candles(50)
    signal = make_signal(candles, confidence=10.0)
    pipeline = _stub_pipeline(_AlwaysFail, _AlwaysFail)
    result = pipeline.run(candles, signal)
    assert result.final_signal.confidence >= 0.0

    signal2 = make_signal(candles, confidence=99.0)
    pipeline2 = _stub_pipeline(_AlwaysPass, _AlwaysPass, _AlwaysPass)
    result2 = pipeline2.run(candles, signal2)
    assert result2.final_signal.confidence <= 100.0


def test_rejection_report_matches_spec_shape():
    candles = make_candles(50)
    signal = make_signal(candles, confidence=80.0)
    pipeline = _stub_pipeline(_AlwaysPass, _AlwaysFail)
    result = pipeline.run(candles, signal)
    report = result.rejection_report()
    assert report["rejected"] is True
    assert report["reason"] == "TEST_ALWAYS_FAIL"
    assert report["confidence"] == 95.0  # the FAILING filter's own score
    assert report["explanation"] == ["stub filter always fails", "for pipeline testing"]


def test_accepted_result_has_empty_rejection_report():
    candles = make_candles(50)
    signal = make_signal(candles, confidence=80.0)
    pipeline = _stub_pipeline(_AlwaysPass)
    result = pipeline.run(candles, signal)
    assert result.rejection_report() == {}


def test_pipeline_records_to_analytics():
    candles = make_candles(50)
    signal = make_signal(candles, confidence=80.0)
    pipeline = _stub_pipeline(_AlwaysPass, _AlwaysFail)
    pipeline.run(candles, signal)
    stats = pipeline.analytics.all_stats()
    names = set(stats["filter_name"])
    assert "TEST_ALWAYS_PASS" in names
    assert "TEST_ALWAYS_FAIL" in names


def test_run_batch_processes_multiple_signals():
    candles = make_candles(50)
    signals = [make_signal(candles, confidence=c) for c in (60.0, 70.0, 80.0)]
    pipeline = _stub_pipeline(_AlwaysPass)
    results = pipeline.run_batch(candles, signals)
    assert len(results) == 3
    assert all(r.accepted for r in results)


def test_real_filters_pipeline_end_to_end():
    """Not stubbed -- run the actual registered filters against a real
    signal to make sure the whole thing wires together."""
    candles = make_candles(400, seed=11)
    signal = make_signal(candles, confidence=75.0)
    pipeline = FilterPipeline(filter_names=["TREND_FILTER", "ATR_FILTER", "SESSION_FILTER"])
    result = pipeline.run(candles, signal)
    assert isinstance(result.accepted, bool)
    assert len(result.filter_results) >= 1
