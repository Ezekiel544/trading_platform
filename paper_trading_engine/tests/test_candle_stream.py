"""Tests for ReplayLiveCandleSource."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from paper_trading_engine.candle_stream import ReplayLiveCandleSource
from .helpers import make_candles


def test_poll_returns_candles_in_order():
    candles = make_candles(5)
    source = ReplayLiveCandleSource(candles)
    for i in range(5):
        row = source.poll()
        assert row["timestamp"] == candles["timestamp"].iloc[i]


def test_poll_returns_none_once_exhausted():
    candles = make_candles(3)
    source = ReplayLiveCandleSource(candles)
    for _ in range(3):
        assert source.poll() is not None
    assert source.poll() is None
    assert source.exhausted is True


def test_remaining_counts_down():
    candles = make_candles(4)
    source = ReplayLiveCandleSource(candles)
    assert source.remaining == 4
    source.poll()
    assert source.remaining == 3
