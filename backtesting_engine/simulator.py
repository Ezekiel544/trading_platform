"""
Trade Simulator: turns an accepted signal into a concrete simulated
trade -- entry price/time, exit price/time after a configurable expiry
(in candles), and the resulting WIN/LOSS/TIE outcome.

Entry always happens at the OPEN of the candle AFTER the one the
signal was generated on -- the signal is a decision made using
information available as of a candle's CLOSE, so the earliest it could
actually be acted on is the next candle's open. This is one half of
this engine's look-ahead prevention (the other half is in engine.py,
which controls what candles the strategy/filters are even allowed to
see).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd

from strategy_engine import SignalDirection

from .models import TradeOutcome


@dataclass(frozen=True)
class SimulatedTrade:
    entry_time: "pd.Timestamp"
    entry_price: float
    exit_time: "pd.Timestamp"
    exit_price: float
    outcome: TradeOutcome


class TradeSimulator:
    def __init__(self, tie_epsilon: float = 1e-12):
        self.tie_epsilon = tie_epsilon

    def simulate(
        self,
        candles: pd.DataFrame,
        signal_index: int,
        direction: SignalDirection,
        expiry_candles: int,
    ) -> Optional[SimulatedTrade]:
        """
        `candles` is the FULL dataset (simulation needs to look forward
        from the signal to know the outcome -- that's not look-ahead
        bias, since the signal itself was generated without seeing
        anything past `signal_index`; the simulator is just resolving
        what happens to a trade already placed).

        `signal_index` is the positional index of the candle the signal
        was generated on (its close was the last thing the strategy saw).

        Returns None if there isn't enough future data to resolve the
        trade (e.g. signal too close to the end of the dataset).
        """
        entry_index = signal_index + 1
        exit_index = entry_index + expiry_candles

        if exit_index >= len(candles):
            return None

        entry_row = candles.iloc[entry_index]
        exit_row = candles.iloc[exit_index]

        entry_price = float(entry_row["open"])
        exit_price = float(exit_row["close"])

        outcome = self.determine_outcome(direction, entry_price, exit_price)

        return SimulatedTrade(
            entry_time=entry_row["timestamp"],
            entry_price=entry_price,
            exit_time=exit_row["timestamp"],
            exit_price=exit_price,
            outcome=outcome,
        )

    def determine_outcome(self, direction: SignalDirection, entry_price: float, exit_price: float) -> TradeOutcome:
        """The single WIN/LOSS/TIE rule used everywhere in the platform
        that resolves a directional bet given an entry and exit price --
        public specifically so other modules (e.g. the Paper Trading
        Engine's Virtual Trade Manager) reuse this exact logic instead
        of re-implementing it."""
        diff = exit_price - entry_price
        if abs(diff) <= self.tie_epsilon:
            return TradeOutcome.TIE
        if direction == SignalDirection.BUY:
            return TradeOutcome.WIN if diff > 0 else TradeOutcome.LOSS
        else:
            return TradeOutcome.WIN if diff < 0 else TradeOutcome.LOSS
