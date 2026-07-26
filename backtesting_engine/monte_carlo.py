"""
Monte Carlo simulation: given a set of trade outcomes from a completed
backtest, randomize the ORDER trades occur in (bootstrap resampling)
many times, and measure how variable results could plausibly have been
even with the exact same strategy and the exact same set of trades --
losing-streak probability, win-rate confidence intervals, and the
overall distribution of possible equity outcomes.

This does not re-run the strategy or generate new trades -- it
resamples the existing WIN/LOSS/TIE sequence, which is the standard way
to separate "the strategy's edge" from "the strategy got a lucky/unlucky
sequence of trades".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class MonteCarloReport:
    n_simulations: int
    n_trades: int
    win_rate_mean: float
    win_rate_ci_low: float
    win_rate_ci_high: float
    max_loss_streak_mean: float
    max_loss_streak_p95: float
    final_pnl_mean: float
    final_pnl_ci_low: float
    final_pnl_ci_high: float
    probability_of_ruin: float

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def _max_streak(arr: np.ndarray, target: int) -> int:
    longest = current = 0
    for v in arr:
        if v == target:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


class MonteCarloSimulator:
    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)

    def run(
        self,
        trades_df: pd.DataFrame,
        n_simulations: int = 2000,
        payout_pct: float = 0.85,
        stake: float = 1.0,
        ruin_threshold: float = -50.0,
        confidence: float = 0.90,
    ) -> MonteCarloReport:
        decided = trades_df[trades_df["outcome"] != "TIE"].reset_index(drop=True)
        n = len(decided)
        if n == 0:
            return MonteCarloReport(
                n_simulations=n_simulations, n_trades=0, win_rate_mean=0.0,
                win_rate_ci_low=0.0, win_rate_ci_high=0.0, max_loss_streak_mean=0.0,
                max_loss_streak_p95=0.0, final_pnl_mean=0.0, final_pnl_ci_low=0.0,
                final_pnl_ci_high=0.0, probability_of_ruin=0.0,
            )

        is_win = (decided["outcome"] == "WIN").to_numpy().astype(int)

        win_rates = np.empty(n_simulations)
        max_loss_streaks = np.empty(n_simulations)
        final_pnls = np.empty(n_simulations)
        ruined = np.zeros(n_simulations, dtype=bool)

        for i in range(n_simulations):
            order = self.rng.integers(0, n, size=n)  # bootstrap resample WITH replacement:
            # a plain reshuffle (permutation) can never change the overall
            # win rate since it's the same n trades in a different order --
            # sampling with replacement is what actually varies win rate
            # across simulations and gives a meaningful confidence interval.
            resampled = is_win[order]

            win_rates[i] = resampled.mean()
            max_loss_streaks[i] = _max_streak(resampled, target=0)

            pnl_steps = np.where(resampled == 1, stake * payout_pct, -stake)
            running_pnl = np.cumsum(pnl_steps)
            final_pnls[i] = running_pnl[-1]
            ruined[i] = bool((running_pnl < ruin_threshold).any())

        alpha = (1 - confidence) / 2
        return MonteCarloReport(
            n_simulations=n_simulations,
            n_trades=n,
            win_rate_mean=float(win_rates.mean()),
            win_rate_ci_low=float(np.quantile(win_rates, alpha)),
            win_rate_ci_high=float(np.quantile(win_rates, 1 - alpha)),
            max_loss_streak_mean=float(max_loss_streaks.mean()),
            max_loss_streak_p95=float(np.quantile(max_loss_streaks, 0.95)),
            final_pnl_mean=float(final_pnls.mean()),
            final_pnl_ci_low=float(np.quantile(final_pnls, alpha)),
            final_pnl_ci_high=float(np.quantile(final_pnls, 1 - alpha)),
            probability_of_ruin=float(ruined.mean()),
        )
