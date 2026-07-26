"""
Parameter Intelligence: analyzes a completed optimization run (an
`optimizer.OptimizationReport`) to find which values of each parameter
consistently outperform others -- "best RSI period," "best EMA length,"
etc. -- rather than just reporting the single best combination.
"""

from __future__ import annotations

import pandas as pd


class ParameterIntelligenceEngine:
    def analyze(self, ranked: pd.DataFrame, min_trades: int = 1) -> dict[str, pd.DataFrame]:
        """`ranked` is the DataFrame from `OptimizationReport.ranked()`
        (columns: rank, params, score, trades, win_rate, ...). Returns,
        for each parameter name that varied across the sweep, a leaderboard
        of its individual values by mean score across every combination
        that used it -- this is what identifies "best RSI period" even
        though RSI period was only one of several params being swept
        jointly."""
        valid = ranked[ranked["trades"] >= min_trades].copy()
        if valid.empty:
            return {}

        valid["params"] = valid["params"].apply(lambda p: p if isinstance(p, dict) else {})
        param_names = sorted({k for params in valid["params"] for k in params})

        leaderboards = {}
        for name in param_names:
            valid[f"__{name}"] = valid["params"].apply(lambda p: p.get(name))
            grouped = valid.groupby(f"__{name}").agg(
                mean_score=("score", "mean"), mean_win_rate=("win_rate", "mean"),
                mean_trades=("trades", "mean"), n_combinations=("score", "count"),
            ).reset_index().rename(columns={f"__{name}": name})
            grouped = grouped.sort_values("mean_score", ascending=False).reset_index(drop=True)
            grouped.insert(0, "rank", range(1, len(grouped) + 1))
            leaderboards[name] = grouped

        return leaderboards

    def best_value(self, leaderboards: dict[str, pd.DataFrame], param_name: str):
        board = leaderboards.get(param_name)
        if board is None or board.empty:
            return None
        return board.iloc[0][param_name]

    def consistently_outperforming_range(self, leaderboards: dict[str, pd.DataFrame], param_name: str, top_n: int = 3) -> list:
        """The top `top_n` values for a parameter, in case a whole
        range (not just a single point) performs consistently well."""
        board = leaderboards.get(param_name)
        if board is None or board.empty:
            return []
        return board.head(top_n)[param_name].tolist()
