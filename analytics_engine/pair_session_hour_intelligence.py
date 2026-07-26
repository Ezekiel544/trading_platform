"""
Pair, Session, and Hour Intelligence: three structurally similar
"slice the trades by dimension X and rank" analyses, kept in one file
since they share the same shape rather than duplicating boilerplate
across three near-identical modules.
"""

from __future__ import annotations

import pandas as pd

from backtesting_engine.metrics import compute_metrics


def _win_rate(df: pd.DataFrame) -> float:
    decided = df[df["outcome"] != "TIE"]
    return float((decided["outcome"] == "WIN").mean()) if not decided.empty else 0.0


class PairIntelligenceEngine:
    def analyze(self, trades_df: pd.DataFrame, payout_pct: float = 0.85) -> pd.DataFrame:
        if trades_df.empty:
            return pd.DataFrame()

        rows = []
        for pair, df in trades_df.groupby("pair"):
            metrics = compute_metrics(df)
            best_strategy = None
            if "strategy_name" in df.columns and df["strategy_name"].nunique() > 0:
                decided = df[df["outcome"] != "TIE"]
                wr = decided.groupby("strategy_name")["outcome"].apply(lambda s: (s == "WIN").mean())
                best_strategy = wr.idxmax() if not wr.empty else None
            best_hour, _ = self._best_worst(metrics.win_rate_per_hour)
            best_session, _ = self._best_worst(metrics.win_rate_per_session)
            rows.append({
                "pair": pair, "win_rate": metrics.win_rate, "profitability": metrics.profitability(payout_pct),
                "trades": metrics.total_trades, "best_strategy": best_strategy,
                "best_hour": best_hour, "best_session": best_session,
                "average_volatility": float(df["volatility"].mean()) if "volatility" in df.columns else None,
                "average_confidence": float(df["confidence"].mean()),
            })
        return pd.DataFrame(rows).sort_values("win_rate", ascending=False).reset_index(drop=True)

    @staticmethod
    def _best_worst(rates: dict):
        if not rates:
            return None, None
        return max(rates, key=rates.get), min(rates, key=rates.get)


class SessionIntelligenceEngine:
    def analyze(self, trades_df: pd.DataFrame, payout_pct: float = 0.85) -> pd.DataFrame:
        if trades_df.empty or "market_session" not in trades_df.columns:
            return pd.DataFrame()

        rows = []
        for session, df in trades_df.groupby("market_session"):
            metrics = compute_metrics(df)
            best_strategy, best_filter = None, None
            if "strategy_name" in df.columns:
                decided = df[df["outcome"] != "TIE"]
                wr = decided.groupby("strategy_name")["outcome"].apply(lambda s: (s == "WIN").mean())
                best_strategy = wr.idxmax() if not wr.empty else None
            if "filter_configuration" in df.columns:
                exploded = df.explode("filter_configuration")
                if exploded["filter_configuration"].notna().any():
                    decided = exploded[exploded["outcome"] != "TIE"]
                    fwr = decided.groupby("filter_configuration")["outcome"].apply(lambda s: (s == "WIN").mean())
                    best_filter = fwr.idxmax() if not fwr.empty else None
            rows.append({
                "session": session, "win_rate": metrics.win_rate, "profitability": metrics.profitability(payout_pct),
                "trades": metrics.total_trades, "best_strategy": best_strategy, "best_filter": best_filter,
            })
        return pd.DataFrame(rows).sort_values("win_rate", ascending=False).reset_index(drop=True)


class HourlyIntelligenceEngine:
    def analyze(self, trades_df: pd.DataFrame) -> pd.DataFrame:
        if trades_df.empty:
            return pd.DataFrame()

        rows = []
        for hour, df in trades_df.groupby("hour"):
            rows.append({"hour": hour, "win_rate": _win_rate(df), "trade_count": len(df)})
        result = pd.DataFrame(rows).sort_values("hour").reset_index(drop=True)
        return result

    def recommend_best_hours(self, trades_df: pd.DataFrame, min_trades: int = 5, top_n: int = 3) -> dict:
        analysis = self.analyze(trades_df)
        if analysis.empty:
            return {"best_hours": [], "worst_hours": [], "highest_frequency_hour": None, "lowest_frequency_hour": None}

        eligible = analysis[analysis["trade_count"] >= min_trades]
        ranked = eligible.sort_values("win_rate", ascending=False) if not eligible.empty else analysis.sort_values("win_rate", ascending=False)

        return {
            "best_hours": ranked.head(top_n)["hour"].tolist(),
            "worst_hours": ranked.tail(top_n)["hour"].tolist(),
            "highest_frequency_hour": int(analysis.loc[analysis["trade_count"].idxmax(), "hour"]),
            "lowest_frequency_hour": int(analysis.loc[analysis["trade_count"].idxmin(), "hour"]),
        }
