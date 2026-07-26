"""
Daily, weekly, and monthly report generation -- aggregates a trades
DataFrame by calendar period and reports exactly the fields the spec
calls out (best/worst hour, best/worst pair, streaks, etc.).
"""

from __future__ import annotations

import pandas as pd

from .metrics import compute_metrics


def _best_worst(rates: dict) -> tuple[object, object]:
    if not rates:
        return None, None
    best = max(rates, key=rates.get)
    worst = min(rates, key=rates.get)
    return best, worst


def _summarize_period(df: pd.DataFrame, period_label) -> dict:
    metrics = compute_metrics(df)
    best_hour, worst_hour = _best_worst(metrics.win_rate_per_hour)
    best_pair, worst_pair = _best_worst(metrics.win_rate_per_pair)
    return {
        "period": str(period_label),
        "trades": metrics.total_trades,
        "wins": metrics.wins,
        "losses": metrics.losses,
        "win_rate": metrics.win_rate,
        "best_hour": best_hour,
        "worst_hour": worst_hour,
        "best_pair": best_pair,
        "worst_pair": worst_pair,
        "longest_win_streak": metrics.longest_win_streak,
        "longest_loss_streak": metrics.longest_loss_streak,
    }


def daily_report(trades_df: pd.DataFrame, date=None) -> dict:
    """One day's report: trades, wins, losses, win rate, best/worst
    hour, best/worst pair, streaks -- for the given calendar date (or
    every day present, if `date` is None, returning one row per day)."""
    if trades_df.empty:
        return {"date": date, "trades": 0}

    df = trades_df.copy()
    df["date"] = pd.to_datetime(df["entry_time"]).dt.date

    if date is not None:
        df = df[df["date"] == date]
        if df.empty:
            return {"date": date, "trades": 0}
        return _summarize_period(df, period_label=date)

    rows = [_summarize_period(day_df, period_label=day) for day, day_df in df.groupby("date")]
    return {"daily_reports": rows}


def weekly_report(trades_df: pd.DataFrame) -> list[dict]:
    """Weekly Win Rate, Weekly Trades, Weekly Best Pair, Weekly Best
    Session -- one entry per ISO week present in the data. (Weekly Best
    Strategy requires multiple strategies in the same trades_df -- see
    `comparison.py` for cross-strategy ranking; if only one strategy is
    present here, it's trivially "the" best.)"""
    if trades_df.empty:
        return []

    df = trades_df.copy()
    df["entry_time"] = pd.to_datetime(df["entry_time"])
    df["iso_year"] = df["entry_time"].dt.isocalendar().year
    df["iso_week"] = df["entry_time"].dt.isocalendar().week

    rows = []
    for (year, week), week_df in df.groupby(["iso_year", "iso_week"]):
        metrics = compute_metrics(week_df)
        best_pair, _ = _best_worst(metrics.win_rate_per_pair)
        best_session, _ = _best_worst(metrics.win_rate_per_session)
        if "strategy_name" in week_df.columns and week_df["strategy_name"].nunique() > 1:
            decided = week_df[week_df["outcome"] != "TIE"]
            best_strategy = decided.groupby("strategy_name")["outcome"].apply(lambda s: (s == "WIN").mean()).idxmax()
        else:
            best_strategy = week_df["strategy_name"].iloc[0] if "strategy_name" in week_df.columns else None
        rows.append({
            "iso_year": int(year), "iso_week": int(week),
            "trades": metrics.total_trades, "win_rate": metrics.win_rate,
            "best_pair": best_pair, "best_session": best_session, "best_strategy": best_strategy,
        })
    return rows


def monthly_report(trades_df: pd.DataFrame) -> list[dict]:
    """Monthly Performance, Monthly Rankings (by pair/session), Monthly
    Trends (win rate trend vs. the prior month present in the data)."""
    if trades_df.empty:
        return []

    df = trades_df.copy()
    df["entry_time"] = pd.to_datetime(df["entry_time"])
    df["year_month"] = df["entry_time"].dt.tz_localize(None).dt.to_period("M")

    rows = []
    prev_win_rate = None
    for period, month_df in sorted(df.groupby("year_month")):
        metrics = compute_metrics(month_df)
        pair_ranking = sorted(metrics.win_rate_per_pair.items(), key=lambda kv: kv[1], reverse=True)
        session_ranking = sorted(metrics.win_rate_per_session.items(), key=lambda kv: kv[1], reverse=True)
        trend = None
        if prev_win_rate is not None:
            trend = "IMPROVING" if metrics.win_rate > prev_win_rate else (
                "DECLINING" if metrics.win_rate < prev_win_rate else "STABLE"
            )
        rows.append({
            "year_month": str(period), "trades": metrics.total_trades, "win_rate": metrics.win_rate,
            "pair_ranking": pair_ranking, "session_ranking": session_ranking, "trend_vs_prior_month": trend,
        })
        prev_win_rate = metrics.win_rate
    return rows
