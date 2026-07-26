"""
Daily/weekly/monthly analytics -- the single source of truth for
performance reporting. Builds on backtesting_engine.compute_metrics but
adds everything the spec calls out that a bare backtest metric doesn't
have: profitability under a payout assumption, average trade duration,
average volatility/trend strength, and the most common rejection
reason (pulled from FilterAnalytics, not just the trades that made it
through).
"""

from __future__ import annotations

from typing import Optional

import pandas as pd

from backtesting_engine.metrics import compute_metrics

from .models import DailyAnalyticsReport


def _best_worst(rates: dict) -> tuple[Optional[object], Optional[object]]:
    if not rates:
        return None, None
    return max(rates, key=rates.get), min(rates, key=rates.get)


def _most_common_rejection_reason(rejection_reasons: Optional[pd.DataFrame]) -> Optional[str]:
    if rejection_reasons is None or rejection_reasons.empty:
        return None
    return rejection_reasons.sort_values("count", ascending=False).iloc[0]["reason"]


def daily_analytics(
    trades_df: pd.DataFrame,
    date,
    accepted_signals: int = 0,
    rejected_signals: int = 0,
    rejection_reasons: Optional[pd.DataFrame] = None,
    payout_pct: float = 0.85,
) -> DailyAnalyticsReport:
    """Build the full DailyAnalyticsReport for one calendar date.
    `rejection_reasons` is typically `FilterAnalytics.rejection_reasons(...)`
    output concatenated across all filters for the day."""
    df = trades_df.copy()
    if not df.empty:
        df["entry_time"] = pd.to_datetime(df["entry_time"])
        df = df[df["entry_time"].dt.date == date]

    metrics = compute_metrics(df, accepted_signals, rejected_signals)
    best_pair, worst_pair = _best_worst(metrics.win_rate_per_pair)
    best_hour, worst_hour = _best_worst(metrics.win_rate_per_hour)
    best_session, worst_session = _best_worst(metrics.win_rate_per_session)

    if not df.empty and "strategy_name" in df.columns and df["strategy_name"].nunique() > 1:
        decided = df[df["outcome"] != "TIE"]
        strategy_wr = decided.groupby("strategy_name")["outcome"].apply(lambda s: (s == "WIN").mean())
        best_strategy = strategy_wr.idxmax() if not strategy_wr.empty else None
        worst_strategy = strategy_wr.idxmin() if not strategy_wr.empty else None
    elif not df.empty and "strategy_name" in df.columns:
        only = df["strategy_name"].iloc[0]
        best_strategy = worst_strategy = only
    else:
        best_strategy = worst_strategy = None

    if not df.empty:
        duration_minutes = (pd.to_datetime(df["exit_time"]) - pd.to_datetime(df["entry_time"])).dt.total_seconds() / 60
        avg_duration = float(duration_minutes.mean())
        avg_volatility = float(df["volatility"].mean()) if "volatility" in df.columns else 0.0
        avg_trend_strength = float(df["trend_strength"].mean()) if "trend_strength" in df.columns else 0.0
    else:
        avg_duration = avg_volatility = avg_trend_strength = 0.0

    return DailyAnalyticsReport(
        date=str(date),
        total_trades=metrics.total_trades,
        accepted_signals=accepted_signals,
        rejected_signals=rejected_signals,
        wins=metrics.wins, losses=metrics.losses, win_rate=metrics.win_rate,
        profitability=metrics.profitability(payout_pct),
        longest_win_streak=metrics.longest_win_streak, longest_loss_streak=metrics.longest_loss_streak,
        average_confidence=metrics.average_confidence,
        average_trade_duration_minutes=avg_duration,
        average_volatility=avg_volatility, average_trend_strength=avg_trend_strength,
        best_strategy=best_strategy, worst_strategy=worst_strategy,
        best_pair=best_pair, worst_pair=worst_pair,
        best_hour=best_hour, worst_hour=worst_hour,
        best_session=best_session, worst_session=worst_session,
        most_common_rejection_reason=_most_common_rejection_reason(rejection_reasons),
    )


def weekly_analytics(trades_df: pd.DataFrame, payout_pct: float = 0.85) -> list[dict]:
    """Weekly performance, win rate, trade count, and strategy/filter/
    pair/session rankings, plus improvement/decline vs. the prior week
    present in the data."""
    if trades_df.empty:
        return []

    df = trades_df.copy()
    df["entry_time"] = pd.to_datetime(df["entry_time"])
    df["iso_year"] = df["entry_time"].dt.isocalendar().year
    df["iso_week"] = df["entry_time"].dt.isocalendar().week

    rows = []
    prev_win_rate = None
    for (year, week), week_df in df.groupby(["iso_year", "iso_week"]):
        metrics = compute_metrics(week_df)
        pair_rank = sorted(metrics.win_rate_per_pair.items(), key=lambda kv: kv[1], reverse=True)
        session_rank = sorted(metrics.win_rate_per_session.items(), key=lambda kv: kv[1], reverse=True)
        strategy_rank = []
        if "strategy_name" in week_df.columns:
            decided = week_df[week_df["outcome"] != "TIE"]
            wr = decided.groupby("strategy_name")["outcome"].apply(lambda s: (s == "WIN").mean())
            strategy_rank = sorted(wr.items(), key=lambda kv: kv[1], reverse=True)
        filter_rank = []
        if "filter_configuration" in week_df.columns:
            all_filters = sorted({f for names in week_df["filter_configuration"] for f in (names if isinstance(names, list) else [])})
            filter_rank = all_filters

        trend = None
        if prev_win_rate is not None:
            trend = "IMPROVEMENT" if metrics.win_rate > prev_win_rate else (
                "DECLINE" if metrics.win_rate < prev_win_rate else "STABLE"
            )

        rows.append({
            "iso_year": int(year), "iso_week": int(week), "trades": metrics.total_trades,
            "win_rate": metrics.win_rate, "profitability": metrics.profitability(payout_pct),
            "strategy_ranking": strategy_rank, "pair_ranking": pair_rank,
            "session_ranking": session_rank, "filters_used": filter_rank,
            "trend_vs_prior_week": trend,
        })
        prev_win_rate = metrics.win_rate
    return rows


def monthly_analytics(trades_df: pd.DataFrame, payout_pct: float = 0.85) -> list[dict]:
    """Monthly performance summary, rankings, and trend analysis
    (market behavior summary requires market_regime annotation --
    see regime.MarketRegimeDetector.annotate_trades; if the
    `market_regime` column is present, its distribution is included)."""
    if trades_df.empty:
        return []

    df = trades_df.copy()
    df["entry_time"] = pd.to_datetime(df["entry_time"])
    df["year_month"] = df["entry_time"].dt.tz_localize(None).dt.to_period("M")

    rows = []
    prev_win_rate = None
    for period, month_df in sorted(df.groupby("year_month")):
        metrics = compute_metrics(month_df)
        pair_rank = sorted(metrics.win_rate_per_pair.items(), key=lambda kv: kv[1], reverse=True)
        session_rank = sorted(metrics.win_rate_per_session.items(), key=lambda kv: kv[1], reverse=True)

        strategy_rank = []
        if "strategy_name" in month_df.columns:
            decided = month_df[month_df["outcome"] != "TIE"]
            wr = decided.groupby("strategy_name")["outcome"].apply(lambda s: (s == "WIN").mean())
            strategy_rank = sorted(wr.items(), key=lambda kv: kv[1], reverse=True)

        market_behavior = None
        if "market_regime" in month_df.columns:
            market_behavior = month_df["market_regime"].value_counts(normalize=True).round(3).to_dict()

        trend = None
        if prev_win_rate is not None:
            trend = "IMPROVING" if metrics.win_rate > prev_win_rate else (
                "DECLINING" if metrics.win_rate < prev_win_rate else "STABLE"
            )

        rows.append({
            "year_month": str(period), "trades": metrics.total_trades, "win_rate": metrics.win_rate,
            "profitability": metrics.profitability(payout_pct), "strategy_ranking": strategy_rank,
            "pair_ranking": pair_rank, "session_ranking": session_rank,
            "market_behavior_summary": market_behavior, "trend_vs_prior_month": trend,
        })
        prev_win_rate = metrics.win_rate
    return rows
