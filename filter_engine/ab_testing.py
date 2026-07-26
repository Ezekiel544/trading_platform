"""
A/B testing mode for the Filter Engine.

Runs the SAME set of signals through different filter configurations
("variants") -- strategy only, strategy + one filter, strategy + all
filters, or any custom combination -- and reports how many signals each
variant accepts.

Answering "did this filter actually improve the strategy, or did it
just reduce the number of trades?" requires trade OUTCOMES (win/loss),
which don't exist until the Backtesting Engine / Trade Simulator runs
accepted signals to completion. That module doesn't exist yet, so
outcome-based comparison here takes a pluggable `outcome_lookup`
callable -- once the Backtesting Engine exists, it supplies real
win/loss per signal; for now (and in tests) a synthetic or
placeholder lookup proves the mechanism end-to-end without faking a
backtester's job.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import pandas as pd

from strategy_engine import Signal

from .pipeline import FilterPipeline, PipelineResult


@dataclass
class ABTestVariant:
    name: str
    filter_names: Optional[list[str]]  # None = no filters at all ("strategy only" when [], all filters when not passed to runner)


@dataclass
class ABTestVariantResult:
    variant_name: str
    filter_names: list[str]
    total_signals: int
    accepted: list[Signal]
    rejected: list[PipelineResult]

    @property
    def accepted_count(self) -> int:
        return len(self.accepted)

    @property
    def rejected_count(self) -> int:
        return len(self.rejected)

    @property
    def acceptance_rate(self) -> float:
        return self.accepted_count / self.total_signals if self.total_signals else 0.0


class ABTestRunner:
    def __init__(self, indicator_engine=None):
        self.indicator_engine = indicator_engine

    def run(
        self,
        candles: pd.DataFrame,
        signals: Sequence[Signal],
        variants: dict[str, Optional[list[str]]],
    ) -> dict[str, ABTestVariantResult]:
        """
        variants: {variant_name: filter_names_or_None}
            - [] (empty list)   -> "strategy only", no filters applied
            - [...]              -> that specific set of filters
            - None               -> every registered filter
        """
        results: dict[str, ABTestVariantResult] = {}
        for variant_name, filter_names in variants.items():
            pipeline = FilterPipeline(filter_names=filter_names, indicator_engine=self.indicator_engine)
            accepted: list[Signal] = []
            rejected: list[PipelineResult] = []
            for sig in signals:
                pr = pipeline.run(candles, sig)
                if pr.accepted:
                    accepted.append(pr.final_signal)
                else:
                    rejected.append(pr)
            results[variant_name] = ABTestVariantResult(
                variant_name=variant_name,
                filter_names=[f.name for f in pipeline.filters],
                total_signals=len(signals),
                accepted=accepted,
                rejected=rejected,
            )
        return results

    @staticmethod
    def compare(results: dict[str, ABTestVariantResult]) -> pd.DataFrame:
        """Signal-level comparison: how many signals each variant let
        through. Doesn't require trade outcomes."""
        rows = []
        for name, r in results.items():
            rows.append({
                "variant": name,
                "filters_applied": ", ".join(r.filter_names) or "(none)",
                "total_signals": r.total_signals,
                "accepted": r.accepted_count,
                "rejected": r.rejected_count,
                "acceptance_rate": round(r.acceptance_rate, 4),
            })
        return pd.DataFrame(rows)

    @staticmethod
    def compare_with_outcomes(
        results: dict[str, ABTestVariantResult],
        outcome_lookup: Callable[[Signal], Optional[bool]],
        baseline_variant: Optional[str] = None,
    ) -> pd.DataFrame:
        """Outcome-based comparison: win rate per variant among its
        accepted signals, plus the delta vs. a baseline (typically the
        "strategy only" variant) -- this is what actually answers
        "did the filter help or just cut trade count".

        `outcome_lookup(signal) -> True/False/None` -- None means no
        outcome is known yet for that signal (skipped from the win-rate
        calculation, but still counted in trade volume).
        """
        rows = []
        for name, r in results.items():
            outcomes = [outcome_lookup(s) for s in r.accepted]
            known = [o for o in outcomes if o is not None]
            win_rate = (sum(known) / len(known)) if known else None
            rows.append({
                "variant": name,
                "filters_applied": ", ".join(r.filter_names) or "(none)",
                "accepted": r.accepted_count,
                "known_outcomes": len(known),
                "win_rate": round(win_rate, 4) if win_rate is not None else None,
            })
        df = pd.DataFrame(rows)

        if baseline_variant and baseline_variant in df["variant"].values:
            baseline_wr = df.loc[df["variant"] == baseline_variant, "win_rate"].iloc[0]
            if baseline_wr is not None:
                df["win_rate_delta_vs_baseline"] = df["win_rate"].apply(
                    lambda wr: round(wr - baseline_wr, 4) if wr is not None else None
                )
        return df

    @staticmethod
    def rank_filters(
        candles: pd.DataFrame,
        signals: Sequence[Signal],
        outcome_lookup: Callable[[Signal], Optional[bool]],
        filter_names: Optional[list[str]] = None,
        indicator_engine=None,
    ) -> pd.DataFrame:
        """Rank filters by marginal win-rate impact: for each filter,
        compare "all other filters" vs "all filters including this
        one" -- the difference isolates that filter's own contribution,
        which a raw pass/reject count can't do (a filter that rejects a
        lot of trades isn't necessarily helping)."""
        from .registry import list_filters as _list_filters

        runner = ABTestRunner(indicator_engine=indicator_engine)
        all_names = filter_names or _list_filters()

        rows = []
        for name in all_names:
            without = [f for f in all_names if f != name]
            variants = {"without_this_filter": without, "with_this_filter": all_names}
            results = runner.run(candles, signals, variants)
            comparison = runner.compare_with_outcomes(
                results, outcome_lookup, baseline_variant="without_this_filter"
            )
            with_row = comparison[comparison["variant"] == "with_this_filter"]
            delta = with_row["win_rate_delta_vs_baseline"].iloc[0] if not with_row.empty else None
            rows.append({"filter_name": name, "win_rate_impact": delta})

        df = pd.DataFrame(rows).sort_values(
            "win_rate_impact", ascending=False, na_position="last"
        ).reset_index(drop=True)
        df.insert(0, "rank", range(1, len(df) + 1))
        return df
