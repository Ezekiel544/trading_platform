"""
Rule-based confidence scoring.

Deliberately NOT machine-learned or randomized: every strategy declares
a table of named point weights (part of its configurable params, so
nothing is hardcoded), and `ConfidenceScorer` just accumulates points
for whichever named conditions actually fired -- e.g.:

    weights = {"bb_touch": 20, "rsi_confirm": 20, "trend_confirm": 15}
    scorer = ConfidenceScorer(weights)
    scorer.add("bb_touch", price_touched_band, "Price touched upper Bollinger Band")
    scorer.add("rsi_confirm", rsi > 74, f"RSI above 74 ({rsi:.1f})")
    scorer.total  # -> sum of points for triggered conditions, capped at 100

This keeps confidence fully explainable and fully reproducible: given
the same inputs and weights, the same score comes out every time, and
`scorer.components` records exactly why.
"""

from __future__ import annotations

from .models import ConfidenceComponent


class ConfidenceScorer:
    def __init__(self, weights: dict[str, float]):
        self.weights = weights
        self.components: list[ConfidenceComponent] = []

    def add(self, key: str, condition: bool, reason: str) -> None:
        """Record whether a named condition fired. Points are only
        awarded if `condition` is True; the component is still recorded
        (with points=0, triggered=False) either way, so
        `explain_signal` can distinguish "checked and didn't fire" from
        "never checked"."""
        if key not in self.weights:
            raise KeyError(
                f"confidence weight for '{key}' not defined -- add it to "
                f"the strategy's 'confidence_weights' param"
            )
        points = float(self.weights[key]) if condition else 0.0
        self.components.append(
            ConfidenceComponent(name=key, points=points, reason=reason, triggered=bool(condition))
        )

    @property
    def total(self) -> float:
        return min(100.0, sum(c.points for c in self.components))

    def triggered_components(self) -> list[ConfidenceComponent]:
        return [c for c in self.components if c.triggered and c.points > 0]
