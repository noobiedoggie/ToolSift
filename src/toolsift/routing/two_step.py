"""Step one of two_step: pick one or two categories to focus on, or none (flat)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from toolsift.routing.categories import CATEGORY_NAMES, ranked
from toolsift.routing.index import ToolIndex
from toolsift.routing.models import RoutingConfig


@dataclass(frozen=True, slots=True)
class CategoryChoice:
    mode: str  # "flat", "top1" or "top2"
    categories: tuple[str, ...]
    confidence: float  # top / (top + second): 0.5 is a tie, 1.0 a clear winner


FLAT = CategoryChoice("flat", (), 0.0)


def choose(scores: Sequence[float], config: RoutingConfig) -> CategoryChoice:
    order = ranked(scores)
    top, second = scores[order[0]], scores[order[1]]
    if top <= 0 or top <= config.category_min_score:
        return FLAT
    confidence = top / (top + second)
    if confidence >= config.category_threshold or second == 0:
        return CategoryChoice("top1", (CATEGORY_NAMES[order[0]],), confidence)
    return CategoryChoice("top2", (CATEGORY_NAMES[order[0]], CATEGORY_NAMES[order[1]]), confidence)


def choose_categories(
    index: ToolIndex,
    rankable: Sequence[int],
    own_query: Sequence[str],
    blended_query: Sequence[str],
    config: RoutingConfig,
) -> CategoryChoice:
    """`own` scores the newest message; `blended` adds history. A follow-up like "do it for
    tomorrow too" means the earlier request, while "now email it" is a new one: widen."""
    live = [False] * len(CATEGORY_NAMES)
    for pos in rankable:
        for cat in index.categories[pos]:
            live[CATEGORY_NAMES.index(cat)] = True

    def run(query: Sequence[str]) -> CategoryChoice:
        scores = index.category_scores(query)
        return choose([s if ok else 0.0 for s, ok in zip(scores, live, strict=True)], config)

    own = run(own_query)
    if config.history_turns == 0:
        return own
    blended = run(blended_query)
    if own.mode == "flat":
        return blended
    extra = [c for c in blended.categories if c not in own.categories]
    if not extra or own.mode == "top2":
        return own
    return CategoryChoice(
        "top2", (own.categories[0], extra[0]), min(own.confidence, blended.confidence)
    )
