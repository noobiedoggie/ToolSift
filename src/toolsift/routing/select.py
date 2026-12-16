"""select_tools: the main routing function."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from toolsift.routing.budget import TokenCounter
from toolsift.routing.index import ToolIndex, ToolIndexCache, parse_tools
from toolsift.routing.models import RoutingConfig, Selection
from toolsift.routing.query import latest_user_text, routing_query
from toolsift.routing.rules import check_tool_choice, drop_denied, matches_any, tool_choice_name
from toolsift.routing.tokenize import tokenize
from toolsift.routing.two_step import FLAT, CategoryChoice, choose_categories
from toolsift.routing.virtual import SEARCH_TOOL_NAME, search_tool_definition

LEVEL_TWO_WINDOW = 4  # level 2 considers the top slots * 4 candidates


@dataclass(frozen=True, slots=True)
class _Fit:
    chosen: tuple[int, ...]  # positions, in rank order
    level: int
    tokens: int
    dropped_for_budget: int
    over_budget: bool
    search_added: bool


def _fit(
    index: ToolIndex,
    order: Sequence[int],
    pinned: Sequence[int],
    slots: int,
    budget: int,
    search_cost: int | None,
    pool: int | None = None,
) -> _Fit:
    """Fit pinned plus top-ranked tools into the budget, shortening only as far as needed.

    Levels 0 and 1 fill the slots from the top and fail as soon as one tool doesn't fit.
    Level 2 skips tools that don't fit, so one huge tool can't push out the small ones.
    `search_cost` is None when no virtual search_tools may be added. `pool` is how many
    candidates exist in all (default: the length of `order`), to tell whether any are left out.
    """
    pool = len(order) if pool is None else pool
    has_unnamed = any(not t.name for t in index.tools)
    take = min(slots, len(order))
    for level in (0, 1):
        search_added = search_cost is not None and (pool > take or has_unnamed)
        used = (search_cost if search_added and search_cost else 0) + sum(
            index.form(p, level)[1] for p in pinned
        )
        if used > budget:
            continue
        chosen: list[int] = []
        for p in order[:take]:
            cost = index.form(p, level)[1]
            if used + cost > budget:
                break
            used += cost
            chosen.append(p)
        if len(chosen) == take:
            return _Fit(tuple(chosen), level, used, 0, False, search_added)

    reserve = search_cost or 0
    used = reserve + sum(index.form(p, 2)[1] for p in pinned)
    chosen = []
    # Look past the slots for smaller tools, but not down the whole list: shortening every
    # tool of a 1,000-tool catalog cost ~120 ms when the budget ran out early.
    for p in order[: slots * LEVEL_TWO_WINDOW]:
        if len(chosen) >= slots:
            break
        cost = index.form(p, 2)[1]
        if used + cost <= budget:
            used += cost
            chosen.append(p)
    search_added = search_cost is not None and (len(chosen) < pool or has_unnamed)
    if search_cost is not None and not search_added:
        used -= reserve
    return _Fit(tuple(chosen), 2, used, take - len(chosen), used > budget, search_added)


def _prepare(
    raw_tools: Sequence[Any],
    config: RoutingConfig,
    cache: ToolIndexCache,
    counter: TokenCounter,
) -> tuple[ToolIndex, int]:
    if not config.deny:  # nothing to drop: skip a parse of every tool
        return cache.get(raw_tools, counter), 0
    parsed = parse_tools(raw_tools)
    kept = drop_denied(parsed, config.deny)
    return cache.get([t.raw for t in kept], counter), len(parsed) - len(kept)


def _pinned(index: ToolIndex, config: RoutingConfig, tool_choice: Any) -> list[int]:
    forced = tool_choice_name(tool_choice)
    return [
        t.position
        for t in index.tools
        if t.name
        and (matches_any(t.name, config.always_on) or t.name in (forced, SEARCH_TOOL_NAME))
    ]


def _finish(
    index: ToolIndex,
    config: RoutingConfig,
    counter: TokenCounter,
    pinned: Sequence[int],
    order: Sequence[int],
    explanation: dict[str, Any],
    *,
    offer_search: bool = True,
    flat_order: Sequence[int] | None = None,
    pool: int | None = None,
) -> Selection:
    app_search = any(t.name == SEARCH_TOOL_NAME for t in index.tools)
    may_add_search = (
        offer_search and not app_search and not matches_any(SEARCH_TOOL_NAME, config.deny)
    )
    search_cost = counter.count_tool(search_tool_definition()) if may_add_search else None
    budget = config.tool_budget
    slots = max(0, config.max_tools - len(pinned))
    fit = _fit(index, order, pinned, slots, budget, search_cost, pool)
    if flat_order is not None:
        fallback = False
        if len(pinned) + len(fit.chosen) < config.min_tools:
            flat_fit = _fit(index, flat_order, pinned, slots, budget, search_cost)
            if len(flat_fit.chosen) > len(fit.chosen):
                fit, fallback = flat_fit, True
        explanation["min_tools_fallback"] = fallback

    positions = sorted([*pinned, *fit.chosen])  # the app's original order
    tools: list[Any] = [index.form(p, fit.level)[0] for p in positions]
    if fit.search_added:
        tools.append(search_tool_definition())
    explanation |= {
        "chosen": tuple(index.tools[p].name for p in fit.chosen),
        "pinned": len(pinned),
        "dropped_for_budget": fit.dropped_for_budget,
        "shorten_level": fit.level,
        "tokens": fit.tokens,
        "budget": budget,
        "over_budget": fit.over_budget,
        "search_tool_added": fit.search_added,
        "app_search_tool": app_search,
    }
    is_trimmed = fit.level > 0 or len(positions) < len(index.tools)
    return Selection(tuple(tools), is_trimmed, MappingProxyType(explanation))


def _two_step_order(
    index: ToolIndex, candidates: Sequence[int], scores: Sequence[float], choice: CategoryChoice
) -> list[int]:
    rank: dict[int, int] = {}
    for cat in choice.categories:
        members = sorted(
            (p for p in candidates if cat in index.categories[p]), key=lambda p: (-scores[p], p)
        )
        for i, p in enumerate(members):
            rank[p] = min(rank.get(p, i), i)
    # In a chosen category first, then score, then rank within its category (so ties
    # alternate between the two chosen categories), then original position.
    return sorted(candidates, key=lambda p: (p not in rank, -scores[p], rank.get(p, 0), p))


def select_tools(
    raw_tools: Sequence[Any],
    messages: Sequence[Any],
    config: RoutingConfig,
    cache: ToolIndexCache,
    counter: TokenCounter,
    tool_choice: Any = None,
) -> Selection:
    """Choose which tools to forward. Deterministic; never mutates its inputs."""
    check_tool_choice(tool_choice, config.deny)
    if not raw_tools:
        return Selection((), False, MappingProxyType({"strategy": "no_tools", "denied": 0}))
    if not config.routing_enabled:
        parsed = parse_tools(raw_tools)
        kept = drop_denied(parsed, config.deny)
        explanation = {"strategy": "disabled", "denied": len(parsed) - len(kept)}
        return Selection(tuple(t.raw for t in kept), False, MappingProxyType(explanation))

    index, denied = _prepare(raw_tools, config, cache, counter)
    total = sum(index.token_counts)
    if len(index.tools) <= config.max_tools and total <= config.tool_budget:
        explanation = {
            "strategy": "pass_through", "denied": denied, "tokens": total,
            "budget": config.tool_budget,
        }  # fmt: skip
        return Selection(tuple(t.raw for t in index.tools), False, MappingProxyType(explanation))

    latest = tokenize(latest_user_text(messages))
    scores = index.tool_scores(latest)  # history steers categories, not the tool ranking
    pinned = _pinned(index, config, tool_choice)
    candidates = [t.position for t in index.tools if t.name and t.position not in pinned]
    flat_order = sorted(candidates, key=lambda p: (-scores[p], p))
    explanation: dict[str, Any] = {
        "strategy": config.strategy, "denied": denied, "candidates": len(candidates),
        "tokens_in": total,
    }  # fmt: skip

    if config.strategy == "flat":
        return _finish(index, config, counter, pinned, flat_order, explanation)

    choice = choose_categories(
        index, candidates, latest + latest, routing_query(messages, config.history_turns), config
    )
    explanation |= {
        "categories": choice.categories,
        "confidence": round(choice.confidence, 4),
        "mode": choice.mode,
    }
    order = flat_order if choice is FLAT else _two_step_order(index, candidates, scores, choice)
    return _finish(index, config, counter, pinned, order, explanation, flat_order=flat_order)


def search_selection(
    raw_tools: Sequence[Any],
    query: str | None,
    previous: Selection,
    config: RoutingConfig,
    cache: ToolIndexCache,
    counter: TokenCounter,
    tool_choice: Any = None,
    *,
    offer_search: bool = True,
) -> tuple[Selection, tuple[str, ...]]:
    """Answer a search_tools call: rank the request's non-denied tools against `query`, put
    the matches first and earlier picks after them in their old order, then fit the budget
    again (the lowest-ranked earlier picks drop out first). A None query finds nothing.

    Returns the new selection and the names of matches it offers. With `offer_search`
    False the virtual search_tools is left out, so the model has to answer.
    """
    index, denied = _prepare(raw_tools, config, cache, counter)
    pinned = _pinned(index, config, tool_choice)
    candidates = [t.position for t in index.tools if t.name and t.position not in pinned]
    slots = max(0, config.max_tools - len(pinned))
    found: list[int] = []
    if query is not None:
        scores = index.tool_scores(tokenize(query))
        hits = [p for p in candidates if scores[p] > 0]
        found = sorted(hits, key=lambda p: (-scores[p], p))[:slots]
    by_name = {t.name: t.position for t in index.tools if t.name}
    earlier = [by_name[n] for n in previous.explanation.get("chosen", ()) if n in by_name]
    order = found + [p for p in earlier if p not in found]
    explanation: dict[str, Any] = {
        "strategy": "search", "denied": denied, "candidates": len(candidates),
    }  # fmt: skip
    selection = _finish(
        index, config, counter, pinned, order, explanation,
        offer_search=offer_search, pool=len(candidates),
    )  # fmt: skip
    offered = set(selection.explanation["chosen"])
    return selection, tuple(index.tools[p].name for p in found if index.tools[p].name in offered)
