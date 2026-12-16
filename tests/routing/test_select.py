"""Behaviour of select_tools and search_selection."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tests.conftest import LONG, big_catalog, make_tool, names, user
from toolsift.routing import (
    RoutingConfig,
    TokenCounter,
    ToolIndexCache,
    search_selection,
    select_tools,
)
from toolsift.routing.select import (  # pyright: ignore[reportPrivateUsage]
    _finish,
    _fit,
)
from toolsift.routing.two_step import choose


def test_no_tools(counter: TokenCounter, cache: ToolIndexCache) -> None:
    sel = select_tools([], [user("hi")], RoutingConfig(), cache, counter)
    assert sel.tools == () and sel.explanation["strategy"] == "no_tools"


def test_pass_through_keeps_objects(counter: TokenCounter, cache: ToolIndexCache) -> None:
    tools = [make_tool("a", "x"), make_tool("b", "y")]
    sel = select_tools(tools, [user("hi")], RoutingConfig(), cache, counter)
    assert sel.explanation["strategy"] == "pass_through"
    assert all(a is b for a, b in zip(sel.tools, tools, strict=True))
    assert not sel.is_trimmed


def test_disabled_forwards_untouched(counter: TokenCounter, cache: ToolIndexCache) -> None:
    tools = big_catalog()
    sel = select_tools(tools, [user("x")], RoutingConfig(routing_enabled=False), cache, counter)
    assert list(sel.tools) == tools and sel.explanation["strategy"] == "disabled"


def test_two_step_finds_the_right_tool(counter: TokenCounter, cache: ToolIndexCache) -> None:
    msgs = [user("Open a GitHub issue about the login crash")]
    sel = select_tools(big_catalog(), msgs, RoutingConfig(), cache, counter)
    assert "github__create_issue" in names(sel.tools)
    assert names(sel.tools)[-1] == "search_tools"
    assert sel.explanation["categories"][0] == "git"
    assert len(sel.tools) <= 9 and sel.is_trimmed


def test_chosen_tools_keep_original_order(counter: TokenCounter, cache: ToolIndexCache) -> None:
    tools = big_catalog()
    sel = select_tools(tools, [user("read the file")], RoutingConfig(), cache, counter)
    order = {n: i for i, n in enumerate(names(tools))}
    picked = [order[n] for n in names(sel.tools) if n != "search_tools"]
    assert picked == sorted(picked)


def test_follow_up_widens_to_earlier_category(counter: TokenCounter, cache: ToolIndexCache) -> None:
    msgs = [user("post the release notes to the slack channel"), user("now email it")]
    sel = select_tools(big_catalog(), msgs, RoutingConfig(), cache, counter)
    assert sel.explanation["mode"] in ("top1", "top2")
    no_history = select_tools(big_catalog(), msgs, RoutingConfig(history_turns=0), cache, counter)
    assert "chat" not in no_history.explanation["categories"]


def test_always_on_and_tool_choice_are_pinned(counter: TokenCounter, cache: ToolIndexCache) -> None:
    config = RoutingConfig(always_on=("time__*",))
    choice = {"type": "function", "function": {"name": "memory__create_entities"}}
    sel = select_tools(big_catalog(), [user("open a github issue")], config, cache, counter, choice)
    got = names(sel.tools)
    assert "memory__create_entities" in got and "time__get_current_time" in got
    assert sel.explanation["pinned"] >= 2


def test_app_search_tool_is_kept_and_no_virtual(
    counter: TokenCounter, cache: ToolIndexCache
) -> None:
    tools = [*big_catalog(), make_tool("search_tools", "the app's own")]
    sel = select_tools(tools, [user("read a file")], RoutingConfig(), cache, counter)
    got = names(sel.tools)
    assert got.count("search_tools") == 1
    assert sel.tools[got.index("search_tools")] is tools[-1]
    assert sel.explanation["app_search_tool"] and not sel.explanation["search_tool_added"]


def test_denied_search_name_adds_no_virtual(counter: TokenCounter, cache: ToolIndexCache) -> None:
    config = RoutingConfig(deny=("search_tools",))
    sel = select_tools(big_catalog(), [user("read a file")], config, cache, counter)
    assert "search_tools" not in names(sel.tools)


def test_level_two_skips_a_huge_tool(counter: TokenCounter, cache: ToolIndexCache) -> None:
    huge = make_tool(
        "filesystem__read_huge_file", "read file", **{f"p{i}": "x" for i in range(120)}
    )
    tools = [huge, *big_catalog(20)]
    sel = select_tools(tools, [user("read file")], RoutingConfig(), cache, counter)
    assert "filesystem__read_huge_file" not in names(sel.tools)
    assert sel.explanation["shorten_level"] == 2
    assert sel.explanation["tokens"] <= sel.explanation["budget"]
    assert len(sel.tools) > 3


def test_pinned_over_budget_is_sent_anyway(counter: TokenCounter, cache: ToolIndexCache) -> None:
    huge = make_tool("must_have", "x " + LONG * 40, **{f"p{i}": "x" for i in range(200)})
    config = RoutingConfig(always_on=("must_have",))
    sel = select_tools([huge, *big_catalog()], [user("x")], config, cache, counter)
    assert "must_have" in names(sel.tools) and sel.explanation["over_budget"]


def test_min_tools_fallback_uses_flat_order(counter: TokenCounter, cache: ToolIndexCache) -> None:
    # A huge in-category tool first leaves room for only one more; flat order fits more.
    huge = make_tool("filesystem__big", "x", **{f"p{i}": "x" for i in range(80)})
    small = [make_tool(f"t{i}", "x", **{f"q{j}": "x" for j in range(10)}) for i in range(10)]
    index = cache.get([huge, *small], counter)
    config = RoutingConfig()
    category_order = list(range(11))
    flat_order = [*range(1, 11), 0]
    assert len(_fit(index, category_order, [], 8, config.tool_budget, 60).chosen) < 3
    explanation: dict[str, object] = {}
    sel = _finish(index, config, counter, [], category_order, explanation, flat_order=flat_order)
    assert sel.explanation["min_tools_fallback"] is True
    assert "filesystem__big" not in names(sel.tools) and len(sel.tools) > 3


def test_choose_modes() -> None:
    config = RoutingConfig()
    zeros = [0.0] * 13
    assert choose(zeros, config).mode == "flat"
    clear = [0.0] * 13
    clear[2] = 3.0
    assert choose(clear, config).categories == ("git",)
    close = [0.0] * 13
    close[1], close[2] = 1.0, 0.9
    assert choose(close, config).categories == ("files", "git")
    assert choose(close, RoutingConfig(category_min_score=5)).mode == "flat"


def test_search_selection_puts_matches_first(counter: TokenCounter, cache: ToolIndexCache) -> None:
    tools = big_catalog()
    config = RoutingConfig()
    first = select_tools(tools, [user("read a file")], config, cache, counter)
    assert "slack__post_message" not in names(first.tools)
    sel, found = search_selection(tools, "post a slack message", first, config, cache, counter)
    assert "slack__post_message" in found and "slack__post_message" in names(sel.tools)
    assert names(sel.tools)[-1] == "search_tools"
    last, _ = search_selection(
        tools, "post a slack message", first, config, cache, counter, offer_search=False
    )
    assert "search_tools" not in names(last.tools)


def test_search_selection_malformed_finds_nothing(
    counter: TokenCounter, cache: ToolIndexCache
) -> None:
    tools = big_catalog()
    first = select_tools(tools, [user("read a file")], RoutingConfig(), cache, counter)
    sel, found = search_selection(tools, None, first, RoutingConfig(), cache, counter)
    assert found == ()
    assert set(names(sel.tools)) == set(names(first.tools))


CATALOG_1000 = Path(__file__).parents[2] / "bench" / "data" / "catalog_1000.json"


@pytest.mark.parametrize(
    ("prompt", "category", "tool"),
    [
        ("What time is it in Tokyo right now?", "system", "time__get_current_time"),
        ("Send an email to bob@example.com saying the report is ready", "email",
         "google-workspace__send_gmail_message"),
    ],
)  # fmt: skip
def test_categories_on_a_thousand_tools(
    prompt: str, category: str, tool: str, counter: TokenCounter, cache: ToolIndexCache
) -> None:
    # Regression: BM25 over one giant document per category picked 3d/chat for these.
    tools = json.loads(CATALOG_1000.read_text(encoding="utf-8"))
    sel = select_tools(tools, [user(prompt)], RoutingConfig(), cache, counter)
    assert sel.explanation["categories"][0] == category
    assert tool in names(sel.tools)
