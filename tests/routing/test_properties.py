"""Hypothesis property tests for the routing invariants CP1-CP5, CP7 and CP8."""

from __future__ import annotations

import copy
from typing import Any

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from toolsift.routing import (
    SEARCH_TOOL_NAME,
    RoutingConfig,
    TokenCounter,
    ToolIndexCache,
    matches_any,
    search_tool_definition,
    select_tools,
)

COUNTER = TokenCounter()
WORDS = [
    "read", "file", "git", "commit", "issue", "email", "send", "slack", "channel", "search",
    "web", "page", "notion", "sql", "table", "time", "shell", "mesh", "tomorrow", "meeting",
]  # fmt: skip
PREFIXES = ["filesystem__", "github__", "slack__", "mcp__time__", "x__", "", "brave_search__"]

word_text = st.lists(st.sampled_from(WORDS), max_size=12).map(" ".join)
desc_text = st.one_of(word_text, st.text(max_size=300))
names = st.builds(lambda p, w: p + w, st.sampled_from(PREFIXES), st.sampled_from(WORDS))


@st.composite
def tools(draw: st.DrawFn) -> Any:
    kind = draw(st.integers(0, 12))
    if kind == 0:
        return draw(st.sampled_from([None, 3, "x", {}, {"function": "x"}, {"function": {}}]))
    params = draw(st.dictionaries(st.sampled_from([*WORDS, "description"]), desc_text, max_size=6))
    props: dict[str, Any] = {k: {"type": "string", "description": v} for k, v in params.items()}
    if draw(st.booleans()):
        props["nested"] = {
            "type": "array",
            "items": {"type": "object", "description": draw(desc_text), "properties": {}},
        }
    return {
        "type": "function",
        "function": {
            "name": draw(st.one_of(names, st.just(SEARCH_TOOL_NAME))) if kind == 1 else draw(names),
            "description": draw(desc_text),
            "parameters": {"type": "object", "properties": props, "required": sorted(params)},
        },
    }


@st.composite
def configs(draw: st.DrawFn) -> RoutingConfig:
    min_tools = draw(st.integers(1, 4))
    return RoutingConfig(
        context_length=draw(st.sampled_from([2048, 4096, 8192, 32768])),
        min_tools=min_tools,
        max_tools=draw(st.integers(min_tools, 10)),
        always_on=tuple(draw(st.lists(names, max_size=2))),
        deny=tuple(draw(st.lists(st.one_of(names, st.just("github__*")), max_size=2))),
        history_turns=draw(st.integers(0, 3)),
        strategy=draw(st.sampled_from(["two_step", "flat"])),
        category_threshold=draw(st.floats(0.5, 1.0)),
    )


messages = st.lists(
    st.builds(
        lambda r, t: {"role": r, "content": t}, st.sampled_from(["user", "assistant"]), word_text
    ),
    max_size=5,
)
tool_choices = st.one_of(st.none(), st.just("auto"), names.map(lambda n: {"name": n}))

SETTINGS = settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])


def _name(raw: Any) -> str | None:
    try:
        name = raw["function"]["name"]
    except (TypeError, KeyError):
        return None
    return name if isinstance(name, str) else None


def _without_descriptions(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            k: _without_descriptions(v)
            for k, v in value.items()
            if not (k == "description" and isinstance(v, str))
        }
    if isinstance(value, list):
        return [_without_descriptions(v) for v in value]
    return value


def _run(raw_tools: list[Any], msgs: list[Any], config: RoutingConfig, choice: Any) -> Any:
    choice_name = choice.get("name") if isinstance(choice, dict) else None
    if choice_name and matches_any(choice_name, config.deny):
        return None
    return select_tools(raw_tools, msgs, config, ToolIndexCache(), COUNTER, choice)


@SETTINGS
@given(st.lists(tools(), max_size=30), messages, configs(), tool_choices)
def test_cp_invariants(raw_tools: list[Any], msgs: list[Any], config: RoutingConfig, choice: Any):
    before = copy.deepcopy(raw_tools)
    sel = _run(raw_tools, msgs, config, choice)
    if sel is None:
        return
    assert raw_tools == before  # inputs are never mutated
    virtual = search_tool_definition()
    kept = [
        t
        for t in raw_tools
        if not config.deny or ((n := _name(t)) and not matches_any(n, config.deny))
    ]
    out = list(sel.tools)
    added_virtual = sel.explanation.get("search_tool_added", False)
    real = out[:-1] if added_virtual else out
    if added_virtual:
        assert out[-1] == virtual

    # CP1 + CP2: every forwarded tool comes from the request; only description text differs.
    for tool in real:
        matches = [
            t
            for t in raw_tools
            if t is tool or _without_descriptions(t) == _without_descriptions(tool)
        ]
        assert matches, tool
    # CP3: no denied tool, by any path.
    for tool in out:
        name = _name(tool)
        if config.deny:
            assert name is not None and not matches_any(name, config.deny)
    # CP4: nothing to trim means the deny-filtered list, unchanged, with no search_tools.
    if not raw_tools or sel.explanation["strategy"] == "pass_through":
        assert out == kept and not added_virtual
    # CP5: if tools were removed, search_tools is offered.
    if len(real) < len(kept) and not matches_any(SEARCH_TOOL_NAME, config.deny):
        assert any(_name(t) == SEARCH_TOOL_NAME for t in out)
    # CP7: within budget unless the pinned tools alone exceed it.
    if sel.explanation["strategy"] in ("two_step", "flat"):
        used = sum(COUNTER.count_tool(t) for t in out)
        assert used == sel.explanation["tokens"]
        if not sel.explanation["over_budget"]:
            assert used <= config.tool_budget
        assert len(real) <= max(config.max_tools, sel.explanation["pinned"])
    # CP8: identical input, identical selection.
    again = _run(raw_tools, msgs, config, choice)
    assert again.tools == sel.tools and dict(again.explanation) == dict(sel.explanation)
