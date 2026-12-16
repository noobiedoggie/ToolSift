"""Unit tests for the routing modules, one rule per test."""

from __future__ import annotations

import copy
import math

import pytest

from tests.conftest import LONG, big_catalog, make_tool, names, user
from toolsift.errors import ConfigError, DeniedToolError
from toolsift.routing import (
    RoutingConfig,
    TokenCounter,
    ToolIndexCache,
    parse_search_query,
    parse_tools,
    search_tool_definition,
    select_tools,
    shorten_tool,
)
from toolsift.routing.bm25 import Bm25
from toolsift.routing.categories import (
    CATEGORIES,
    assign_categories,
    keyword_scores,
    server_categories,
    server_prefix,
)
from toolsift.routing.index import cache_key
from toolsift.routing.query import latest_user_text, routing_query
from toolsift.routing.rules import check_tool_choice, tool_choice_name
from toolsift.routing.shorten import first_sentence, truncate
from toolsift.routing.tokenize import tokenize

# --- tokenizer ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("createIssue", ["create", "issue"]),
        ("HTTPRequest", ["http", "request"]),
        ("URLs", ["urls"]),
        ("3D", ["3d"]),
        ("v2Request", ["v2", "request"]),
        ("mcp__github__create_issue", ["mcp", "github", "create", "issue"]),
        ("Do it for the other one too, now", []),
        ("Ünïcode café", ["ünïcode", "café"]),
    ],
)
def test_tokenize(text: str, expected: list[str]) -> None:
    assert tokenize(text) == expected


# --- bm25 --------------------------------------------------------------------------------


def test_bm25_zeros_on_empty_corpus_and_query() -> None:
    assert Bm25([[], []]).scores(["x"]) == [0.0, 0.0]
    assert Bm25([["a"], ["b"]]).scores([]) == [0.0, 0.0]
    assert Bm25([]).scores(["a"]) == []


def test_bm25_scores_in_document_order() -> None:
    scores = Bm25([["git", "commit"], ["read", "file"]]).scores(["file"])
    assert scores[0] == 0 and scores[1] > 0


# --- budget ------------------------------------------------------------------------------


def test_default_budget_is_1105() -> None:
    assert RoutingConfig().tool_budget == 1105


def test_count_tool_handles_lone_surrogates(counter: TokenCounter) -> None:
    assert counter.count_tool(make_tool("x", "bad \udc80 text")) > 0


# --- config validation -------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"context_length": 255},
        {"context_length": True},
        {"max_tools": 8.0},
        {"budget_share": 0},
        {"budget_share": 1.5},
        {"budget_share": math.nan},
        {"context_length": 1000, "budget_share": 0.1},  # budget under 128
        {"min_tools": 0},
        {"max_tools": 2, "min_tools": 3},
        {"history_turns": -1},
        {"strategy": "magic"},
        {"category_threshold": 0.4},
        {"category_min_score": -1.0},
        {"category_min_score": math.inf},
        {"always_on": ["a"]},
        {"deny": ("a", 1)},
        {"routing_enabled": 1},
    ],
)
def test_config_rejects(kwargs: dict[str, object]) -> None:
    with pytest.raises(ConfigError) as err:
        RoutingConfig(**kwargs)  # type: ignore[arg-type]
    assert err.value.hint


# --- parsing and categories --------------------------------------------------------------


def test_parse_never_raises() -> None:
    tools = parse_tools([None, 5, {"function": "x"}, {"function": {"name": 3}}, make_tool("ok")])
    assert [t.name for t in tools] == ["", "", "", "", "ok"]
    assert [t.position for t in tools] == [0, 1, 2, 3, 4]


@pytest.mark.parametrize(
    ("name", "prefix"),
    [
        ("mcp__github__create_issue", "github"),
        ("mcp-server-git__x", "git"),
        ("brave_search__web", "brave-search"),
        ("plain_name", None),
        ("mcp__only", None),
        ("server__", None),
    ],
)
def test_server_prefix(name: str, prefix: str | None) -> None:
    assert server_prefix(name) == prefix


def test_server_lookup_tries_suffixes() -> None:
    assert server_categories("claude-ai-gmail") == ("email",)
    assert server_categories("unknown-thing") is None


def test_known_server_overrides_keywords() -> None:
    tool = parse_tools([make_tool("github__send_email", "Send an email")])[0]
    assert assign_categories(tool) == ("git", "code")


def test_keyword_category_and_fallback() -> None:
    mail, odd = parse_tools(
        [make_tool("send_email", "Send an email to recipients"), make_tool("zzz", "qqq")]
    )
    assert assign_categories(mail)[0] == "email"
    assert assign_categories(odd) == ("other",)


def test_keyword_table_matches_a_real_query() -> None:
    words = ["git", "commit", "file", "file", "zzz"]
    expected = Bm25([c.keywords for c in CATEGORIES]).scores(words)
    assert keyword_scores(words) == pytest.approx(expected)


# --- cache -------------------------------------------------------------------------------


def test_cache_key_keeps_order_and_key_order() -> None:
    a, b = make_tool("a"), make_tool("b")
    assert cache_key([a, b]) != cache_key([b, a])
    swapped = {"function": a["function"], "type": "function"}
    assert cache_key([a]) != cache_key([swapped])
    assert cache_key([make_tool("x\udc80")])  # lone surrogates don't crash


def test_cache_reuses_and_evicts(counter: TokenCounter) -> None:
    cache = ToolIndexCache(max_entries=2)
    first = cache.get([make_tool("a")], counter)
    assert cache.get([make_tool("a")], counter) is first
    cache.get([make_tool("b")], counter)
    cache.get([make_tool("c")], counter)
    assert len(cache) == 2
    assert cache.get([make_tool("a")], counter) is not first


# --- query -------------------------------------------------------------------------------


def test_query_uses_user_messages_and_text_parts() -> None:
    messages = [
        {"role": "system", "content": "system words"},
        user("first request"),
        {"role": "assistant", "content": "assistant words"},
        {"role": "user", "content": [{"type": "text", "text": "newest"}, {"type": "image_url"}]},
    ]
    assert latest_user_text(messages) == "newest"
    assert routing_query(messages, 3) == ["newest", "newest", "first", "request"]
    assert routing_query(messages, 0) == ["newest", "newest"]
    assert latest_user_text([]) == ""


# --- rules -------------------------------------------------------------------------------


def test_tool_choice_both_shapes() -> None:
    assert tool_choice_name({"function": {"name": "x"}}) == "x"
    assert tool_choice_name({"name": "y"}) == "y"
    assert tool_choice_name("auto") is None


def test_r7_3_tool_choice_denied_raises(counter: TokenCounter, cache: ToolIndexCache) -> None:
    config = RoutingConfig(deny=("secret_*",))
    with pytest.raises(DeniedToolError):
        check_tool_choice({"type": "function", "function": {"name": "secret_x"}}, config.deny)
    with pytest.raises(DeniedToolError):  # even when the tool isn't in the request
        select_tools([make_tool("a")], [], config, cache, counter, {"name": "secret_x"})


def test_deny_is_case_sensitive_glob(counter: TokenCounter, cache: ToolIndexCache) -> None:
    tools = [make_tool("github__a"), make_tool("GitHub__b"), make_tool("x")]
    sel = select_tools(tools, [], RoutingConfig(deny=("github__*",)), cache, counter)
    assert names(sel.tools) == ["GitHub__b", "x"]


def test_deny_drops_unnamed_entries(counter: TokenCounter, cache: ToolIndexCache) -> None:
    tools = [make_tool("a"), {"type": "function"}]
    assert len(select_tools(tools, [], RoutingConfig(), cache, counter).tools) == 2
    sel = select_tools(tools, [], RoutingConfig(deny=("zzz",)), cache, counter)
    assert names(sel.tools) == ["a"]


def test_deny_beats_always_on(counter: TokenCounter, cache: ToolIndexCache) -> None:
    config = RoutingConfig(always_on=("slack__*",), deny=("slack__post_message",))
    sel = select_tools(big_catalog(), [user("post to slack")], config, cache, counter)
    assert "slack__post_message" not in names(sel.tools)


# --- shortening --------------------------------------------------------------------------


def test_first_sentence_keeps_abbreviations() -> None:
    assert first_sentence("Use e.g. this. Then that.") == "Use e.g. this."
    assert first_sentence("one. two") == "one. two"


def test_truncate_cuts_at_word_boundary() -> None:
    out = truncate("word " * 40, 80)
    assert len(out) <= 80 and out.endswith("…") and not out.endswith(" …")
    assert truncate("x" * 100, 10) == "x" * 9 + "…"
    assert truncate("  short", 80) == "  short"


def test_shorten_levels_and_no_mutation() -> None:
    raw = make_tool("t", "First sentence here. " + LONG, path=LONG)
    params = raw["function"]["parameters"]
    params["properties"]["path"]["enum"] = ["a", "b"]
    params["properties"]["description"] = {"type": "string", "description": "A param."}
    params["required"].append("description")
    before = copy.deepcopy(raw)
    one, two = shorten_tool(raw, 1), shorten_tool(raw, 2)
    assert raw == before
    assert one["function"]["description"] == "First sentence here."
    props1 = one["function"]["parameters"]["properties"]
    assert len(props1["path"]["description"]) <= 80 and props1["path"]["enum"] == ["a", "b"]
    props2 = two["function"]["parameters"]["properties"]
    assert "description" not in props2["path"]
    assert "description" in props2  # the parameter named "description" survives
    assert two["function"]["parameters"]["required"] == ["path", "description"]


def test_shorten_walks_nested_schemas() -> None:
    raw = make_tool("t", "x")
    raw["function"]["parameters"]["properties"]["deep"] = {
        "anyOf": [{"type": "object", "properties": {"z": {"description": LONG}}}],
        "items": {"description": LONG},
        "$defs": {"d": {"description": LONG}},
    }
    two = shorten_tool(raw, 2)
    deep = two["function"]["parameters"]["properties"]["deep"]
    assert deep["anyOf"][0]["properties"]["z"] == {}
    assert deep["items"] == {} and deep["$defs"]["d"] == {}
    one = shorten_tool(raw, 1)
    assert len(one["function"]["parameters"]["properties"]["deep"]["items"]["description"]) <= 80


# --- virtual search tool ------------------------------------------------------------------


def test_search_definition_is_a_fresh_copy() -> None:
    a = search_tool_definition()
    a["function"]["name"] = "changed"
    assert search_tool_definition()["function"]["name"] == "search_tools"


@pytest.mark.parametrize(
    ("args", "expected"),
    [
        ('{"query": "make an issue"}', "make an issue"),
        ({"query": "x"}, "x"),
        ('{"query": ""}', None),
        ('{"query": "x", "extra": 1}', None),
        ('{"q": "x"}', None),
        ("not json", None),
        ('{"query": 5}', None),
        ({"query": "x" * 501}, None),
    ],
)
def test_parse_search_query(args: object, expected: str | None) -> None:
    assert parse_search_query(args) == expected
