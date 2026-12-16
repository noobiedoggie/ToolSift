from __future__ import annotations

from typing import Any

import pytest

from toolsift.routing import TokenCounter, ToolIndexCache


def make_tool(name: str, description: str = "", **params: str) -> dict[str, Any]:
    props = {k: {"type": "string", "description": v} for k, v in params.items()}
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": props, "required": list(props)},
        },
    }


def user(text: str) -> dict[str, Any]:
    return {"role": "user", "content": text}


def names(tools: Any) -> list[str]:
    return [t["function"]["name"] for t in tools]


@pytest.fixture(scope="session")
def counter() -> TokenCounter:
    return TokenCounter()


@pytest.fixture
def cache() -> ToolIndexCache:
    return ToolIndexCache()


LONG = "This parameter controls an important aspect of how the operation behaves. " * 4


def big_catalog(n: int = 40) -> list[dict[str, Any]]:
    """A catalog well over the default budget, spread over several servers."""
    base = [
        ("filesystem__read_file", "Read the complete contents of a file from disk.", "path"),
        ("filesystem__write_file", "Create a new file or overwrite an existing one.", "path"),
        ("git__git_commit", "Record staged changes to the repository.", "message"),
        ("github__create_issue", "Create a new issue in a GitHub repository.", "title"),
        ("slack__post_message", "Post a message to a Slack channel.", "channel"),
        ("brave-search__web_search", "Search the internet with Brave.", "query"),
        ("time__get_current_time", "Get the current time in a timezone.", "timezone"),
        ("memory__create_entities", "Create entities in the knowledge graph.", "entities"),
        ("fetch__fetch", "Fetch a URL and return the page as markdown.", "url"),
        ("notionapi__create_page", "Create a page in a Notion workspace.", "parent"),
    ]
    out = []
    for i in range(n):
        name, desc, param = base[i % len(base)]
        suffix = "" if i < len(base) else f"_{i}"
        out.append(make_tool(name + suffix, desc + " " + LONG, **{param: LONG}))
    return out
