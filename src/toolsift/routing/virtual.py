"""The virtual search_tools tool: the model's way back to tools that were left out."""

from __future__ import annotations

import json
from typing import Any, cast

SEARCH_TOOL_NAME = "search_tools"
SEARCH_QUERY_MAX_CHARS = 500


def search_tool_definition() -> dict[str, Any]:
    """A fresh copy each time, so no caller can change a shared definition."""
    return {
        "type": "function",
        "function": {
            "name": SEARCH_TOOL_NAME,
            "description": (
                "Find more tools. Only some tools are shown; call this with a short description "
                "of what you need to get matching tools."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "What the tool should do, e.g. 'create a GitHub issue'.",
                        "maxLength": SEARCH_QUERY_MAX_CHARS,
                    }
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    }


def parse_search_query(arguments: Any) -> str | None:
    """The query from a search_tools call's JSON arguments: exactly {query: non-empty string
    of at most 500 characters}. Anything else is malformed and gets None."""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except ValueError:
            return None
    if not isinstance(arguments, dict):
        return None
    args = cast(dict[str, Any], arguments)
    if set(args) != {"query"}:
        return None
    query = args["query"]
    if not isinstance(query, str) or not query.strip() or len(query) > SEARCH_QUERY_MAX_CHARS:
        return None
    return query
