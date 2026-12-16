"""Deterministic tool routing: a pure library with no I/O and no mutable global state.

(tiktoken downloads its encoding the first time a TokenCounter counts.)
"""

from toolsift.routing.budget import TokenCounter, compact_json, tool_budget
from toolsift.routing.categories import CATEGORIES, SERVER_CATEGORIES, assign_categories
from toolsift.routing.index import ToolIndex, ToolIndexCache, parse_tools
from toolsift.routing.models import SAFETY_MARGIN, RoutingConfig, Selection, Tool
from toolsift.routing.rules import check_tool_choice, drop_denied, matches_any
from toolsift.routing.select import search_selection, select_tools
from toolsift.routing.shorten import shorten_tool
from toolsift.routing.virtual import (
    SEARCH_QUERY_MAX_CHARS,
    SEARCH_TOOL_NAME,
    parse_search_query,
    search_tool_definition,
)

__all__ = [
    "CATEGORIES",
    "SAFETY_MARGIN",
    "SEARCH_QUERY_MAX_CHARS",
    "SEARCH_TOOL_NAME",
    "SERVER_CATEGORIES",
    "RoutingConfig",
    "Selection",
    "TokenCounter",
    "Tool",
    "ToolIndex",
    "ToolIndexCache",
    "assign_categories",
    "check_tool_choice",
    "compact_json",
    "drop_denied",
    "matches_any",
    "parse_search_query",
    "parse_tools",
    "search_selection",
    "search_tool_definition",
    "select_tools",
    "shorten_tool",
    "tool_budget",
]
