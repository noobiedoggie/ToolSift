"""Shorten description text only. Names, types, required, enums and defaults stay identical."""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping, MutableMapping
from typing import Any, cast

ELLIPSIS = "…"
# A sentence ends at . ! or ? followed by whitespace and a capital, so "e.g. this" stays whole.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z])")

# level -> (tool description limit, parameter description limit; None removes them)
LIMITS: dict[int, tuple[int, int | None]] = {1: (160, 80), 2: (80, None)}

_SCHEMA_MAPS = ("properties", "patternProperties", "definitions", "$defs")
_SCHEMA_LISTS = ("anyOf", "oneOf", "allOf", "prefixItems")
_SCHEMA_ONE = (
    "items", "additionalItems", "additionalProperties", "not", "if", "then", "else", "contains",
)  # fmt: skip


def first_sentence(text: str) -> str:
    return _SENTENCE_END.split(text, maxsplit=1)[0]


def truncate(text: str, limit: int) -> str:
    """Cut to `limit` characters including the ellipsis, at a word boundary when one is
    in the second half. Leading spaces are kept: stripping them can add tokens."""
    if len(text) <= limit:
        return text
    cut = text[: limit - 1]
    space = cut.rfind(" ")
    if space >= limit // 2:
        cut = cut[:space]
    return cut + ELLIPSIS


def _walk(schema: Any, param_limit: int | None) -> None:
    """Shorten or remove `description` in a JSON schema and all its sub-schemas, in place."""
    if not isinstance(schema, MutableMapping):
        return
    node = cast(MutableMapping[str, Any], schema)
    desc = node.get("description")
    if isinstance(desc, str):
        if param_limit is None:
            del node["description"]
        else:
            node["description"] = truncate(desc, param_limit)
    for key in _SCHEMA_MAPS:  # keys here are names: a parameter called "description" survives
        sub = node.get(key)
        if isinstance(sub, MutableMapping):
            for value in cast(MutableMapping[str, Any], sub).values():
                _walk(value, param_limit)
    for key in _SCHEMA_LISTS:
        sub = node.get(key)
        if isinstance(sub, list):
            for value in cast(list[Any], sub):
                _walk(value, param_limit)
    for key in _SCHEMA_ONE:
        sub = node.get(key)
        if isinstance(sub, list):  # old-style tuple "items"
            for value in cast(list[Any], sub):
                _walk(value, param_limit)
        else:
            _walk(sub, param_limit)


def shorten_tool(raw: Any, level: int) -> Any:
    """A shortened copy of an OpenAI tool definition; the input is never mutated."""
    tool_limit, param_limit = LIMITS[level]
    short: Any = copy.deepcopy(raw)
    holder: object = short  # narrowed below; `short` itself is returned as-is
    fn = cast(Mapping[str, Any], holder).get("function") if isinstance(holder, Mapping) else None
    if isinstance(fn, MutableMapping):
        fn = cast(MutableMapping[str, Any], fn)
        desc = fn.get("description")
        if isinstance(desc, str):
            fn["description"] = truncate(first_sentence(desc), tool_limit)
        _walk(fn.get("parameters"), param_limit)
    return short
