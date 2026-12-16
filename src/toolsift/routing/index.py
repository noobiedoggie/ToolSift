"""Parse tools once, index them for BM25, and cache the index per distinct tool list."""

from __future__ import annotations

import hashlib
import json
import threading
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from typing import Any, cast

from toolsift.routing.bm25 import Bm25
from toolsift.routing.budget import TokenCounter
from toolsift.routing.categories import CATEGORY_NAMES, assign_categories, keyword_scores
from toolsift.routing.models import Tool
from toolsift.routing.shorten import shorten_tool
from toolsift.routing.tokenize import tokenize

CACHE_ENTRIES = 32


def _parse_one(entry: Any, position: int) -> Tool:
    if not isinstance(entry, Mapping):
        return Tool("", "", {}, entry, position)
    fn = cast(Mapping[str, Any], entry).get("function")
    if not isinstance(fn, Mapping):
        return Tool("", "", {}, entry, position)
    fn = cast(Mapping[str, Any], fn)
    name, description, parameters = fn.get("name"), fn.get("description"), fn.get("parameters")
    return Tool(
        name if isinstance(name, str) else "",
        description if isinstance(description, str) else "",
        cast(Mapping[str, Any], parameters) if isinstance(parameters, Mapping) else {},
        entry,
        position,
    )


def parse_tools(raw_tools: Sequence[Any]) -> tuple[Tool, ...]:
    """Never raises: a malformed entry becomes a Tool with an empty name."""
    return tuple(_parse_one(entry, i) for i, entry in enumerate(raw_tools))


def _parameter_names(parameters: Mapping[str, Any]) -> list[str]:
    props = parameters.get("properties")
    if not isinstance(props, Mapping):
        return []
    return [k for k in cast(Mapping[Any, Any], props) if isinstance(k, str)]


def _document_and_categories(tool: Tool) -> tuple[list[str], tuple[str, ...]]:
    if not tool.name:
        return [], assign_categories(tool)  # unnamed tools are never ranked
    name, desc = tokenize(tool.name), tokenize(tool.description)
    params = tokenize(" ".join(_parameter_names(tool.parameters)))
    return name + name + desc + params, assign_categories(tool, name, desc)


class ToolIndex:
    """Everything routing needs about one tool list, computed once."""

    def __init__(self, raw_tools: Sequence[Any], counter: TokenCounter) -> None:
        self.tools = parse_tools(raw_tools)
        self.token_counts = tuple(counter.count_tools([t.raw for t in self.tools]))
        pairs = [_document_and_categories(t) for t in self.tools]
        docs = [doc for doc, _ in pairs]
        self.categories = tuple(cats for _, cats in pairs)
        self._tool_bm25 = Bm25(docs)
        self._members: list[list[int]] = [[] for _ in CATEGORY_NAMES]
        for tool, cats in zip(self.tools, self.categories, strict=True):
            if tool.name:
                for cat in cats:
                    self._members[CATEGORY_NAMES.index(cat)].append(tool.position)
        self._counter = counter
        self._shortened: dict[tuple[int, int], tuple[Any, int]] = {}

    def tool_scores(self, query: Sequence[str]) -> list[float]:
        return self._tool_bm25.scores(query)

    def category_scores(self, query: Sequence[str]) -> list[float]:
        """In CATEGORIES order; 0 for categories with no tools in this request.

        Keyword match plus the category's best tool score, relative to the best tool overall.
        Not BM25 over one document per category: with ~1,000 tools those documents share
        almost every word, IDF goes to zero and the shortest document wins (RouterBench).
        """
        tool_scores = self.tool_scores(query)
        top = max(tool_scores, default=0.0) or 1.0
        return [
            kw + max((tool_scores[p] for p in members), default=0.0) / top if members else 0.0
            for kw, members in zip(keyword_scores(query), self._members, strict=True)
        ]

    def form(self, position: int, level: int) -> tuple[Any, int]:
        """The tool at `level` of shortening (0 = original) and its token count."""
        if level == 0:
            return self.tools[position].raw, self.token_counts[position]
        key = (position, level)
        found = self._shortened.get(key)
        if found is None:
            short = shorten_tool(self.tools[position].raw, level)
            found = (short, self._counter.count_tool(short))
            self._shortened[key] = found
        return found


def cache_key(raw_tools: Sequence[Any]) -> str:
    """SHA-256 of the compact JSON of all tools, in order and with key order kept.

    ASCII-escaped JSON is as unique as the UTF-8 form, cannot fail on lone surrogates, and
    serialises about 2.5x faster: this key is the biggest cost of a warm request.
    """
    data = json.dumps(list(raw_tools), separators=(",", ":"), ensure_ascii=True, default=repr)
    return hashlib.sha256(data.encode("ascii")).hexdigest()


class ToolIndexCache:
    """An LRU of ToolIndex objects, keyed by the tool list's content. Thread-safe."""

    def __init__(self, max_entries: int = CACHE_ENTRIES) -> None:
        self._max = max_entries
        self._entries: OrderedDict[str, ToolIndex] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, raw_tools: Sequence[Any], counter: TokenCounter) -> ToolIndex:
        key = cache_key(raw_tools)
        with self._lock:
            found = self._entries.get(key)
            if found is not None:
                self._entries.move_to_end(key)
                return found
        index = ToolIndex(raw_tools, counter)  # built outside the lock: it can be slow
        with self._lock:
            self._entries[key] = index
            self._entries.move_to_end(key)
            while len(self._entries) > self._max:
                self._entries.popitem(last=False)
        return index

    def __len__(self) -> int:
        return len(self._entries)
