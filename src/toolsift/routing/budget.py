"""Token counting and the tool budget."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

import tiktoken

from toolsift.routing.models import RoutingConfig

ENCODING = "o200k_base"


def compact_json(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False, default=repr)


def tool_budget(config: RoutingConfig) -> int:
    """floor(context_length * budget_share * (1 - SAFETY_MARGIN))."""
    return config.tool_budget


class TokenCounter:
    """Counts with tiktoken o200k_base, loaded on first use."""

    def __init__(self) -> None:
        self._encoding: tiktoken.Encoding | None = None

    def _enc(self) -> tiktoken.Encoding:
        if self._encoding is None:
            self._encoding = tiktoken.get_encoding(ENCODING)
        return self._encoding

    def count_text(self, text: str) -> int:
        return len(self._enc().encode(text, disallowed_special=()))

    def count_tool(self, raw: Any) -> int:
        return self.count_text(compact_json(raw))

    def count_tools(self, raws: Sequence[Any]) -> list[int]:
        """Same counts as count_tool, encoded in parallel threads."""
        texts = [compact_json(raw) for raw in raws]
        try:
            batches = self._enc().encode_batch(texts, disallowed_special=())
        except UnicodeEncodeError:  # lone surrogates: the one-by-one path handles them
            return [self.count_text(t) for t in texts]
        return [len(tokens) for tokens in batches]
