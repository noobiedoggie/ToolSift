"""Server-sent events: parse them, and hide search_tools calls from the app as they stream."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any

from toolsift.routing import SEARCH_TOOL_NAME


async def sse_data(lines: AsyncIterator[str]) -> AsyncIterator[str]:
    """Yield the `data` payload of each event; comments and other fields are skipped."""
    data: list[str] = []
    async for line in lines:
        if not line.strip():
            if data:
                yield "\n".join(data)
                data = []
        elif line.startswith("data:"):
            value = line[5:]
            data.append(value[1:] if value.startswith(" ") else value)
    if data:
        yield "\n".join(data)


def encode(payload: str) -> bytes:
    return f"data: {payload}\n\n".encode()


@dataclass
class SearchCall:
    id: str = ""
    arguments: str = ""


@dataclass
class StreamFilter:
    """Pass chunks through at once, holding a tool call back only until its name is known.

    A search_tools call is kept from the app; other calls stream on with their `index`
    renumbered so the app sees 0, 1, 2... The finishing chunk and usage are held back, since
    a search round continues the same answer with another backend call.
    """

    hide_search: bool
    continuation: bool = False  # a later round: drop the repeated role
    response_id: str | None = None
    searches: dict[int, SearchCall] = field(default_factory=dict[int, SearchCall])
    passed: dict[int, int] = field(default_factory=dict[int, int])
    pending: dict[int, list[dict[str, Any]]] = field(
        default_factory=dict[int, list[dict[str, Any]]]
    )
    next_index: int = 0
    finish: dict[str, Any] | None = None
    usage: dict[str, Any] | None = None

    @property
    def streamed_other_calls(self) -> bool:
        return bool(self.passed)

    def feed(self, payload: str) -> bytes | None:
        """The bytes to send the app now for one event, or None to send nothing."""
        try:
            chunk = json.loads(payload)
        except ValueError:
            return encode(payload)
        if not isinstance(chunk, dict):
            return encode(payload)
        changed = False
        if self.response_id is None:
            self.response_id = chunk.get("id")
        elif "id" in chunk and chunk["id"] != self.response_id:
            chunk["id"] = self.response_id
            changed = True
        choices = chunk.get("choices")
        if not choices:
            if chunk.get("usage") is not None:
                self.usage = chunk
                return None
            return encode(json.dumps(chunk, ensure_ascii=False)) if changed else encode(payload)
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta")
            if isinstance(delta, dict):
                changed |= self._filter_delta(delta)
            if choice.get("finish_reason") is not None:
                self.finish = json.loads(json.dumps(chunk))
                choice["finish_reason"] = None
                changed = True
        if chunk.get("usage") is not None:
            self.usage = {"id": chunk.get("id"), "object": chunk.get("object"), "choices": []}
            self.usage |= {"model": chunk.get("model"), "usage": chunk.pop("usage")}
            changed = True
        if changed and all(_empty(c) for c in choices if isinstance(c, dict)):
            return None
        return encode(json.dumps(chunk, ensure_ascii=False)) if changed else encode(payload)

    def _filter_delta(self, delta: dict[str, Any]) -> bool:
        changed = False
        if self.continuation and "role" in delta:
            del delta["role"]
            changed = True
        calls = delta.get("tool_calls")
        if not isinstance(calls, list) or not self.hide_search:
            return changed
        out: list[dict[str, Any]] = []
        for call in calls:
            if not isinstance(call, dict):
                continue
            idx = call.get("index", 0)
            if idx in self.searches:
                self._absorb(idx, call)
            elif idx in self.passed:
                out.append(call | {"index": self.passed[idx]})
            else:
                held = [*self.pending.pop(idx, []), call]
                name = next((_name(c) for c in held if _name(c)), None)
                if name is None:
                    self.pending[idx] = held
                elif name == SEARCH_TOOL_NAME:
                    self.searches[idx] = SearchCall()
                    for c in held:
                        self._absorb(idx, c)
                else:
                    self.passed[idx] = self.next_index
                    self.next_index += 1
                    out.append(_merge(held) | {"index": self.passed[idx]})
        if out:
            delta["tool_calls"] = out
        else:
            del delta["tool_calls"]
        return True

    def _absorb(self, idx: int, call: dict[str, Any]) -> None:
        found = self.searches[idx]
        found.id = call.get("id") or found.id
        fn = call.get("function")
        if isinstance(fn, dict) and isinstance(fn.get("arguments"), str):
            found.arguments += fn["arguments"]

    def closing(self, *, more_rounds: bool) -> list[bytes]:
        """What to send once the backend's stream ends. With `more_rounds`, nothing: the
        next round's stream continues this answer."""
        if more_rounds:
            return []
        out: list[bytes] = []
        if self.finish is not None:
            if self.searches and not self.passed:
                for choice in self.finish.get("choices", []):
                    if choice.get("finish_reason") == "tool_calls":
                        choice["finish_reason"] = "stop"
            for choice in self.finish.get("choices", []):
                choice["delta"] = {}
            out.append(encode(json.dumps(self.finish, ensure_ascii=False)))
        if self.usage is not None:
            out.append(encode(json.dumps(self.usage, ensure_ascii=False)))
        out.append(encode("[DONE]"))
        return out


def _name(call: dict[str, Any]) -> str | None:
    fn = call.get("function")
    name = fn.get("name") if isinstance(fn, dict) else None
    return name if isinstance(name, str) and name else None


def _merge(parts: list[dict[str, Any]]) -> dict[str, Any]:
    """Join held-back pieces of one tool call into a single delta entry."""
    merged: dict[str, Any] = {}
    fn: dict[str, Any] = {}
    for part in parts:
        merged |= {k: v for k, v in part.items() if k != "function" and v is not None}
        piece = part.get("function")
        if isinstance(piece, dict):
            if piece.get("name"):
                fn["name"] = piece["name"]
            if isinstance(piece.get("arguments"), str):
                fn["arguments"] = fn.get("arguments", "") + piece["arguments"]
    if fn:
        merged["function"] = fn
    return merged


def _empty(choice: dict[str, Any]) -> bool:
    delta = choice.get("delta")
    has_delta = isinstance(delta, dict) and any(v not in (None, "", []) for v in delta.values())
    return not has_delta and choice.get("finish_reason") is None and not choice.get("logprobs")
