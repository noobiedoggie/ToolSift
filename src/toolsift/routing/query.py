"""The routing query: text of user messages only."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, cast

from toolsift.routing.tokenize import tokenize


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        texts: list[str] = []
        for part in cast(list[Any], content):
            if isinstance(part, Mapping):
                part = cast(Mapping[str, Any], part)
                text = part.get("text")
                if part.get("type") == "text" and isinstance(text, str):
                    texts.append(text)
        return " ".join(texts)
    return ""


def user_texts(messages: Sequence[Any]) -> list[str]:
    """Text of each user message, oldest first."""
    out: list[str] = []
    for msg in messages:
        if isinstance(msg, Mapping):
            msg = cast(Mapping[str, Any], msg)
            if msg.get("role") == "user":
                out.append(_text(msg.get("content")))
    return out


def latest_user_text(messages: Sequence[Any]) -> str:
    texts = user_texts(messages)
    return texts[-1] if texts else ""


def routing_query(messages: Sequence[Any], history_turns: int) -> list[str]:
    """The newest user message's tokens twice, plus up to `history_turns` earlier ones once."""
    texts = user_texts(messages)
    if not texts:
        return []
    newest = tokenize(texts[-1])
    earlier = texts[:-1][-history_turns:] if history_turns > 0 else []
    return newest + newest + [tok for text in earlier for tok in tokenize(text)]
