"""Deny list, always-on list and tool_choice."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from fnmatch import fnmatchcase
from typing import Any, cast

from toolsift.errors import DeniedToolError
from toolsift.routing.models import Tool


def matches_any(name: str, patterns: Sequence[str]) -> bool:
    """Case-sensitive glob match, so `github__*` covers a whole server."""
    return any(fnmatchcase(name, p) for p in patterns)


def tool_choice_name(tool_choice: Any) -> str | None:
    """The forced tool's name from {"function": {"name": x}} or {"name": x}, else None."""
    if not isinstance(tool_choice, Mapping):
        return None
    choice = cast(Mapping[str, Any], tool_choice)
    fn = choice.get("function")
    name = cast(Mapping[str, Any], fn).get("name") if isinstance(fn, Mapping) else None
    if name is None:
        name = choice.get("name")
    return name if isinstance(name, str) else None


def check_tool_choice(tool_choice: Any, deny: Sequence[str]) -> None:
    """Raise if tool_choice names a denied tool, even one missing from the request."""
    name = tool_choice_name(tool_choice)
    if name is not None and matches_any(name, deny):
        raise DeniedToolError(
            f"tool_choice names {name!r}, which the deny list blocks",
            hint="remove the tool from routing.deny or stop forcing it in tool_choice",
        )


def drop_denied(tools: Sequence[Tool], deny: Sequence[str]) -> tuple[Tool, ...]:
    """Deny always wins. With any deny pattern set, unnamed entries go too (fail closed)."""
    if not deny:
        return tuple(tools)
    return tuple(t for t in tools if t.name and not matches_any(t.name, deny))
