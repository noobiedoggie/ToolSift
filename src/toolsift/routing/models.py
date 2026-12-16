"""Frozen data types shared by the routing modules."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any, cast

from toolsift.errors import ConfigError

# Token counts are estimates (tiktoken, not the model's tokenizer): keep 10% spare.
SAFETY_MARGIN = 0.10
STRATEGIES = ("two_step", "flat")
MIN_BUDGET_TOKENS = 128
_TYPE_WORDS = {"tuple[str, ...]": "a list of strings", "float": "a number"}


@dataclass(frozen=True, slots=True)
class Tool:
    name: str
    description: str
    parameters: Mapping[str, Any]
    raw: Any  # the app's original object, never mutated
    position: int


@dataclass(frozen=True, slots=True)
class Selection:
    tools: tuple[Any, ...]
    is_trimmed: bool
    explanation: Mapping[str, Any]


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: object) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


@dataclass(frozen=True, slots=True)
class RoutingConfig:
    routing_enabled: bool = True
    context_length: int = 8192
    budget_share: float = 0.15
    min_tools: int = 3
    max_tools: int = 8
    always_on: tuple[str, ...] = ()
    deny: tuple[str, ...] = ()
    history_turns: int = 3
    strategy: str = "two_step"
    category_threshold: float = 0.6
    category_min_score: float = 0.0

    def __post_init__(self) -> None:
        self._check_types()
        if self.context_length < 256:
            raise ConfigError(
                f"context_length is {self.context_length}, below the minimum of 256",
                hint="set context_length to the model's num_ctx, e.g. 8192",
            )
        if not 0 < self.budget_share <= 1:
            raise ConfigError(
                f"budget_share is {self.budget_share}, outside (0, 1]",
                hint="use a fraction such as 0.15 for 15% of the context",
            )
        if self.tool_budget < MIN_BUDGET_TOKENS:
            raise ConfigError(
                f"the tool budget is {self.tool_budget} tokens, below {MIN_BUDGET_TOKENS}",
                hint="raise context_length or budget_share",
            )
        if self.min_tools < 1:
            raise ConfigError(f"min_tools is {self.min_tools}", hint="use 1 or more")
        if self.max_tools < self.min_tools:
            raise ConfigError(
                f"max_tools ({self.max_tools}) is below min_tools ({self.min_tools})",
                hint="make max_tools at least min_tools",
            )
        if self.history_turns < 0:
            raise ConfigError(f"history_turns is {self.history_turns}", hint="use 0 or more")
        if self.strategy not in STRATEGIES:
            raise ConfigError(
                f"unknown strategy {self.strategy!r}", hint=f"use one of {', '.join(STRATEGIES)}"
            )
        if not 0.5 <= self.category_threshold <= 1:
            raise ConfigError(
                f"category_threshold is {self.category_threshold}, outside [0.5, 1]",
                hint="0.5 always picks two categories when both score; 1 only on a clear winner",
            )
        if not (math.isfinite(self.category_min_score) and self.category_min_score >= 0):
            raise ConfigError(
                f"category_min_score is {self.category_min_score}",
                hint="use a finite number of 0 or more",
            )

    def _check_types(self) -> None:
        for f in fields(self):
            value: object = getattr(self, f.name)
            got = type(value).__name__
            kind = cast(str, f.type)  # a string under `from __future__ import annotations`
            if kind == "bool":
                ok = isinstance(value, bool)
            elif kind == "int":
                ok = _is_int(value)
            elif kind == "float":
                ok = _is_number(value)
            elif kind == "str":
                ok = isinstance(value, str)
            else:  # tuple[str, ...]
                items = cast(tuple[object, ...], value) if isinstance(value, tuple) else None
                ok = items is not None and all(isinstance(v, str) for v in items)
            if not ok:
                raise ConfigError(
                    f"{f.name} has the wrong type ({got})",
                    hint=f"{f.name} must be {_TYPE_WORDS.get(kind, kind)}",
                )

    @property
    def tool_budget(self) -> int:
        return math.floor(self.context_length * self.budget_share * (1 - SAFETY_MARGIN))
