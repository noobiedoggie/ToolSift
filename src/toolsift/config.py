"""Settings: defaults, then the TOML file, then TOOLSIFT_<TABLE>_<KEY> environment variables."""

from __future__ import annotations

import os
import re
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

import platformdirs

from toolsift.errors import ConfigError
from toolsift.routing import RoutingConfig

APP = "toolsift"
DEFAULT_PORT = 8484
DEFAULT_CONTEXT_LENGTH = 8192


def default_config_path() -> Path:
    return platformdirs.user_config_path(APP) / "config.toml"


def default_log_path() -> Path:
    return platformdirs.user_log_path(APP) / "routing.jsonl"


def default_stats_path() -> Path:
    return platformdirs.user_data_path(APP) / "stats.json"


@dataclass(frozen=True, slots=True)
class Settings:
    host: str = "127.0.0.1"
    port: int = DEFAULT_PORT
    backend_url: str = "http://localhost:11434/v1"
    timeout_s: float = 600.0
    routing: RoutingConfig = field(default_factory=RoutingConfig)
    context_length: int = 0  # 0 = ask Ollama's /api/show, else 8192
    max_search_rounds: int = 2
    routing_timeout_ms: int = 200
    log_enabled: bool = False
    log_path: Path = field(default_factory=default_log_path)
    stats_enabled: bool = False
    stats_path: Path = field(default_factory=default_stats_path)
    config_path: Path | None = None  # the file that was read, if any


# (table, key) -> (Settings attribute or "routing.<field>", default for type checks)
_KEYS: dict[tuple[str, str], tuple[str, Any]] = {
    ("server", "host"): ("host", ""),
    ("server", "port"): ("port", 0),
    ("server", "backend_url"): ("backend_url", ""),
    ("server", "timeout_s"): ("timeout_s", 0.0),
    ("routing", "enabled"): ("routing.routing_enabled", True),
    ("routing", "context_length"): ("context_length", 0),
    ("routing", "budget_share"): ("routing.budget_share", 0.0),
    ("routing", "min_tools"): ("routing.min_tools", 0),
    ("routing", "max_tools"): ("routing.max_tools", 0),
    ("routing", "always_on"): ("routing.always_on", ()),
    ("routing", "deny"): ("routing.deny", ()),
    ("routing", "history_turns"): ("routing.history_turns", 0),
    ("routing", "strategy"): ("routing.strategy", ""),
    ("routing", "category_threshold"): ("routing.category_threshold", 0.0),
    ("routing", "category_min_score"): ("routing.category_min_score", 0.0),
    ("routing", "max_search_rounds"): ("max_search_rounds", 0),
    ("routing", "timeout_ms"): ("routing_timeout_ms", 0),
    ("log", "enabled"): ("log_enabled", False),
    ("log", "path"): ("log_path", ""),
    ("stats", "enabled"): ("stats_enabled", False),
}

DEFAULT_TOML = """\
# toolsift configuration. Every key is optional; these are the defaults.
# Environment variables override the file: TOOLSIFT_<TABLE>_<KEY>, e.g. TOOLSIFT_ROUTING_MAX_TOOLS=6

[server]
host = "127.0.0.1"
port = 8484
backend_url = "http://localhost:11434/v1"   # Ollama; LM Studio is http://localhost:1234/v1
timeout_s = 600

[routing]
enabled = true
context_length = 0          # 0 = read num_ctx from Ollama, else 8192
budget_share = 0.15         # share of the context the tool list may use
min_tools = 3
max_tools = 8
always_on = []              # glob patterns, e.g. ["time__*"]
deny = []                   # glob patterns; deny always wins
history_turns = 3
strategy = "two_step"       # or "flat"
category_threshold = 0.6
category_min_score = 0.0
max_search_rounds = 2
timeout_ms = 200            # slower routing forwards the original tools instead

[log]
enabled = false             # a local JSONL routing log; never leaves the machine
path = ""                   # empty = the platform's log folder

[stats]
enabled = false             # aggregate counters only, kept locally; v1 sends nothing
"""


def _line_of(text: str, table: str, key: str) -> int | None:
    current = ""
    for number, line in enumerate(text.splitlines(), start=1):
        header = re.match(r"\s*\[([^\[\]]+)\]\s*(#.*)?$", line)
        if header:
            current = header.group(1).strip()
        elif current == table and re.match(rf"\s*{re.escape(key)}\s*=", line):
            return number
    return None


def _where(source: str, text: str | None, table: str, key: str) -> str:
    if text is None:
        return source
    line = _line_of(text, table, key)
    return f"{source}, line {line}" if line else source


def _coerce(raw: Any, default: Any, setting: str, where: str) -> Any:
    def bad(expected: str) -> ConfigError:
        return ConfigError(
            f"{setting} in {where} is {raw!r}, not {expected}",
            hint=f"set {setting} to {expected}",
        )

    if isinstance(default, bool):
        if isinstance(raw, str):
            low = raw.strip().lower()
            if low in ("1", "true", "yes", "on"):
                return True
            if low in ("0", "false", "no", "off"):
                return False
        if not isinstance(raw, bool):
            raise bad("true or false")
        return raw
    if isinstance(default, int | float):
        number: Any = raw
        if isinstance(raw, str):
            try:
                number = int(raw) if isinstance(default, int) else float(raw)
            except ValueError:
                raise bad("a number") from None
        is_int = isinstance(number, int) and not isinstance(number, bool)
        if isinstance(default, int) and not is_int:
            raise bad("a whole number")
        if isinstance(default, float) and not (is_int or isinstance(number, float)):
            raise bad("a number")
        return number if isinstance(default, int) else float(number)
    if isinstance(default, tuple):
        if isinstance(raw, str):
            return tuple(p.strip() for p in raw.split(",") if p.strip())
        if not isinstance(raw, list) or not all(isinstance(v, str) for v in raw):
            raise bad("a list of strings")
        return tuple(raw)
    if not isinstance(raw, str):
        raise bad("a string")
    return raw


def _apply(values: dict[str, Any], routing: dict[str, Any], attr: str, value: Any) -> None:
    if attr.startswith("routing."):
        routing[attr.removeprefix("routing.")] = value
    elif attr == "log_path":
        values[attr] = Path(value).expanduser() if value else default_log_path()
    else:
        values[attr] = value


def load_settings(
    path: Path | None = None,
    env: Mapping[str, str] | None = None,
    **overrides: Any,
) -> Settings:
    """Read settings. `path` None means the default file, used only if it exists."""
    env = os.environ if env is None else env
    explicit = path is not None
    path = path or default_config_path()
    values: dict[str, Any] = {}
    routing: dict[str, Any] = {}
    text: str | None = None
    where_file = str(path)

    if path.exists():
        text = path.read_text(encoding="utf-8")
        try:
            data = tomllib.loads(text)
        except tomllib.TOMLDecodeError as err:
            raise ConfigError(
                f"{path} is not valid TOML: {err}", hint="fix the syntax on that line"
            ) from None
        for table, entries in data.items():
            if not isinstance(entries, dict):
                raise ConfigError(
                    f"{table} in {_where(where_file, text, '', table)} should be a [table]",
                    hint="put keys under [server], [routing], [log] or [stats]",
                )
            for key, raw in entries.items():
                where = _where(where_file, text, table, key)
                if (table, key) not in _KEYS:
                    raise ConfigError(
                        f"unknown setting {table}.{key} in {where}",
                        hint="check the spelling; `toolsift config --init` writes every key",
                    )
                attr, default = _KEYS[(table, key)]
                _apply(values, routing, attr, _coerce(raw, default, f"{table}.{key}", where))
        values["config_path"] = path
    elif explicit:
        raise ConfigError(f"config file {path} doesn't exist", hint="check the --config path")

    for (table, key), (attr, default) in _KEYS.items():
        name = f"TOOLSIFT_{table}_{key}".upper()
        if name in env:
            _apply(values, routing, attr, _coerce(env[name], default, name, "the environment"))

    values |= {k: v for k, v in overrides.items() if v is not None}
    base = Settings()
    try:
        routing_config = replace(base.routing, **routing)
    except ConfigError as err:
        named = [k for k in routing if k in err.message]
        if not named:
            raise
        name = min(named, key=err.message.find)  # the setting the message names first
        key = "enabled" if name == "routing_enabled" else name
        where = _where(where_file, text, "routing", key) if text else "the environment"
        raise ConfigError(f"routing.{key} ({where}): {err.message}", hint=err.hint) from None
    settings = replace(base, routing=routing_config, **values)
    _check(settings)
    return settings


def _check(s: Settings) -> None:
    if not 0 < s.port < 65536:
        raise ConfigError(f"server.port is {s.port}", hint="use a port from 1 to 65535")
    if not s.backend_url.startswith(("http://", "https://")):
        raise ConfigError(
            f"server.backend_url is {s.backend_url!r}",
            hint="use a full URL such as http://localhost:11434/v1",
        )
    if s.timeout_s <= 0:
        raise ConfigError(f"server.timeout_s is {s.timeout_s}", hint="use a positive number")
    if s.context_length and s.context_length < 256:
        raise ConfigError(
            f"routing.context_length is {s.context_length}",
            hint="use 0 to read it from Ollama, or the model's num_ctx (256 or more)",
        )
    if s.max_search_rounds < 0:
        raise ConfigError("routing.max_search_rounds is negative", hint="use 0 or more")
    if s.routing_timeout_ms < 1:
        raise ConfigError("routing.timeout_ms is below 1", hint="use 200 or so")


def describe(s: Settings) -> dict[str, Any]:
    """Settings as plain values, for display."""
    out: dict[str, Any] = {}
    for f in fields(s):
        value = getattr(s, f.name)
        out[f.name] = str(value) if isinstance(value, Path) else value
    out["routing"] = {f.name: getattr(s.routing, f.name) for f in fields(s.routing)}
    return out
