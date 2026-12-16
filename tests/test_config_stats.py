"""Config loading (errors name the setting and line) and stats privacy (CP9)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from toolsift.config import DEFAULT_TOML, load_settings
from toolsift.errors import ConfigError
from toolsift.proxy import RequestRecord
from toolsift.stats import ALLOWED_FIELDS, RoutingLog, Stats


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "config.toml"
    path.write_text(text, encoding="utf-8")
    return path


def test_defaults_without_a_file(tmp_path: Path) -> None:
    s = load_settings(None, env={}, config_path=None)
    assert s.port == 8484 and s.routing.max_tools == 8


def test_default_toml_loads_to_defaults(tmp_path: Path) -> None:
    s = load_settings(write(tmp_path, DEFAULT_TOML), env={})
    assert s.backend_url == "http://localhost:11434/v1" and s.routing.strategy == "two_step"
    assert s.config_path == tmp_path / "config.toml"


def test_values_and_env_override(tmp_path: Path) -> None:
    path = write(
        tmp_path, '[routing]\nmax_tools = 6\ndeny = ["github__*"]\n[stats]\nenabled = true\n'
    )
    env = {"TOOLSIFT_ROUTING_MAX_TOOLS": "5", "TOOLSIFT_SERVER_PORT": "9000"}
    s = load_settings(path, env=env)
    assert s.routing.max_tools == 5 and s.port == 9000
    assert s.routing.deny == ("github__*",) and s.stats_enabled


@pytest.mark.parametrize(
    ("text", "needle"),
    [
        ("[routing]\n\nmax_tool = 6\n", "routing.max_tool in"),
        ("[server]\nport = 'x'\n", "server.port in"),
        ("[routing]\nmin_tools = 5\nmax_tools = 2\n", "routing.max_tools"),
        ("[routing]\nstrategy = 'magic'\n", "routing.strategy"),
    ],
)
def test_bad_settings_name_the_setting_and_line(tmp_path: Path, text: str, needle: str) -> None:
    with pytest.raises(ConfigError) as err:
        load_settings(write(tmp_path, text), env={})
    assert needle in err.value.message and "line" in err.value.message
    assert err.value.hint


def test_toml_syntax_error(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="line 2"):
        load_settings(write(tmp_path, "[server]\nport = = 3\n"), env={})


def test_missing_explicit_file(tmp_path: Path) -> None:
    with pytest.raises(ConfigError):
        load_settings(tmp_path / "nope.toml", env={})


def test_bad_env_value() -> None:
    with pytest.raises(ConfigError, match="TOOLSIFT_ROUTING_MAX_TOOLS"):
        load_settings(None, env={"TOOLSIFT_ROUTING_MAX_TOOLS": "many"})


SECRET_RECORD = RequestRecord(
    model="secret-model-name",
    stream=False,
    tools_in=120,
    tools_out=9,
    tokens_in=50_000,
    tokens_out=1_000,
    strategy="two_step",
    categories=("git",),
    chosen=("github__create_issue", "sk-live-SECRETKEY"),
    routing_ms=12.5,
    search_rounds=1,
    fallback=None,
    status=200,
)


def test_cp9_stats_payload_holds_only_counts(tmp_path: Path) -> None:
    stats = Stats(tmp_path / "stats.json")
    stats.add(SECRET_RECORD)
    payload = stats.payload()
    text = json.dumps(payload)
    for leak in ("github", "SECRET", "secret-model", 'git"'):
        assert leak not in text
    assert set(payload) == {"version", "counts"}
    assert set(payload["counts"]) == set(ALLOWED_FIELDS)
    assert all(type(v) is int for v in payload["counts"].values())
    assert payload["counts"]["requests"] == 1 and payload["counts"]["tokens_in"] == 50_000
    # Counts survive a restart; junk in the file is ignored.
    again = Stats(tmp_path / "stats.json")
    assert again.counts["tools_in"] == 120
    (tmp_path / "stats.json").write_text('{"counts": {"requests": "x", "evil": 5}}')
    assert "evil" not in Stats(tmp_path / "stats.json").payload()["counts"]


def test_routing_log_is_jsonl(tmp_path: Path) -> None:
    log = RoutingLog(tmp_path / "logs" / "routing.jsonl")
    log.add(SECRET_RECORD)
    log.add(SECRET_RECORD)
    lines = (tmp_path / "logs" / "routing.jsonl").read_text().splitlines()
    assert len(lines) == 2 and json.loads(lines[0])["tools_in"] == 120
