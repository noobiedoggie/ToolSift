"""The command line, run in-process."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from toolsift.cli import main


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--version"]) == 0
    assert capsys.readouterr().out.startswith("toolsift ")


def test_route_dry_run_on_demo_catalog(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--no-color", "route", "--dry-run", "Create a GitHub issue for the bug"]) == 0
    out = capsys.readouterr().out
    assert "github__create_issue" in out and "search_tools" in out and "100 tools" in out


def test_route_with_tools_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    tools = [
        {"type": "function", "function": {"name": f"t{i}", "description": "x"}} for i in range(3)
    ]
    path = tmp_path / "tools.json"
    path.write_text(json.dumps({"tools": tools}))
    assert main(["route", "hello", "--tools", str(path)]) == 0
    assert "pass_through" in capsys.readouterr().out


def test_errors_say_what_and_how(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    bad = tmp_path / "c.toml"
    bad.write_text("[routing]\nmax_tool = 3\n")
    assert main(["route", "x", "--config", str(bad)]) == 2
    out = capsys.readouterr().out
    assert "routing.max_tool" in out and "line 2" in out and "hint:" in out


def test_config_init_and_stats_preview(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = tmp_path / "config.toml"
    assert main(["config", "--init", "--config", str(path)]) == 0
    assert path.exists()
    assert main(["config", "--init", "--config", str(path)]) == 2  # no silent overwrite
    capsys.readouterr()
    assert main(["stats", "--preview", "--config", str(path)]) == 0
    out = capsys.readouterr().out
    assert '"counts"' in out and "never sends" in out


def test_no_color_env(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setenv("NO_COLOR", "1")
    main(["route", "read a file"])
    out = capsys.readouterr().out
    assert "\x1b[" not in out and "▀" not in out  # the logo needs colour, so it is left out


def test_logo_sits_beside_the_wordmark(capsys: pytest.CaptureFixture[str]) -> None:
    main([])
    lines = [line for line in capsys.readouterr().out.splitlines() if "▀" in line]
    assert len(lines) == 4 and "toolsift" in lines[0]
