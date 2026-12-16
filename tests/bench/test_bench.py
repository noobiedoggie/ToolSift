"""RouterBench data, harness and report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from bench import build_catalogs, report
from bench import run as bench_run
from toolsift.routing import TokenCounter, ToolIndexCache
from toolsift.routing.categories import CATEGORY_NAMES

DATA = Path(bench_run.DATA)
CATALOG = json.loads((DATA / "catalog_1000.json").read_text(encoding="utf-8"))
SMALL = json.loads((DATA / "catalog_100.json").read_text(encoding="utf-8"))
PROMPTS = json.loads((DATA / "prompts.json").read_text(encoding="utf-8"))


def test_prompts_are_valid() -> None:
    names = {t["function"]["name"] for t in CATALOG}
    assert len({p["id"] for p in PROMPTS}) == len(PROMPTS)
    for p in PROMPTS:
        assert p["kind"] in ("direct", "vague", "multi_turn")
        assert p["category"] in CATEGORY_NAMES
        assert p["expected"] and all(e in names for e in p["expected"]), p["id"]
        assert p["messages"][-1]["role"] == "user"
    assert {p["category"] for p in PROMPTS} == set(CATEGORY_NAMES)


def test_catalogs_rebuild_byte_identical() -> None:
    full, small = build_catalogs.build(build_catalogs.load_servers())
    dump = lambda tools: json.dumps(tools, indent=1, ensure_ascii=False) + "\n"  # noqa: E731
    assert dump(full) == (DATA / "catalog_1000.json").read_text(encoding="utf-8")
    assert dump(small) == (DATA / "catalog_100.json").read_text(encoding="utf-8")
    assert len(small) == 100


def test_shuffle_is_per_prompt_and_stable() -> None:
    a = bench_run.shuffled(CATALOG[:50], "x-01")
    assert a == bench_run.shuffled(CATALOG[:50], "x-01")
    assert a != bench_run.shuffled(CATALOG[:50], "x-02")


def fake_model(request: httpx.Request) -> httpx.Response:
    """Calls the expected tool if offered, else search_tools; reports prompt tokens."""
    body = json.loads(request.content)
    offered = [t["function"]["name"] for t in body["tools"]]
    call = (
        {
            "id": "c",
            "type": "function",
            "function": {"name": "slack__slack_post_message", "arguments": "{}"},
        }
        if "slack__slack_post_message" in offered
        else {
            "id": "s",
            "type": "function",
            "function": {"name": "search_tools", "arguments": '{"query": "post a slack message"}'},
        }
    )
    msg = {"role": "assistant", "content": None, "tool_calls": [call]}
    return httpx.Response(
        200, json={"choices": [{"message": msg}], "usage": {"prompt_tokens": 900}}
    )


def _args(strategy: str, offline: bool = False) -> argparse.Namespace:
    return argparse.Namespace(
        strategy=strategy, num_ctx=8192, model="fake", reasoning_effort=None, offline=offline
    )


@pytest.mark.parametrize("strategy", ["two_step", "flat_bm25"])
def test_harness_answers_search_rounds(strategy: str) -> None:
    prompt = {
        "id": "p1",
        "category": "files",
        "kind": "direct",
        "expected": ["slack__slack_post_message"],
        "messages": [{"role": "user", "content": "read the readme file"}],
    }
    client = httpx.Client(transport=httpx.MockTransport(fake_model), base_url="http://m/v1")
    row = bench_run.run_prompt(
        prompt,
        _args(strategy),
        SMALL,
        ToolIndexCache(),
        TokenCounter(),
        bench_run.SemanticRanker(),
        client,
    )
    assert row["search_rounds"] >= 1 and row["first_call"] == "slack__slack_post_message"
    assert row["correct"] is True and row["truncated"] is False


def test_all_tools_on_big_catalog_counts_as_truncated() -> None:
    prompt = PROMPTS[0]
    client = httpx.Client(transport=httpx.MockTransport(fake_model), base_url="http://m/v1")
    row = bench_run.run_prompt(
        prompt,
        _args("all_tools"),
        CATALOG,
        ToolIndexCache(),
        TokenCounter(),
        bench_run.SemanticRanker(),
        client,
    )
    assert row["fits"] is False and row["truncated"] is True


def test_wilson() -> None:
    lo, hi = report.wilson(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3) and hi == pytest.approx(0.5962, abs=1e-3)
    assert report.wilson(0, 0) == (0.0, 0.0)


def _write_run(folder: Path, settings: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    name = "__".join(str(v) for v in settings.values()) + ".jsonl"
    lines = [{"type": "header", "settings": settings}] + [{"type": "row"} | r for r in rows]
    (folder / name).write_text("\n".join(json.dumps(x) for x in lines) + "\n")


def test_report_is_deterministic_and_decides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip("matplotlib")
    monkeypatch.setattr(report, "RESULTS", tmp_path)

    def rows(correct: int) -> list[dict[str, Any]]:
        return [
            {
                "id": f"p{i}",
                "category": "git",
                "kind": "direct",
                "correct": i < correct,
                "truncated": False,
                "prompt_tokens": 1000,
                "estimate_tokens": 1050,
                "search_rounds": 0,
                "tool_tokens": 900,
                "routing_ms": 1.0,
                "offered_expected": True,
                "fits": True,
            }
            for i in range(20)
        ]

    for strategy, ctx, correct in [
        ("all_tools", 8192, 1),
        ("all_tools", 14336, 2),
        ("flat_bm25", 8192, 14),
        ("two_step", 8192, 13),
    ]:
        _write_run(
            tmp_path,
            {
                "model": f"qwen3-8b-{'8k' if ctx == 8192 else 'max'}",
                "catalog": "catalog_1000",
                "strategy": strategy,
                "num_ctx": ctx,
            },
            rows(correct),
        )
    first = report.build(tmp_path)
    assert first == report.build(tmp_path)
    assert "gate PASS" in first and "honesty PASS" in first
    svg = (tmp_path / "correct-light.svg").read_bytes()
    report.build(tmp_path)
    assert (tmp_path / "correct-light.svg").read_bytes() == svg
