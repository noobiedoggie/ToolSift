"""RouterBench: one strategy, one catalog, one model. Writes JSONL: a header, then a row per prompt.

  uv run python bench/run.py --strategy two_step --catalog catalog_100 \\
      --model qwen3-8b-8k --num-ctx 8192 --base-url http://localhost:11435/v1

With --offline no model is called: each row records whether routing offered an expected tool
(the most a model could get right) and whether the request fits the context.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import random
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import httpx

from toolsift import __version__
from toolsift.routing import (
    SEARCH_TOOL_NAME,
    RoutingConfig,
    Selection,
    TokenCounter,
    ToolIndexCache,
    parse_search_query,
    search_selection,
    select_tools,
)
from toolsift.routing.query import latest_user_text
from toolsift.routing.select import _fit  # pyright: ignore[reportPrivateUsage]

BENCH = Path(__file__).parent
DATA = BENCH / "data"
STRATEGIES = ("all_tools", "flat_bm25", "two_step", "semantic_top_k")
SEED = 42
MAX_TOKENS = 512
MAX_SEARCH_ROUNDS = 2
TRUNCATION_SLACK = 64  # Ollama cuts silently; this close to num_ctx counts as truncated
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_state() -> tuple[str, bool]:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, cwd=BENCH
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"], capture_output=True, text=True, cwd=BENCH
            ).stdout.strip()
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown", True
    return sha, dirty


def load_prompts(catalog: Sequence[Any]) -> list[dict[str, Any]]:
    """Prompts that have at least one expected tool in this catalog."""
    names = {t["function"]["name"] for t in catalog}
    prompts = json.loads((DATA / "prompts.json").read_text(encoding="utf-8"))
    return [p for p in prompts if any(e in names for e in p["expected"])]


def shuffled(tools: Sequence[Any], prompt_id: str) -> list[Any]:
    """Same order for every strategy: when tools overflow, position decides what survives."""
    out = list(tools)
    random.Random(f"{SEED}:{prompt_id}").shuffle(out)
    return out


@dataclass
class SemanticRanker:
    """Cosine ranking of `name: description` embeddings, with toolsift's budget and limits."""

    vectors: dict[str, Any] = field(default_factory=dict[str, Any])
    _model: Any = None

    def _embed(self, texts: list[str]) -> Any:
        import numpy as np
        from fastembed import TextEmbedding  # pyright: ignore[reportMissingImports]  (bench group)

        if self._model is None:
            self._model = TextEmbedding(EMBED_MODEL)
        vecs = np.array(list(self._model.embed(texts)))
        return vecs / np.linalg.norm(vecs, axis=1, keepdims=True)

    def select(
        self,
        tools: Sequence[Any],
        messages: Sequence[Any],
        config: RoutingConfig,
        cache: ToolIndexCache,
        counter: TokenCounter,
    ) -> Selection:
        import numpy as np

        missing = [t for t in tools if t["function"]["name"] not in self.vectors]
        if missing:
            texts = [
                f"{t['function']['name']}: {t['function'].get('description', '')}" for t in missing
            ]
            for tool, vec in zip(missing, self._embed(texts), strict=True):
                self.vectors[tool["function"]["name"]] = vec
        index = cache.get(tools, counter)
        query = self._embed([latest_user_text(messages) or " "])[0]
        scores = [float(np.dot(self.vectors[t.name], query)) for t in index.tools]
        order = sorted(range(len(scores)), key=lambda p: (-scores[p], p))
        fit = _fit(index, order, [], config.max_tools, config.tool_budget, None)
        positions = sorted(fit.chosen)
        chosen = tuple(index.form(p, fit.level)[0] for p in positions)
        expl = {
            "strategy": "semantic_top_k",
            "chosen": tuple(index.tools[p].name for p in fit.chosen),
            "tokens": fit.tokens,
            "shorten_level": fit.level,
        }
        return Selection(chosen, True, expl)


def route(
    strategy: str,
    tools: list[Any],
    messages: list[Any],
    config: RoutingConfig,
    cache: ToolIndexCache,
    counter: TokenCounter,
    semantic: SemanticRanker,
) -> tuple[Selection | None, float]:
    """The selection (None for all_tools) and the time of a warm routing call, in ms."""
    if strategy == "all_tools":
        return None, 0.0
    if strategy == "semantic_top_k":

        def run() -> Selection:
            return semantic.select(tools, messages, config, cache, counter)
    else:
        cfg = replace(config, strategy="flat" if strategy == "flat_bm25" else "two_step")

        def run() -> Selection:
            return select_tools(tools, messages, cfg, cache, counter)

    run()  # untimed: warms the index cache and the embeddings
    start = time.perf_counter()
    selection = run()
    return selection, (time.perf_counter() - start) * 1000


def first_real_call(data: dict[str, Any]) -> tuple[str | None, list[dict[str, Any]]]:
    """(name of the first call that isn't search_tools, the search_tools calls)."""
    try:
        calls = data["choices"][0]["message"].get("tool_calls") or []
    except (KeyError, IndexError, TypeError, AttributeError):
        return None, []
    searches = [c for c in calls if c.get("function", {}).get("name") == SEARCH_TOOL_NAME]
    real = [c for c in calls if c.get("function", {}).get("name") != SEARCH_TOOL_NAME]
    return (real[0]["function"].get("name") if real else None), searches


def run_prompt(
    prompt: dict[str, Any],
    args: argparse.Namespace,
    catalog: list[Any],
    cache: ToolIndexCache,
    counter: TokenCounter,
    semantic: SemanticRanker,
    client: httpx.Client | None,
) -> dict[str, Any]:
    config = RoutingConfig(context_length=args.num_ctx)
    tools = shuffled(catalog, prompt["id"])
    messages = prompt["messages"]
    selection, routing_ms = route(args.strategy, tools, messages, config, cache, counter, semantic)
    offered = list(selection.tools) if selection else tools
    offered_names = {t["function"]["name"] for t in offered}
    tool_tokens = sum(counter.count_tool(t) for t in offered)
    estimate = tool_tokens + counter.count_text(json.dumps(messages, ensure_ascii=False))
    row: dict[str, Any] = {
        "type": "row",
        "id": prompt["id"],
        "category": prompt["category"],
        "kind": prompt["kind"],
        "offered": len(offered),
        "offered_expected": bool(offered_names & set(prompt["expected"])),
        "tool_tokens": tool_tokens,
        "estimate_tokens": estimate,
        "fits": estimate < args.num_ctx - TRUNCATION_SLACK,
        "routing_ms": round(routing_ms, 3),
    }
    if client is None:
        return row

    body: dict[str, Any] = {
        "model": args.model,
        "messages": messages,
        "tools": offered,
        "temperature": 0,
        "seed": SEED,
        "max_tokens": MAX_TOKENS,
        "stream": False,
    }
    if args.reasoning_effort:
        body["reasoning_effort"] = args.reasoning_effort
    rounds, prompt_tokens, start, first, error = 0, None, time.perf_counter(), None, None
    current = selection
    seen_offered = set(offered_names)
    try:
        while True:
            resp = client.post("chat/completions", json=body)
            resp.raise_for_status()
            data = resp.json()
            prompt_tokens = (data.get("usage") or {}).get("prompt_tokens", prompt_tokens)
            first, searches = first_real_call(data)
            if first or not searches or current is None or rounds >= MAX_SEARCH_ROUNDS:
                break
            rounds += 1
            query = parse_search_query(searches[0]["function"].get("arguments"))
            current, _found = search_selection(
                tools,
                query,
                current,
                config,
                cache,
                counter,
                offer_search=rounds < MAX_SEARCH_ROUNDS,
            )
            seen_offered |= {t["function"]["name"] for t in current.tools}
            msg = data["choices"][0]["message"]
            body = body | {
                "tools": list(current.tools),
                "messages": [
                    *body["messages"],
                    {"role": "assistant", "content": msg.get("content"), "tool_calls": searches},
                    *(
                        {
                            "role": "tool",
                            "tool_call_id": c.get("id", ""),
                            "content": "Matching tools are now available: " + ", ".join(_found)
                            if _found
                            else "No other tools match.",
                        }
                        for c in searches
                    ),
                ],
            }
    except (httpx.HTTPError, ValueError) as err:
        error = f"{type(err).__name__}: {err}"[:300]
    truncated = (prompt_tokens or 0) >= args.num_ctx - TRUNCATION_SLACK or not row["fits"]
    correct = first is not None and first in prompt["expected"] and first in seen_offered
    return row | {
        "first_call": first,
        "correct": correct if error is None else None,
        "truncated": truncated,
        "prompt_tokens": prompt_tokens,
        "search_rounds": rounds,
        "latency_ms": round((time.perf_counter() - start) * 1000, 1),
        "error": error,
    }


def model_digest(base_url: str, model: str) -> str | None:
    root = base_url.rstrip("/").removesuffix("/v1")
    try:
        tags = httpx.get(f"{root}/api/tags", timeout=5).json().get("models", [])
    except (httpx.HTTPError, ValueError):
        return None
    return next((m.get("digest") for m in tags if m.get("name", "").split(":")[0] == model), None)


def header(args: argparse.Namespace, catalog_path: Path) -> dict[str, Any]:
    sha, dirty = git_state()
    settings = {
        "strategy": args.strategy,
        "catalog": args.catalog,
        "model": args.model,
        "num_ctx": args.num_ctx,
        "seed": SEED,
        "max_tokens": MAX_TOKENS,
        "max_search_rounds": MAX_SEARCH_ROUNDS,
        "offline": args.offline,
        "reasoning_effort": args.reasoning_effort,
    }
    return {
        "type": "header",
        "versions": {"toolsift": __version__, "python": platform.python_version()},
        "git_sha": sha,
        "git_dirty": dirty,
        "model_digest": None if args.offline else model_digest(args.base_url, args.model),
        "settings": settings,
        "data": {
            "catalog": sha256_file(catalog_path),
            "prompts": sha256_file(DATA / "prompts.json"),
        },
    }


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--strategy", choices=STRATEGIES, required=True)
    p.add_argument("--catalog", choices=["catalog_100", "catalog_1000"], required=True)
    p.add_argument("--model", default="offline")
    p.add_argument("--num-ctx", type=int, default=8192)
    p.add_argument("--base-url", default="http://localhost:11435/v1")
    p.add_argument("--reasoning-effort", default=None, help='"none" turns Qwen3 thinking off')
    p.add_argument("--offline", action="store_true", help="routing only, no model calls")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--limit", type=int, help="first N prompts only (smoke tests)")
    args = p.parse_args(argv)

    catalog_path = DATA / f"{args.catalog}.json"
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    prompts = load_prompts(catalog)[: args.limit]
    head = header(args, catalog_path)
    done: set[str] = set()
    if args.out.exists():
        lines = [json.loads(line) for line in args.out.read_text(encoding="utf-8").splitlines()]
        old = lines[0] if lines else {}
        if old.get("settings") != head["settings"] or old.get("data") != head["data"]:
            print(
                f"{args.out} was made with other settings or data; refusing to resume. "
                "Delete it or pick another --out.",
                file=sys.stderr,
            )
            return 2
        # Rows that ended in an error are tried again; the report keeps the last row per id.
        done = {r["id"] for r in lines[1:] if r.get("type") == "row" and not r.get("error")}
    else:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(head) + "\n", encoding="utf-8")

    cache, counter, semantic = ToolIndexCache(), TokenCounter(), SemanticRanker()
    client = None if args.offline else httpx.Client(base_url=args.base_url, timeout=600)
    todo = [pr for pr in prompts if pr["id"] not in done]
    for i, prompt in enumerate(todo, start=1):
        row = run_prompt(prompt, args, catalog, cache, counter, semantic, client)
        with args.out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        mark = row.get("correct", row["offered_expected"])
        print(f"[{i}/{len(todo)}] {prompt['id']:<10} {'ok ' if mark else 'miss'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
