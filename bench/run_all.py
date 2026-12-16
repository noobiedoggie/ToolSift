"""Run every RouterBench combination; each run is tried up to 3 times and resumes where it left.

  uv run python bench/run_all.py               # needs the Ollama server on port 11435
  uv run python bench/run_all.py --offline     # routing only: no model, runs anywhere
  uv run python bench/run_all.py --plan        # print the runs and row count, run nothing

Ollama setup (an 8 GB GPU): a separate server with OLLAMA_FLASH_ATTENTION=1,
OLLAMA_KV_CACHE_TYPE=q8_0, OLLAMA_NUM_PARALLEL=1, OLLAMA_MAX_LOADED_MODELS=1 on port 11435, and
Modelfile aliases that fix temperature 0, seed 42 and num_ctx (see bench/README.md).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from run import DATA, load_prompts
from run import main as run_one

RESULTS = Path(__file__).parent / "results"
# (family, alias at 8k, alias at max context, max num_ctx, reasoning_effort)
MODELS = (
    ("qwen3-8b", "qwen3-8b-8k", "qwen3-8b-max", 14_336, "none"),
    ("llama3.1-8b", "llama3.1-8b-8k", "llama3.1-8b-max", 20_480, None),
)
CATALOGS = ("catalog_100", "catalog_1000")
ROUTED = ("flat_bm25", "two_step", "semantic_top_k")


def plan(offline: bool) -> list[list[str]]:
    runs: list[list[str]] = []
    for catalog in CATALOGS:
        if offline:
            for strategy in ("all_tools", *ROUTED):
                out = RESULTS / f"offline__{catalog}__{strategy}.jsonl"
                runs.append(
                    ["--offline", "--strategy", strategy, "--catalog", catalog, "--out", str(out)]
                )
            continue
        for family, alias8k, alias_max, max_ctx, effort in MODELS:
            combos = [("all_tools", alias8k, 8192), ("all_tools", alias_max, max_ctx)]
            combos += [(s, alias8k, 8192) for s in ROUTED]
            for strategy, alias, ctx in combos:
                out = RESULTS / f"{family}__{catalog}__{strategy}__{ctx}.jsonl"
                args = [
                    "--strategy",
                    strategy,
                    "--catalog",
                    catalog,
                    "--model",
                    alias,
                    "--num-ctx",
                    str(ctx),
                    "--out",
                    str(out),
                ]
                if effort:
                    args += ["--reasoning-effort", effort]
                runs.append(args)
    return runs


def rows_for(args: list[str]) -> int:
    catalog = args[args.index("--catalog") + 1]
    return len(load_prompts(json.loads((DATA / f"{catalog}.json").read_text(encoding="utf-8"))))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--offline", action="store_true")
    p.add_argument("--plan", action="store_true")
    args = p.parse_args()
    runs = plan(args.offline)
    print(f"{len(runs)} runs, {sum(rows_for(r) for r in runs)} rows")
    if args.plan:
        for r in runs:
            print("  " + " ".join(r))
        return 0
    failed = 0
    for r in runs:
        for attempt in range(1, 4):
            print(f"== {' '.join(r)} (attempt {attempt})", flush=True)
            if run_one(r) == 0:
                break
        else:
            failed += 1
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
