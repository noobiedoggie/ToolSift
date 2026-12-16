"""Turn bench/results/*.jsonl into bench/results/README.md and charts (SVG and PNG, light and dark).

  uv run python bench/report.py

The same input always gives the same report: no timestamps, sorted keys, fixed SVG ids.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

RESULTS = Path(__file__).parent / "results"
STRATEGY_ORDER = ("all_tools", "flat_bm25", "two_step", "semantic_top_k")
GATE_POINTS = 20
HONESTY_POINTS = 5
THEMES = {
    "light": {
        "bg": "#ffffff",
        "fg": "#1f2937",
        "grid": "#e5e7eb",
        "bars": ["#d0d7de", "#8c959f", "#1f2328", "#57606a"],
    },
    "dark": {
        "bg": "#0d1117",
        "fg": "#e6edf3",
        "grid": "#30363d",
        "bars": ["#484f58", "#6e7681", "#f0f6fc", "#9198a1"],
    },
}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for k successes in n trials."""
    if n == 0:
        return 0.0, 0.0
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


@dataclass(frozen=True)
class Run:
    settings: dict[str, Any]
    rows: list[dict[str, Any]]

    @property
    def key(self) -> tuple[str, str, str, int]:
        s = self.settings
        return (s["model"], s["catalog"], s["strategy"], s["num_ctx"])


def load(results: Path = RESULTS) -> list[Run]:
    runs = []
    for path in sorted(results.glob("*.jsonl")):
        lines = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x]
        if not lines or lines[0].get("type") != "header":
            continue
        last: dict[str, dict[str, Any]] = {}  # a retried prompt keeps its last row
        for row in lines[1:]:
            if row.get("type") == "row":
                last[row["id"]] = row
        runs.append(Run(lines[0]["settings"], [last[k] for k in sorted(last)]))
    return runs


def rate(rows: Iterable[dict[str, Any]], field: str) -> tuple[int, int]:
    values = [r[field] for r in rows if r.get(field) is not None]
    return sum(bool(v) for v in values), len(values)


def pct(k: int, n: int) -> str:
    if not n:
        return "-"
    lo, hi = wilson(k, n)
    return f"{100 * k / n:.1f}% ({100 * lo:.0f}-{100 * hi:.0f})"


def _sort(runs: Sequence[Run]) -> list[Run]:
    def order(r: Run) -> tuple[str, str, int, int]:
        m, c, s, ctx = r.key
        return (m, c, STRATEGY_ORDER.index(s) if s in STRATEGY_ORDER else 9, ctx)

    return sorted(runs, key=order)


def offline_section(runs: list[Run]) -> list[str]:
    out = [
        "## Routing recall (offline, no model)",
        "",
        "Does an expected tool reach the model at all? This is the most a model could get",
        "right with each strategy. `Fits` says whether the request fits an 8,192-token context.",
        "",
        "| Catalog | Strategy | Prompts | Expected tool offered (95% CI) | Fits in 8k | "
        "Median tokens sent | Median routing ms |",
        "|---|---|---|---|---|---|---|",
    ]
    for run in _sort(runs):
        _, catalog, strategy, _ = run.key
        k, n = rate(run.rows, "offered_expected")
        f, fn = rate(run.rows, "fits")
        tokens = sorted(r["tool_tokens"] for r in run.rows)
        ms = sorted(r["routing_ms"] for r in run.rows)
        offered = "all (if it fit)" if strategy == "all_tools" else pct(k, n)
        out.append(
            f"| {catalog} | {strategy} | {n} | {offered} | {pct(f, fn)} | "
            f"{tokens[len(tokens) // 2]:,} | {ms[len(ms) // 2]:.1f} |"
        )
    out += ["", "By prompt kind (expected tool offered):", ""]
    out += _breakdown(runs, "kind")
    out += ["", "By category (expected tool offered):", ""]
    out += _breakdown(runs, "category")
    return out


def _breakdown(runs: list[Run], field: str, metric: str = "offered_expected") -> list[str]:
    routed = [r for r in _sort(runs) if r.key[2] != "all_tools"]
    if not routed:
        return []
    values = sorted({row[field] for r in routed for row in r.rows})
    head = "| Catalog | Strategy | " + " | ".join(values) + " |"
    lines = [head, "|---|---|" + "---|" * len(values)]
    for run in routed:
        cells = []
        for v in values:
            k, n = rate([row for row in run.rows if row[field] == v], metric)
            cells.append(f"{100 * k / n:.0f}% of {n}" if n else "-")
        lines.append(f"| {run.key[1]} | {run.key[2]} | " + " | ".join(cells) + " |")
    return lines


def online_section(runs: list[Run]) -> list[str]:
    out = [
        "## Tool choice with a model",
        "",
        "Correct: the first call that isn't search_tools names an expected tool that was offered.",
        "",
        "| Model | Catalog | Strategy | num_ctx | Prompts | Correct (95% CI) | Truncated | "
        "Search used | Errors |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for run in _sort(runs):
        model, catalog, strategy, ctx = run.key
        k, n = rate(run.rows, "correct")
        t, tn = rate(run.rows, "truncated")
        searched = sum(1 for r in run.rows if r.get("search_rounds"))
        errors = sum(1 for r in run.rows if r.get("error"))
        out.append(
            f"| {model} | {catalog} | {strategy} | {ctx:,} | {len(run.rows)} | {pct(k, n)} | "
            f"{pct(t, tn)} | {searched} | {errors} |"
        )
    out += ["", "Token estimate error (tiktoken estimate vs the backend's prompt_tokens):", ""]
    errs = [
        (r["estimate_tokens"] - r["prompt_tokens"]) / r["prompt_tokens"]
        for run in runs
        for r in run.rows
        if r.get("prompt_tokens") and not r.get("truncated")
    ]
    if errs:
        errs.sort()
        out.append(
            f"median {100 * errs[len(errs) // 2]:+.1f}%, 5th-95th percentile "
            f"{100 * errs[len(errs) // 20]:+.1f}% to {100 * errs[-max(1, len(errs) // 20)]:+.1f}% "
            f"over {len(errs)} requests. The routing budget keeps a 10% margin."
        )
    else:
        out.append("no untruncated rows with prompt_tokens yet.")
    out += ["", "By prompt kind (correct):", "", *_breakdown(runs, "kind", "correct")]
    out += decision(runs)
    return out


def decision(runs: list[Run]) -> list[str]:
    out = ["", "## Go / no-go (catalog_1000)", ""]
    by: dict[tuple[str, str], list[Run]] = defaultdict(list)
    for run in runs:
        if run.key[1] == "catalog_1000":
            by[(run.key[0].split("-8k")[0].split("-max")[0], run.key[2])].append(run)
    models = sorted({m for m, _ in by})
    if not models:
        return [*out, "No catalog_1000 runs with a model yet."]
    for model in models:

        def best(strategy: str, model: str = model) -> float | None:
            scores = [rate(r.rows, "correct") for r in by.get((model, strategy), [])]
            scores = [k / n for k, n in scores if n]
            return max(scores) if scores else None

        two, flat, everything = best("two_step"), best("flat_bm25"), best("all_tools")
        if two is None or flat is None or everything is None:
            out.append(f"- **{model}**: incomplete runs, no decision.")
            continue
        gate = 100 * (two - everything)
        honesty = 100 * (flat - two)
        out.append(
            f"- **{model}**: gate {'PASS' if gate >= GATE_POINTS else 'FAIL'} "
            f"(two_step beats all_tools at its best context by {gate:+.1f} points, needs "
            f"{GATE_POINTS}); honesty {'PASS' if honesty <= HONESTY_POINTS else 'FAIL'} "
            f"(two_step is {honesty:+.1f} points behind flat_bm25, allowed {HONESTY_POINTS})."
        )
    return out


def charts(runs: list[Run], metric: str, name: str, title: str) -> list[str]:
    """Grouped bars per catalog with Wilson error bars, in both themes. Returns file names."""
    import matplotlib  # pyright: ignore[reportMissingImports]  (bench group)

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # pyright: ignore[reportMissingImports]
    from matplotlib import patheffects  # pyright: ignore[reportMissingImports]

    plt.rcParams["svg.hashsalt"] = "toolsift"
    groups = sorted({r.key[1] for r in runs})
    strategies = [s for s in STRATEGY_ORDER if any(r.key[2] == s for r in runs)]
    if metric == "offered_expected":
        strategies = [s for s in strategies if s != "all_tools"]
    if not groups or not strategies:
        return []
    files = []
    for theme, colours in THEMES.items():
        fig, ax = plt.subplots(figsize=(8, 4.2), dpi=120)
        fig.patch.set_facecolor(colours["bg"])
        ax.set_facecolor(colours["bg"])
        width = 0.8 / len(strategies)
        for i, strategy in enumerate(strategies):
            values, lows, highs = [], [], []
            for g in groups:
                rows = [
                    row
                    for r in runs
                    if r.key[1] == g and r.key[2] == strategy and r.key[3] <= 8192
                    for row in r.rows
                ]
                k, n = rate(rows, metric)
                lo, hi = wilson(k, n)
                v = k / n if n else 0.0
                values.append(100 * v)
                lows.append(100 * (v - lo))
                highs.append(100 * (hi - v))
            xs = [x + (i - (len(strategies) - 1) / 2) * width for x in range(len(groups))]
            colour = colours["bars"][STRATEGY_ORDER.index(strategy)]
            bars = ax.bar(
                xs,
                values,
                width * 0.92,
                label=strategy,
                color=colour,
                yerr=[lows, highs],
                capsize=3,
                ecolor=colours["fg"],
                # A halo in the background colour keeps an interval visible on a bar of its colour.
                error_kw={
                    "path_effects": [patheffects.withStroke(linewidth=3, foreground=colours["bg"])]
                },
            )
            ax.bar_label(bars, fmt="%.0f%%", padding=2, color=colours["fg"], fontsize=8)
        ax.set_xticks(range(len(groups)), groups, color=colours["fg"])
        ax.set_ylim(0, 110)
        ax.set_ylabel("%", color=colours["fg"])
        ax.set_title(title, color=colours["fg"], loc="left", fontsize=11)
        ax.tick_params(colors=colours["fg"])
        ax.yaxis.grid(True, color=colours["grid"])
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_visible(False)
        legend = ax.legend(frameon=False, ncols=len(strategies), loc="upper left", fontsize=8)
        for text in legend.get_texts():
            text.set_color(colours["fg"])
        fig.tight_layout()
        for ext in ("svg", "png"):
            path = RESULTS / f"{name}-{theme}.{ext}"
            meta = {"Date": None} if ext == "svg" else {"Software": None}
            fig.savefig(path, metadata=meta, facecolor=colours["bg"])
            files.append(path.name)
        plt.close(fig)
    return files


def picture(name: str) -> str:
    return (
        "<picture>"
        f'<source media="(prefers-color-scheme: dark)" srcset="{name}-dark.svg">'
        f'<img alt="{name}" src="{name}-light.svg">'
        "</picture>"
    )


def build(results: Path = RESULTS) -> str:
    runs = load(results)
    offline = [r for r in runs if r.settings.get("offline")]
    online = [r for r in runs if not r.settings.get("offline")]
    lines = [
        "# RouterBench results",
        "",
        "Generated by `bench/report.py` from the JSONL files in this folder. Rates come with",
        "95% Wilson intervals; with about 100 prompts, differences under ~10 points are noise.",
        "",
    ]
    if offline:
        if charts(offline, "offered_expected", "recall", "Expected tool offered to the model"):
            lines += [picture("recall"), ""]
        lines += offline_section(offline)
    if online:
        lines.append("")
        if charts(online, "correct", "correct", "Correct first tool call (8k context)"):
            lines += [picture("correct"), ""]
        lines += online_section(online)
    else:
        lines += [
            "",
            "## Tool choice with a model",
            "",
            "No model runs yet: they need Ollama on an 8 GB GPU (see bench/README.md).",
        ]
    return "\n".join(lines) + "\n"


def main() -> int:
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "README.md").write_text(build(), encoding="utf-8")
    print(f"wrote {RESULTS / 'README.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
