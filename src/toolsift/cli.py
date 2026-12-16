"""The toolsift command line: serve, route, stats, config."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from collections.abc import Sequence
from dataclasses import replace
from importlib import resources
from pathlib import Path
from typing import Any

from rich import box
from rich.console import Console, Group
from rich.logging import RichHandler
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from toolsift import __version__
from toolsift.config import DEFAULT_TOML, Settings, default_config_path, load_settings
from toolsift.errors import ToolsiftError

# One palette for every screen, in greys that read on light and dark terminals;
# meaning is always in words or symbols too, never colour alone.
ACCENT, ACCENT2, MUTED, GOOD, BAD = "bold", "grey50", "grey62", "green3", "red3"
# The mascot, two pixel rows per line: g fur, d stripe, k mask, w white.
RACCOON = (
    " g       g ",
    "gkg     gkg",
    "ggggggggggg",
    "gwwwgdgwwwg",
    "gkkkkdkkkkg",
    "gkwkkdkkwkg",
    " gwwwkwwwg ",
    "   gwwwg   ",
)
PIXELS = {"g": "grey62", "d": "grey35", "k": "grey0", "w": "grey93"}
TAGLINE = "only the tools your model needs"


def make_console(no_color: bool) -> Console:
    return Console(no_color=no_color or "NO_COLOR" in os.environ, highlight=False, soft_wrap=False)


def _box(console: Console) -> box.Box:
    return box.ROUNDED if console.is_terminal else box.ASCII


def logo() -> Text:
    """The raccoon in half blocks: top pixel as foreground, bottom pixel as background."""
    text = Text()
    for top, bottom in zip(RACCOON[::2], RACCOON[1::2], strict=True):
        for a, b in zip(top, bottom, strict=True):
            if a == " ":
                text.append("▄" if b != " " else " ", style=PIXELS.get(b, ""))
            else:
                text.append("▀", style=f"{PIXELS[a]} on {PIXELS[b]}" if b != " " else PIXELS[a])
        text.append("\n")
    text.rstrip()
    return text


def wordmark() -> Text:
    text = Text()
    text.append("tool", style=ACCENT)
    text.append("sift", style=f"bold {ACCENT2}")
    text.append(f"  v{__version__}\n", style=MUTED)
    text.append(TAGLINE, style="italic")
    return text


def header(console: Console) -> Table:
    grid = Table.grid(padding=(0, 2))
    # Half blocks without their colours are noise, so plain output gets the wordmark alone.
    grid.add_row(*([] if console.no_color else [logo()]), wordmark())
    return grid


def human_tokens(n: int) -> str:
    if n >= 10_000:
        return f"{n / 1000:.0f}k"
    if n >= 1000:
        return f"{n / 1000:.1f}k"
    return str(n)


def show(console: Console, body: Any, title: str = "") -> None:
    """A panel in a terminal; plain lines when piped or redirected."""
    if console.is_terminal:
        console.print(
            Panel(body, title=title or None, title_align="left", box=_box(console),
                  border_style=MUTED, padding=(1, 2))
        )  # fmt: skip
    else:
        if title:
            console.print(title)
        console.print(body)


# --- serve ---------------------------------------------------------------------------------


def check_backend(url: str) -> tuple[bool, str]:
    import httpx

    try:
        resp = httpx.get(url.rstrip("/") + "/models", timeout=3.0)
    except httpx.HTTPError as err:
        return False, type(err).__name__
    if resp.status_code >= 500:
        return False, f"HTTP {resp.status_code}"
    try:
        models = len(resp.json().get("data", []))
    except (ValueError, AttributeError):
        return True, f"HTTP {resp.status_code}"
    return True, f"{models} model{'s' * (models != 1)}"


def _setting_rows(s: Settings, reachable: bool, detail: str) -> Table:
    grid = Table.grid(padding=(0, 3))
    grid.add_column(style=MUTED, no_wrap=True)
    grid.add_column()
    url = f"http://{'localhost' if s.host in ('127.0.0.1', '0.0.0.0') else s.host}:{s.port}/v1"
    # assemble, not Text(style=...): a cell's padding takes the Text's own style (underline)
    grid.add_row("Paste into your app", Text.assemble((url, f"underline {ACCENT}")))
    status = Text.assemble(("✓ reachable", GOOD) if reachable else ("✗ not reachable", BAD))
    status.append(f"  {s.backend_url}  ({detail})", style="default")
    grid.add_row("Backend", status)
    r = s.routing
    routing = (
        f"{r.strategy} · up to {r.max_tools} tools · {r.budget_share:.0%} of context"
        if r.routing_enabled
        else "off: tools pass through untouched"
    )
    grid.add_row("Routing", routing)
    ctx = f"{s.context_length:,} tokens" if s.context_length else "read from Ollama, else 8,192"
    grid.add_row("Context", ctx)
    if s.config_path:
        grid.add_row("Config", str(s.config_path))
    else:
        grid.add_row("Config", f"defaults (no file at {default_config_path()})")
    privacy = (
        f"local only · log {'on' if s.log_enabled else 'off'}"
        f" · stats {'on (local, sends nothing)' if s.stats_enabled else 'off'}"
    )
    grid.add_row("Privacy", privacy)
    return grid


def request_line(record: Any) -> Text:
    """One line per request: time, model, tools in -> out, tokens, categories, speed."""
    line = Text()  # fits 80 columns; the optional notes at the end may wrap
    line.append(time.strftime("%H:%M:%S "), style=MUTED)
    line.append(f"{record.model[:12]:<12} ", style="bold")
    line.append(f"{record.tools_in:>4}→{record.tools_out:<2} tools ", style=ACCENT)
    tokens = ""
    if record.tokens_in:
        tokens = f"{human_tokens(record.tokens_in):>5}→{human_tokens(record.tokens_out):<5} tok"
    line.append(f"{tokens:<15} ")
    cats = "·".join(record.categories) or record.strategy
    line.append(f"{cats[:13]:<13} ", style="yellow" if record.fallback else "")
    line.append(f"{record.routing_ms:5.0f} ms ", style=MUTED)
    ok = record.status < 400
    line.append(f"{'✓' if ok else '✗'} {record.status}", style=GOOD if ok else BAD)
    if record.search_rounds:
        line.append(f" search x{record.search_rounds}", style="yellow")
    if record.fallback:  # the category column already says "fallback"
        line.append(f" ({record.fallback})", style="yellow")
    return line


def cmd_serve(args: argparse.Namespace, console: Console) -> int:
    import uvicorn

    from toolsift.proxy import Proxy, RequestRecord
    from toolsift.stats import RoutingLog, Stats

    settings = load_settings(args.config, host=args.host, port=args.port, backend_url=args.backend)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(message)s",
        handlers=[RichHandler(console=console, show_path=False, markup=False)],
    )
    logging.getLogger("httpx").setLevel(logging.WARNING)  # its per-request INFO lines are noise
    reachable, detail = check_backend(settings.backend_url)
    show(console, Group(header(console), Text(), _setting_rows(settings, reachable, detail)))
    if not reachable:
        console.print(
            f"  [{BAD}]![/] Start your backend (e.g. [bold]ollama serve[/]) or set "
            "server.backend_url; toolsift will keep trying on each request."
        )
    sinks: list[Any] = []
    if args.verbose:
        sinks.append(lambda r: console.print(request_line(r)))
    if settings.log_enabled:
        sinks.append(RoutingLog(settings.log_path).add)
    if settings.stats_enabled:
        sinks.append(Stats(settings.stats_path).add)

    def on_request(record: RequestRecord) -> None:
        for sink in sinks:
            try:
                sink(record)
            except Exception:
                logging.getLogger("toolsift").exception("request hook failed")

    proxy = Proxy(settings, on_request=on_request)
    console.print(f"  [{MUTED}]Waiting for requests… (Ctrl+C to stop)[/]")
    uvicorn.run(proxy.app, host=settings.host, port=settings.port, log_level="warning")
    return 0


# --- route ---------------------------------------------------------------------------------


def load_tools(path: Path | None) -> list[Any]:
    if path is None:
        text = resources.files("toolsift.data").joinpath("demo_tools.json").read_text("utf-8")
    else:
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as err:
            raise ToolsiftError(
                f"can't read {path}: {err.strerror}", hint="check the path"
            ) from None
    try:
        data = json.loads(text)
    except ValueError as err:
        raise ToolsiftError(
            f"{path} isn't JSON: {err}", hint="pass an OpenAI tools array"
        ) from None
    tools = data.get("tools") if isinstance(data, dict) else data
    if not isinstance(tools, list):
        raise ToolsiftError(
            f"{path} has no tools array", hint='use [...] or {"tools": [...]} of OpenAI tools'
        )
    return tools


def cmd_route(args: argparse.Namespace, console: Console) -> int:
    from toolsift.routing import (
        SEARCH_TOOL_NAME,
        TokenCounter,
        ToolIndexCache,
        select_tools,
    )
    from toolsift.routing.categories import assign_categories
    from toolsift.routing.index import parse_tools

    settings = load_settings(args.config)
    config = settings.routing
    changes: dict[str, Any] = {"context_length": args.context_length or settings.context_length}
    if not changes["context_length"]:
        changes["context_length"] = config.context_length
    if args.strategy:
        changes["strategy"] = args.strategy
    if args.max_tools:
        changes["max_tools"] = args.max_tools
        changes["min_tools"] = min(config.min_tools, args.max_tools)
    config = replace(config, **changes)
    tools = load_tools(args.tools)
    messages = [{"role": "user", "content": args.prompt}]
    counter, cache = TokenCounter(), ToolIndexCache()
    select_tools(tools, messages, config, cache, counter)  # warm the index, as a server would
    start = time.perf_counter()
    sel = select_tools(tools, messages, config, cache, counter)
    ms = (time.perf_counter() - start) * 1000
    expl = sel.explanation

    tokens_in = sum(counter.count_tool(t) for t in tools)
    tokens_out = sum(counter.count_tool(t) for t in sel.tools)
    summary = Table.grid(padding=(0, 3))
    summary.add_column(style=MUTED, no_wrap=True)
    summary.add_column()
    summary.add_row("Prompt", Text(args.prompt, style="italic"))
    shrink = Text()
    shrink.append(f"{len(tools)} tools · {human_tokens(tokens_in)} tokens", style="bold")
    shrink.append("  →  ")
    shrink.append(f"{len(sel.tools)} tools · {tokens_out:,} tokens", style=ACCENT)
    budget = expl.get("budget", config.tool_budget)
    shrink.append(f"   (budget {budget:,} of {config.context_length:,} context)", style=MUTED)
    summary.add_row("Sent", shrink)
    if expl.get("categories") is not None:
        cats = " + ".join(expl["categories"]) or "none (flat ranking)"
        summary.add_row(
            "Categories",
            f"{cats}   [{MUTED}]{expl['mode']}, confidence {expl['confidence']:.2f}[/]",
        )
    level = expl.get("shorten_level")
    levels = {0: "none: original descriptions", 1: "first sentence, params cut to 80 chars",
              2: "first sentence, param descriptions removed"}  # fmt: skip
    if level is not None:
        summary.add_row("Shortening", f"level {level}: {levels[level]}")
    summary.add_row("Strategy", f"{expl['strategy']}   [{MUTED}]routed in {ms:.1f} ms[/]")

    rank = {name: i + 1 for i, name in enumerate(expl.get("chosen", ()))}
    table = Table(box=_box(console), header_style=ACCENT, border_style=MUTED)
    table.add_column("#", justify="right", style=MUTED)
    table.add_column("Tool", style="bold", overflow="fold")
    table.add_column("Category")
    table.add_column("Tokens", justify="right")
    table.add_column("Why")
    parsed = parse_tools(sel.tools)
    for i, (raw, tool) in enumerate(zip(sel.tools, parsed, strict=True), start=1):
        name = tool.name or "(unnamed)"
        if name == SEARCH_TOOL_NAME and expl.get("search_tool_added") and i == len(sel.tools):
            why, cats = Text("virtual: finds the rest", style=ACCENT2), "-"
        elif name in rank:
            why, cats = Text(f"rank {rank[name]}"), " · ".join(assign_categories(tool))
        else:
            why = Text("pinned" if expl.get("pinned") else "passed through", style="yellow")
            cats = " · ".join(assign_categories(tool))
        table.add_row(str(i), escape(name), cats, f"{counter.count_tool(raw):,}", why)

    console.print(header(console))
    console.print()
    show(console, summary, title=" dry run ")
    console.print(table)
    if not args.tools:
        console.print(
            f"[{MUTED}]Demo catalog: 100 real MCP tools. Use --tools FILE for your own list.[/]"
        )
    return 0


# --- stats and config -----------------------------------------------------------------------


def cmd_stats(args: argparse.Namespace, console: Console) -> int:
    from rich.syntax import Syntax

    from toolsift.stats import Stats

    settings = load_settings(args.config)
    payload = Stats(settings.stats_path).payload()
    state = "on" if settings.stats_enabled else "off"
    console.print(
        f"Stats are [bold]{state}[/] and stored at {escape(str(settings.stats_path))}.\n"
        "Version 1 never sends them anywhere. This is exactly what an opt-in report would hold:"
    )
    text = json.dumps(payload, indent=2)
    console.print(Syntax(text, "json", theme="ansi_dark") if console.is_terminal else text)
    return 0


def cmd_config(args: argparse.Namespace, console: Console) -> int:
    from toolsift.config import describe

    path = args.config or default_config_path()
    if args.init:
        if path.exists() and not args.force:
            raise ToolsiftError(f"{path} already exists", hint="add --force to overwrite it")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(DEFAULT_TOML, encoding="utf-8")
        console.print(f"[{GOOD}]✓[/] wrote {escape(str(path))}")
        return 0
    settings = load_settings(args.config)
    exists = "found" if path.exists() else "not found: using defaults"
    console.print(f"Config file: {escape(str(path))} ({exists})")
    console.print_json(json.dumps(describe(settings), default=str))
    return 0


# --- entry point ----------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="toolsift",
        description="A local OpenAI-compatible proxy that sends small models only the tools "
        "they need.",
    )
    parser.add_argument("--version", action="store_true", help="print the version and exit")
    parser.add_argument("--no-color", action="store_true", help="plain text, no colour")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND")

    def with_config(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
        p.add_argument("--config", type=Path, help="TOML config file (default: platform folder)")
        p.add_argument("--no-color", action="store_true", default=argparse.SUPPRESS)
        return p

    serve = with_config(sub.add_parser("serve", help="run the proxy"))
    serve.add_argument("--host", help="address to listen on (default 127.0.0.1)")
    serve.add_argument("--port", type=int, help="port to listen on (default 8484)")
    serve.add_argument("--backend", help="backend base URL (default http://localhost:11434/v1)")
    serve.add_argument("-v", "--verbose", action="store_true", help="one line per request")

    route = with_config(sub.add_parser("route", help="show which tools a prompt would get"))
    route.add_argument("prompt", help="a sample user message")
    route.add_argument("--dry-run", action="store_true", help="accepted; route never calls a model")
    route.add_argument("--tools", type=Path, help="JSON file with an OpenAI tools array")
    route.add_argument("--context-length", type=int, help="model context (default 8192)")
    route.add_argument("--strategy", choices=["two_step", "flat"])
    route.add_argument("--max-tools", type=int)

    stats = with_config(sub.add_parser("stats", help="show the local stats payload"))
    stats.add_argument("--preview", action="store_true", help="print the exact payload")

    config = with_config(sub.add_parser("config", help="show or create the config file"))
    config.add_argument("--init", action="store_true", help="write a commented default file")
    config.add_argument("--force", action="store_true", help="overwrite with --init")
    return parser


COMMANDS = {"serve": cmd_serve, "route": cmd_route, "stats": cmd_stats, "config": cmd_config}


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    console = make_console(args.no_color)
    if args.version:
        console.print(f"toolsift {__version__}")
        return 0
    if not args.command:
        console.print(header(console))
        console.print()
        parser.print_help()
        return 0
    try:
        return COMMANDS[args.command](args, console)
    except ToolsiftError as err:
        console.print(f"[bold {BAD}]error:[/] {escape(err.message)}")
        if err.hint:
            console.print(f"[{MUTED}]hint:[/] {escape(err.hint)}")
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
