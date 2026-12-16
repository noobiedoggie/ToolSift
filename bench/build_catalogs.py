"""Build the two benchmark catalogs from bench/data/servers/*.json, byte-identical every run.

catalog_1000.json: every collected tool. catalog_100.json: a typical personal setup of 100.
Tool names become `<server>__<tool>` (OpenAI names allow [A-Za-z0-9_-], at most 64 chars).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

DATA = Path(__file__).parent / "data"

# server -> tool names to keep (None = all), in the order the server lists them.
SMALL: dict[str, set[str] | None] = {
    "filesystem": None,
    "git": None,
    "github": None,
    "fetch": None,
    "brave-search": None,
    "memory": None,
    "time": None,
    "slack": None,
    "postgres": None,
    "google-workspace": {
        "search_gmail_messages", "get_gmail_message_content", "send_gmail_message",
        "draft_gmail_message", "list_calendars", "get_events", "manage_event",
        "query_freebusy", "search_docs", "get_doc_content", "create_doc",
    },
    "blender": {
        "get_scene_info", "execute_blender_code", "look", "generate_3d", "generate_image",
        "generate_video", "render_cloud", "search_assets", "import_asset",
    },
}  # fmt: skip


def openai_name(server: str, tool: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", f"{server}__{tool}")[:64]


def to_openai(server: str, tool: dict[str, Any]) -> dict[str, Any]:
    params = tool.get("inputSchema") or {"type": "object", "properties": {}}
    return {
        "type": "function",
        "function": {
            "name": openai_name(server, tool["name"]),
            "description": tool.get("description") or "",
            "parameters": params,
        },
    }


def load_servers() -> dict[str, list[dict[str, Any]]]:
    servers = {}
    for path in sorted((DATA / "servers").glob("*.json")):
        servers[path.stem] = json.loads(path.read_text(encoding="utf-8"))["tools"]
    return servers


def build(servers: dict[str, list[dict[str, Any]]]) -> tuple[list[Any], list[Any]]:
    full = [to_openai(s, t) for s, tools in servers.items() for t in tools]
    names = [t["function"]["name"] for t in full]
    dupes = {n for n in names if names.count(n) > 1}
    if dupes:
        raise SystemExit(f"duplicate tool names: {sorted(dupes)}")
    small = [
        to_openai(s, t)
        for s, keep in SMALL.items()
        for t in servers.get(s, [])
        if keep is None or t["name"] in keep
    ]
    return full, small


def write(path: Path, tools: list[Any]) -> None:
    path.write_bytes((json.dumps(tools, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))


def main() -> int:
    full, small = build(load_servers())
    if len(small) != 100:
        print(f"catalog_100 has {len(small)} tools, expected 100", file=sys.stderr)
        return 1
    write(DATA / "catalog_1000.json", full)
    write(DATA / "catalog_100.json", small)
    print(f"catalog_1000: {len(full)} tools; catalog_100: {len(small)} tools")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
