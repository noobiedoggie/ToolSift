"""Start each pinned MCP server over stdio and save its real `tools/list` answer.

Usage: uv run python bench/collect_tools.py [server_id ...]

Each server gets dummy credentials, a throwaway home folder, a small environment
allow-list and a 180-second limit. Results go to bench/data/servers/<id>.json.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import signal
import sys
import tempfile
from pathlib import Path
from typing import Any

DATA_DIR = Path(__file__).parent / "data" / "servers"
TIMEOUT_S = 180
PROTOCOL_VERSION = "2025-06-18"

# Only these variables reach a server; HOME and TMPDIR are replaced.
ENV_ALLOW = (
    "PATH", "LANG", "LC_ALL", "SYSTEMROOT", "COMSPEC", "PATHEXT",
    "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy",
    "SSL_CERT_FILE", "NODE_EXTRA_CA_CERTS", "REQUESTS_CA_BUNDLE", "UV_SYSTEM_CERTS",
)  # fmt: skip

AWS = {"AWS_REGION": "us-east-1", "AWS_ACCESS_KEY_ID": "AKIADUMMY", "AWS_SECRET_ACCESS_KEY": "x"}


def _npm(pkg: str, version: str, *args: str) -> list[str]:
    return ["npx", "-y", f"{pkg}@{version}", *args]


def _uvx(pkg: str, version: str, cmd: str | None = None, *args: str) -> list[str]:
    return ["uvx", "--from", f"{pkg}=={version}", cmd or pkg, *args]


# id -> (command, extra env, license). {home} is replaced with the throwaway home folder.
SERVERS: dict[str, tuple[list[str], dict[str, str], str]] = {
    "blender": (_uvx("blender-mcp", "2.0.0"), {}, "MIT"),
    "circleci": (
        _npm("@circleci/mcp-server-circleci", "0.21.0"), {"CIRCLECI_TOKEN": "dummy"},
        "Apache-2.0"),
    "kubernetes": (_npm("mcp-server-kubernetes", "4.2.5"), {}, "MIT"),
    "pinecone": (
        _npm("@pinecone-database/mcp", "0.4.0"), {"PINECONE_API_KEY": "dummy"}, "Apache-2.0"),
    "puppeteer": (_npm("@modelcontextprotocol/server-puppeteer", "2025.5.12"), {}, "MIT"),
    "aws-billing-cost-management": (
        _uvx("awslabs.billing-cost-management-mcp-server", "0.0.49"), AWS, "Apache-2.0"),
    "aws-cloudwatch": (_uvx("awslabs.cloudwatch-mcp-server", "0.3.2"), AWS, "Apache-2.0"),
    "aws-dataprocessing": (
        _uvx("awslabs.aws-dataprocessing-mcp-server", "0.2.4"), AWS, "Apache-2.0"),
    "aws-documentation": (
        _uvx("awslabs.aws-documentation-mcp-server", "1.2.8"), AWS, "Apache-2.0"),
    "aws-dynamodb": (_uvx("awslabs.dynamodb-mcp-server", "2.1.12"), AWS, "Apache-2.0"),
    "aws-eks": (_uvx("awslabs.eks-mcp-server", "0.2.6"), AWS, "Apache-2.0"),
    "aws-iam": (_uvx("awslabs.iam-mcp-server", "1.1.5"), AWS, "Apache-2.0"),
    "aws-pricing": (_uvx("awslabs.aws-pricing-mcp-server", "1.1.3"), AWS, "Apache-2.0"),
    "aws-s3-tables": (_uvx("awslabs.s3-tables-mcp-server", "0.1.2"), AWS, "Apache-2.0"),
    "azure": (_npm("@azure/mcp", "3.0.3", "server", "start"), {}, "MIT"),
    "azure-devops": (_npm("@azure-devops/mcp", "2.11.1", "dummyorg"), {}, "MIT"),
    "brave-search": (
        _npm("@modelcontextprotocol/server-brave-search", "0.6.2"),
        {"BRAVE_API_KEY": "dummy"}, "MIT"),
    "browserbase": (
        _npm("@browserbasehq/mcp-server-browserbase", "2.4.3"),
        {"BROWSERBASE_API_KEY": "dummy", "BROWSERBASE_PROJECT_ID": "dummy",
         "GEMINI_API_KEY": "dummy"}, "Apache-2.0"),
    "chrome-devtools": (_npm("chrome-devtools-mcp", "1.16.0"), {}, "Apache-2.0"),
    "context7": (_npm("@upstash/context7-mcp", "4.9.11"), {}, "MIT"),
    "desktop-commander": (_npm("@wonderwhy-er/desktop-commander", "0.3.6"), {}, "MIT"),
    "elasticsearch": (
        _npm("@elastic/mcp-server-elasticsearch", "0.3.1"),
        {"ES_URL": "http://localhost:9200", "ES_API_KEY": "dummy"}, "Apache-2.0"),
    "exa": (_npm("exa-mcp-server", "3.5.2"), {"EXA_API_KEY": "dummy"}, "MIT"),
    "fetch": (_uvx("mcp-server-fetch", "2026.12.11"), {}, "MIT"),
    "filesystem": (
        _npm("@modelcontextprotocol/server-filesystem", "2.4.3", "{home}"), {}, "MIT"),
    "firecrawl": (_npm("firecrawl-mcp", "3.43.1"), {"FIRECRAWL_API_KEY": "fc-dummy"}, "MIT"),
    "git": (_uvx("mcp-server-git", "2026.12.11", None, "--repository", "{home}"), {}, "MIT"),
    "github": (
        _npm("@modelcontextprotocol/server-github", "2025.4.8"),
        {"GITHUB_PERSONAL_ACCESS_TOKEN": "dummy"}, "MIT"),
    "gitlab": (
        _npm("@modelcontextprotocol/server-gitlab", "2025.4.25"),
        {"GITLAB_PERSONAL_ACCESS_TOKEN": "dummy",
         "GITLAB_API_URL": "https://gitlab.com/api/v4"}, "MIT"),
    "google-maps": (
        _npm("@modelcontextprotocol/server-google-maps", "0.6.2"),
        {"GOOGLE_MAPS_API_KEY": "dummy"}, "MIT"),
    "google-workspace": (
        _uvx("workspace-mcp", "2.10.2"),
        {"GOOGLE_OAUTH_CLIENT_ID": "dummy", "GOOGLE_OAUTH_CLIENT_SECRET": "dummy"}, "MIT"),
    "heroku": (_npm("@heroku/mcp-server", "1.3.0"), {"HEROKU_API_KEY": "dummy"}, "Apache-2.0"),
    "hubspot": (
        _npm("@hubspot/mcp-server", "0.4.0"), {"PRIVATE_APP_ACCESS_TOKEN": "dummy"}, "MIT"),
    "mapbox": (_npm("@mapbox/mcp-server", "0.20.0"), {"MAPBOX_ACCESS_TOKEN": "pk.dummy"}, "MIT"),
    "memory": (_npm("@modelcontextprotocol/server-memory", "2.2.3"), {}, "MIT"),
    "mongodb": (_npm("mongodb-mcp-server", "3.6.0"), {}, "Apache-2.0"),
    "netlify": (_npm("@netlify/mcp", "1.23.0"), {}, "ISC"),
    "notionapi": (_npm("@notionhq/notion-mcp-server", "2.6.2"), {"NOTION_TOKEN": "dummy"}, "MIT"),
    "playwright": (_npm("@playwright/mcp", "0.0.87", "--headless"), {}, "Apache-2.0"),
    "postgres": (
        _npm("@modelcontextprotocol/server-postgres", "0.6.2", "postgresql://localhost/dummy"),
        {}, "MIT"),
    "shopify-dev": (_npm("@shopify/dev-mcp", "1.19.7"), {}, "ISC"),
    "slack": (
        _npm("@modelcontextprotocol/server-slack", "2025.4.25"),
        {"SLACK_BOT_TOKEN": "xoxb-dummy", "SLACK_TEAM_ID": "T00000000"}, "MIT"),
    "supabase": (
        _npm("@supabase/mcp-server-supabase", "0.21.0", "--access-token", "dummy"),
        {}, "Apache-2.0"),
    "tavily": (_npm("tavily-mcp", "0.2.22"), {"TAVILY_API_KEY": "tvly-dummy"}, "MIT"),
    "time": (_uvx("mcp-server-time", "2026.12.5"), {}, "MIT"),
    "unity": (_uvx("mcpforunityserver", "10.3.0", "mcp-for-unity"), {}, "MIT"),
}  # fmt: skip


class _Rpc:
    def __init__(self, proc: asyncio.subprocess.Process) -> None:
        self.proc = proc
        self.next_id = 0

    async def send(self, method: str, params: dict[str, Any] | None = None) -> None:
        msg: dict[str, Any] = {"jsonrpc": "2.0", "method": method}
        if params is not None:
            msg["params"] = params
        assert self.proc.stdin is not None
        self.proc.stdin.write((json.dumps(msg) + "\n").encode())
        await self.proc.stdin.drain()

    async def call(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        self.next_id += 1
        req_id = self.next_id
        msg = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write((json.dumps(msg) + "\n").encode())
        await self.proc.stdin.drain()
        while True:
            line = await self.proc.stdout.readline()
            if not line:
                raise RuntimeError("server closed stdout")
            try:
                reply = json.loads(line)
            except json.JSONDecodeError:
                continue  # some servers log to stdout
            if isinstance(reply, dict) and reply.get("id") == req_id:
                if "error" in reply:
                    raise RuntimeError(f"{method} failed: {reply['error']}")
                return reply["result"]


async def _list_tools(proc: asyncio.subprocess.Process) -> list[dict[str, Any]]:
    rpc = _Rpc(proc)
    await rpc.call(
        "initialize",
        {
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "routerbench", "version": "1"},
        },
    )
    await rpc.send("notifications/initialized")
    tools: list[dict[str, Any]] = []
    cursor: str | None = None
    while True:
        result = await rpc.call("tools/list", {"cursor": cursor} if cursor else {})
        tools.extend(result.get("tools", []))
        cursor = result.get("nextCursor")
        if not cursor:
            return tools


def _kill_tree(proc: asyncio.subprocess.Process) -> None:
    # npx and uvx start the real server as a child: kill the whole group, or an orphan
    # keeps stdout open and proc.wait() never returns.
    if sys.platform != "win32":
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
    elif proc.returncode is None:
        proc.kill()


async def collect(server_id: str, cache: Path) -> str:
    cmd, extra_env, license_id = SERVERS[server_id]
    with tempfile.TemporaryDirectory(prefix=f"rb-{server_id}-") as home:
        if server_id == "git":
            await (await asyncio.create_subprocess_exec("git", "init", "-q", home)).wait()
        env = {k: v for k, v in os.environ.items() if k in ENV_ALLOW}
        env |= {"HOME": home, "USERPROFILE": home, "TMPDIR": home, "CI": "1"}
        env |= {"npm_config_cache": str(cache / "npm"), "UV_CACHE_DIR": str(cache / "uv")}
        env |= extra_env
        argv = [a.replace("{home}", home) for a in cmd]
        exe = shutil.which(argv[0]) or argv[0]
        proc = await asyncio.create_subprocess_exec(
            exe, *argv[1:], cwd=home, env=env,
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL, limit=2**24,
            start_new_session=sys.platform != "win32",
        )  # fmt: skip
        try:
            tools = await asyncio.wait_for(_list_tools(proc), TIMEOUT_S)
        finally:
            _kill_tree(proc)
            await proc.wait()
    out = {
        "server": server_id,
        "command": cmd,
        "license": license_id,
        "tools": tools,
    }
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / f"{server_id}.json"
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return f"{server_id}: {len(tools)} tools"


async def main(ids: list[str]) -> int:
    unknown = [i for i in ids if i not in SERVERS]
    if unknown:
        print(f"unknown server ids: {unknown}", file=sys.stderr)
        return 2
    cache = Path(tempfile.gettempdir()) / "routerbench-cache"
    sem = asyncio.Semaphore(4)
    failed = 0

    async def one(sid: str) -> None:
        nonlocal failed
        async with sem:
            try:
                print(await collect(sid, cache), flush=True)
            except Exception as exc:  # report and continue with the others
                failed += 1
                print(f"{sid}: FAILED {type(exc).__name__}: {exc}", flush=True)

    await asyncio.gather(*(one(s) for s in ids or SERVERS))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main(sys.argv[1:])))
