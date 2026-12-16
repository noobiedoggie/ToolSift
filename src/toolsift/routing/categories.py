"""Thirteen tool categories, a map of well-known MCP servers, and category assignment."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

from toolsift.routing.bm25 import Bm25
from toolsift.routing.models import Tool
from toolsift.routing.tokenize import tokenize


@dataclass(frozen=True, slots=True)
class Category:
    name: str
    description: str  # documentation only: never scored
    keywords: tuple[str, ...]


# The order of this tuple breaks every tie.
CATEGORIES: tuple[Category, ...] = (
    Category(
        "code",
        "Write, run, test, debug and review source code and software projects.",
        (
            "code", "function", "class", "bug", "debug", "test", "tests", "compile", "build",
            "lint", "refactor", "script", "python", "javascript", "typescript", "snippet",
            "source", "stacktrace", "package", "dependency", "format", "formatter",
        ),
    ),
    Category(
        "files",
        "Read, write, move, list and search files and folders on disk.",
        (
            "file", "files", "folder", "folders", "directory", "directories", "path", "paths",
            "read", "write", "save", "move", "rename", "copy", "disk", "readme", "txt",
            "contents", "tree",
        ),
    ),
    Category(
        "git",
        "Version control: commits, branches, diffs, pull requests and repository hosting.",
        (
            "git", "commit", "commits", "branch", "branches", "merge", "diff", "repo", "repos",
            "repository", "repositories", "pull", "push", "issue", "issues", "pr", "rebase",
            "checkout", "stash", "github", "gitlab", "changes", "staged",
        ),
    ),
    Category(
        "web",
        "Browse websites, open URLs, click and fill pages, take screenshots, fetch web content.",
        (
            "web", "website", "websites", "webpage", "browser", "browse", "url", "urls", "link",
            "links", "navigate", "click", "screenshot", "html", "fetch", "download", "site",
            "tab", "scrape", "http", "https",
        ),
    ),
    Category(
        "search",
        "Search the internet and look up news, facts and answers.",
        (
            "search", "lookup", "google", "news", "internet", "online", "latest", "answer",
            "research", "articles", "bing", "brave",
        ),
    ),
    Category(
        "email",
        "Read, write, send and organise email messages and inboxes.",
        (
            "email", "emails", "mail", "mailbox", "inbox", "reply", "forward", "draft",
            "drafts", "attachment", "gmail", "outlook", "subject", "unread", "recipient",
            "recipients",
        ),
    ),
    Category(
        "calendar",
        "Meetings, events, schedules, reminders and availability.",
        (
            "calendar", "calendars", "event", "events", "meeting", "meetings", "schedule",
            "appointment", "reminder", "tomorrow", "today", "week", "availability", "invite",
            "agenda", "attendees",
        ),
    ),
    Category(
        "docs",
        "Documents, notes, wikis and pages in tools like Notion or Google Docs.",
        (
            "doc", "docs", "document", "documents", "note", "notes", "notion", "wiki", "page",
            "pages", "drive", "spreadsheet", "sheet", "slides", "workspace",
        ),
    ),
    Category(
        "chat",
        "Team chat: channels, direct messages and threads in Slack, Discord or similar.",
        (
            "chat", "slack", "discord", "channel", "channels", "message", "messages", "dm",
            "thread", "threads", "team", "teams", "mention",
        ),
    ),
    Category(
        "data",
        "Databases, SQL, tables, records, analytics, stored memory and knowledge graphs.",
        (
            "data", "database", "databases", "sql", "table", "tables", "rows", "records",
            "columns", "postgres", "sqlite", "csv", "analytics", "memory", "remember",
            "entity", "entities", "knowledge", "graph", "nodes", "observations", "relations",
        ),
    ),
    Category(
        "3d",
        "3D modelling and scenes: meshes, materials, cameras, lighting and rendering.",
        (
            "3d", "blender", "mesh", "meshes", "scene", "cube", "sphere", "camera", "material",
            "render", "animation", "texture", "vertex", "polygon", "modifier", "primitive",
        ),
    ),
    Category(
        "system",
        "Run shell commands and manage the computer: processes, terminal, time and settings.",
        (
            "shell", "terminal", "command", "commands", "execute", "process", "processes",
            "bash", "powershell", "system", "time", "timezone", "kill", "install",
        ),
    ),
    # No keywords: "other" is only the fallback, it never wins on score.
    Category("other", "Tools that fit no other category.", ()),
)  # fmt: skip

CATEGORY_NAMES: tuple[str, ...] = tuple(c.name for c in CATEGORIES)
OTHER = "other"

# Built-in server map. It overrides keyword scoring.
SERVER_CATEGORIES: Mapping[str, tuple[str, ...]] = MappingProxyType(
    {
        "filesystem": ("files",),
        "git": ("git",),
        "github": ("git", "code"),
        "gitlab": ("git", "code"),
        "playwright": ("web",),
        "puppeteer": ("web",),
        "browser": ("web",),
        "fetch": ("web",),
        "brave-search": ("search",),
        "tavily": ("search",),
        "exa": ("search",),
        "gmail": ("email",),
        "google-calendar": ("calendar",),
        "calendar": ("calendar",),
        "notion": ("docs",),
        "notionapi": ("docs",),  # the official Notion server's default name
        "gdrive": ("docs",),
        "google-drive": ("docs",),
        "slack": ("chat",),
        "discord": ("chat",),
        "postgres": ("data",),
        "sqlite": ("data",),
        "supabase": ("data",),
        "memory": ("data",),
        "blender": ("3d",),
        "shell": ("system",),
        "terminal": ("system",),
        "desktop-commander": ("system",),
        "time": ("system",),
    }
)

RUNNER_UP_SHARE = 0.5


def server_prefix(name: str) -> str | None:
    """`mcp__github__create_issue` -> `github`; `mcp-server-git__x` -> `git`."""
    parts = name.lower().split("__")  # a single "_" is too ambiguous
    if parts and parts[0] == "mcp":
        parts = parts[1:]
    if len(parts) < 2 or not parts[0] or not parts[-1]:
        return None
    words = parts[0].replace("_", "-").split("-")
    while words and words[0] in ("mcp", "server"):
        words.pop(0)
    while words and words[-1] in ("mcp", "server"):
        words.pop()
    return "-".join(words) or None


def server_categories(prefix: str) -> tuple[str, ...] | None:
    """Try the whole prefix, then each shorter suffix by dashes: `claude-ai-gmail` -> gmail."""
    words = prefix.split("-")
    for start in range(len(words)):
        found = SERVER_CATEGORIES.get("-".join(words[start:]))
        if found is not None:
            return found
    return None


def _build_keyword_table() -> Mapping[str, tuple[float, ...]]:
    # BM25 sums one term per query word, so summing these rows equals running the query.
    index = Bm25([c.keywords for c in CATEGORIES])
    vocab = sorted({k for c in CATEGORIES for k in c.keywords})
    return MappingProxyType({word: tuple(index.scores([word])) for word in vocab})


_KEYWORD_TABLE = _build_keyword_table()


def keyword_scores(tokens: Sequence[str]) -> list[float]:
    """BM25 scores of `tokens` against each category's static keywords, in CATEGORIES order."""
    totals = [0.0] * len(CATEGORIES)
    for token in tokens:
        row = _KEYWORD_TABLE.get(token)
        if row is not None:
            for i, score in enumerate(row):
                totals[i] += score
    return totals


def ranked(scores: Sequence[float]) -> list[int]:
    """Category indices, best first; the CATEGORIES order breaks ties."""
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))


def assign_categories(
    tool: Tool,
    name_tokens: Sequence[str] | None = None,
    description_tokens: Sequence[str] | None = None,
) -> tuple[str, ...]:
    """Pass the tool's name and description tokens if you have them, to skip tokenizing."""
    if not tool.name:
        return (OTHER,)
    prefix = server_prefix(tool.name)
    if prefix is not None:
        known = server_categories(prefix)
        if known is not None:
            return known
    name = tokenize(tool.name) if name_tokens is None else list(name_tokens)
    desc = tokenize(tool.description) if description_tokens is None else list(description_tokens)
    scores = keyword_scores(name + name + desc)
    order = ranked(scores)
    best, second = order[0], order[1]
    if scores[best] <= 0:
        return (OTHER,)
    if scores[second] > 0 and scores[second] >= RUNNER_UP_SHARE * scores[best]:
        return (CATEGORY_NAMES[best], CATEGORY_NAMES[second])
    return (CATEGORY_NAMES[best],)
