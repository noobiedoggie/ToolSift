"""Local aggregate counters and the optional routing log. Version 1 sends nothing anywhere."""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from toolsift import __version__
from toolsift.proxy import RequestRecord

# The only fields a stats payload may ever hold: counts, never text.
ALLOWED_FIELDS = (
    "requests", "routed", "passed_through", "fallbacks", "errors",
    "search_rounds", "tools_in", "tools_out", "tokens_in", "tokens_out",
)  # fmt: skip


class Stats:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self.counts = dict.fromkeys(ALLOWED_FIELDS, 0)
        try:
            saved = json.loads(path.read_text(encoding="utf-8"))
            for key in ALLOWED_FIELDS:
                value = saved.get("counts", {}).get(key)
                if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                    self.counts[key] = value
        except (OSError, ValueError, AttributeError):
            pass

    def add(self, record: RequestRecord) -> None:
        with self._lock:
            c = self.counts
            c["requests"] += 1
            if record.strategy in ("two_step", "flat"):
                c["routed"] += 1
            elif record.strategy == "pass_through":
                c["passed_through"] += 1
            c["fallbacks"] += record.fallback is not None
            c["errors"] += record.status >= 400
            c["search_rounds"] += record.search_rounds
            c["tools_in"] += record.tools_in
            c["tools_out"] += record.tools_out
            c["tokens_in"] += record.tokens_in
            c["tokens_out"] += record.tokens_out
            self._save()

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"counts": self.counts}), encoding="utf-8")
        os.replace(tmp, self.path)

    def payload(self) -> dict[str, Any]:
        """Exactly what a future opt-in report would contain."""
        return {"version": __version__, "counts": {k: int(self.counts[k]) for k in ALLOWED_FIELDS}}


class RoutingLog:
    """A local JSONL file, one line per request: counts and chosen tool names, no messages."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)

    def add(self, record: RequestRecord) -> None:
        line = json.dumps({"time": round(time.time(), 3)} | asdict(record), ensure_ascii=False)
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
