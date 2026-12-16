"""The OpenAI-compatible proxy: trims the tool list, then forwards to one backend."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import time
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import Any

import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from toolsift import __version__
from toolsift.config import DEFAULT_CONTEXT_LENGTH, Settings
from toolsift.errors import DeniedToolError
from toolsift.routing import (
    SEARCH_TOOL_NAME,
    Selection,
    TokenCounter,
    ToolIndexCache,
    check_tool_choice,
    drop_denied,
    parse_search_query,
    parse_tools,
    search_selection,
    select_tools,
)
from toolsift.stream import StreamFilter, encode, sse_data

log = logging.getLogger("toolsift")

# Hop-by-hop and length headers are the HTTP client's job; everything else is forwarded.
_DROP_REQUEST_HEADERS = frozenset(
    {"host", "content-length", "connection", "keep-alive", "transfer-encoding", "te",
     "trailer", "upgrade", "proxy-authorization", "proxy-connection", "accept-encoding"}
)  # fmt: skip
_KEEP_RESPONSE_HEADERS = ("content-type", "cache-control", "x-request-id", "openai-model")


@dataclass(frozen=True, slots=True)
class RequestRecord:
    """What happened to one chat request. Holds no message text and no arguments."""

    model: str
    stream: bool
    tools_in: int
    tools_out: int
    tokens_in: int
    tokens_out: int
    strategy: str
    categories: tuple[str, ...]
    chosen: tuple[str, ...]
    routing_ms: float
    search_rounds: int
    fallback: str | None
    status: int


def error_response(status: int, message: str, code: str, hint: str = "") -> JSONResponse:
    text = f"{message}. {hint}" if hint else message
    body = {"error": {"message": text, "type": "toolsift_error", "code": code}}
    return JSONResponse(body, status_code=status)


def strip_search_calls(data: dict[str, Any]) -> dict[str, Any]:
    """Remove search_tools calls from a non-streamed completion, so the app never sees one."""
    for choice in data.get("choices") or []:
        message = choice.get("message") if isinstance(choice, dict) else None
        if not isinstance(message, dict) or not isinstance(message.get("tool_calls"), list):
            continue
        kept = [c for c in message["tool_calls"] if _call_name(c) != SEARCH_TOOL_NAME]
        if len(kept) == len(message["tool_calls"]):
            continue
        if kept:
            message["tool_calls"] = kept
        else:
            del message["tool_calls"]
            if message.get("content") is None:
                message["content"] = ""
            if choice.get("finish_reason") == "tool_calls":
                choice["finish_reason"] = "stop"
    return data


def _call_name(call: Any) -> str | None:
    fn = call.get("function") if isinstance(call, dict) else None
    return fn.get("name") if isinstance(fn, dict) else None


def _search_calls(data: Any) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """The first choice's message and its search_tools calls."""
    try:
        message = data["choices"][0]["message"]
        calls = message.get("tool_calls") or []
    except (KeyError, IndexError, TypeError, AttributeError):
        return None, []
    return message, [c for c in calls if _call_name(c) == SEARCH_TOOL_NAME]


def search_result_text(found: tuple[str, ...], offered: Selection, *, last: bool) -> str:
    if found:
        by_name = {
            t["function"]["name"]: t["function"].get("description", "")
            for t in offered.tools
            if isinstance(t, dict) and isinstance(t.get("function"), dict)
        }
        lines = [f"- {n}: {by_name.get(n, '')}".rstrip(": ") for n in found]
        text = "These tools are now available; call one directly:\n" + "\n".join(lines)
    else:
        text = "No other tools match. Use the tools you have, or answer without a tool."
    if last:
        text += "\nsearch_tools is no longer available: answer now."
    return text


class Proxy:
    def __init__(
        self,
        settings: Settings,
        *,
        transport: httpx.AsyncBaseTransport | None = None,
        on_request: Callable[[RequestRecord], None] | None = None,
    ) -> None:
        self.settings = settings
        self.client = httpx.AsyncClient(
            base_url=settings.backend_url,
            timeout=httpx.Timeout(settings.timeout_s, connect=10.0),
            transport=transport,
        )
        self.cache = ToolIndexCache()
        self.counter = TokenCounter()
        self.on_request = on_request
        self._contexts: dict[str, int] = {}
        self.app = Starlette(
            routes=[
                Route("/", self.root, methods=["GET"]),
                Route("/v1/chat/completions", self.chat, methods=["POST"]),
                Route("/v1/{path:path}", self.passthrough, methods=["GET", "POST", "DELETE"]),
            ],
            lifespan=self._lifespan,
        )

    @contextlib.asynccontextmanager
    async def _lifespan(self, _app: Starlette) -> AsyncIterator[None]:
        # Load the tokenizer now, so the first request isn't the one that waits for it.
        with contextlib.suppress(Exception):
            await asyncio.to_thread(self.counter.count_text, "warm up")
        yield
        await self.client.aclose()

    # --- plain forwarding ------------------------------------------------------------------

    def _headers(self, request: Request) -> dict[str, str]:
        return {k: v for k, v in request.headers.items() if k.lower() not in _DROP_REQUEST_HEADERS}

    def _unreachable(self, err: Exception) -> JSONResponse:
        log.warning("backend error: %s: %s", type(err).__name__, err)
        return error_response(
            502,
            f"toolsift can't reach backend at {self.settings.backend_url}",
            "backend_unreachable",
            "Check that the backend is running and server.backend_url is right",
        )

    @staticmethod
    def _relay(resp: httpx.Response, extra: Mapping[str, str] | None = None) -> Response:
        headers = {k: v for k, v in resp.headers.items() if k.lower() in _KEEP_RESPONSE_HEADERS}
        return Response(resp.content, resp.status_code, headers | dict(extra or {}))

    async def root(self, _request: Request) -> Response:
        return JSONResponse(
            {"name": "toolsift", "version": __version__, "backend": self.settings.backend_url}
        )

    async def passthrough(self, request: Request) -> Response:
        path = request.path_params["path"]
        try:
            resp = await self.client.request(
                request.method,
                path,
                params=request.query_params,
                content=await request.body(),
                headers=self._headers(request),
            )
        except httpx.TransportError as err:
            return self._unreachable(err)
        return self._relay(resp)

    async def _forward_raw(self, request: Request, raw: bytes) -> Response:
        """Send the request exactly as received: there is nothing to route."""
        headers = self._headers(request)
        try:
            req = self.client.build_request(
                "POST", "chat/completions", content=raw, headers=headers
            )
            resp = await self.client.send(req, stream=True)
        except httpx.TransportError as err:
            return self._unreachable(err)
        if "text/event-stream" not in resp.headers.get("content-type", ""):
            await resp.aread()
            await resp.aclose()
            return self._relay(resp)

        async def body() -> AsyncIterator[bytes]:
            try:
                async for part in resp.aiter_raw():
                    yield part
            finally:
                await resp.aclose()

        return StreamingResponse(body(), resp.status_code, media_type="text/event-stream")

    # --- routing ---------------------------------------------------------------------------

    async def context_length(self, model: str) -> int:
        """The config override, else num_ctx from Ollama's /api/show, else 8,192."""
        if self.settings.context_length:
            return self.settings.context_length
        if model in self._contexts:
            return self._contexts[model]
        found: int | None = None
        root = re.sub(r"/v1/?$", "", self.settings.backend_url.rstrip("/"))
        with contextlib.suppress(Exception):
            resp = await self.client.post(f"{root}/api/show", json={"model": model}, timeout=5.0)
            if resp.status_code == 200:
                params = resp.json().get("parameters") or ""
                match = re.search(r"^num_ctx\s+(\d+)", params, re.MULTILINE)
                found = int(match.group(1)) if match else None
        if found is None:
            log.info(
                "context length of model %r is unknown; using %d (set routing.context_length)",
                model,
                DEFAULT_CONTEXT_LENGTH,
            )
        self._contexts[model] = found or DEFAULT_CONTEXT_LENGTH
        return self._contexts[model]

    async def _select(
        self, tools: list[Any], messages: list[Any], model: str, tool_choice: Any
    ) -> tuple[Selection, Any, str | None, float]:
        """Route with a time limit. On error or timeout, fail open: the deny-filtered tools."""
        start = time.perf_counter()
        config = self.settings.routing
        fallback: str | None = None
        try:
            ctx = await self.context_length(model)
            config = replace(config, context_length=ctx)
            selection = await asyncio.wait_for(
                asyncio.to_thread(
                    select_tools, tools, messages, config, self.cache, self.counter, tool_choice
                ),
                self.settings.routing_timeout_ms / 1000,
            )
        except DeniedToolError:
            raise
        except TimeoutError:
            fallback = "timeout"
        except Exception:
            log.exception("routing failed; forwarding the original tools")
            fallback = "error"
        if fallback is not None:
            kept = drop_denied(parse_tools(tools), self.settings.routing.deny)
            selection = Selection(
                tuple(t.raw for t in kept), False, MappingProxyType({"strategy": "fallback"})
            )
        elif selection.explanation.get("search_tool_added") and not self.settings.max_search_rounds:
            # No search rounds allowed: never offer a tool nobody would answer.
            expl = dict(selection.explanation) | {"search_tool_added": False}
            selection = Selection(selection.tools[:-1], True, MappingProxyType(expl))
        return selection, config, fallback, (time.perf_counter() - start) * 1000

    async def chat(self, request: Request) -> Response:
        raw = await request.body()
        try:
            body = json.loads(raw)
        except ValueError:
            return await self._forward_raw(request, raw)
        tools = body.get("tools") if isinstance(body, dict) else None
        if not isinstance(tools, list) or not tools:
            return await self._forward_raw(request, raw)

        assert isinstance(body, dict)
        tool_choice = body.get("tool_choice")
        try:
            check_tool_choice(tool_choice, self.settings.routing.deny)
        except DeniedToolError as err:
            return error_response(400, err.message, "denied_tool", err.hint)
        raw_messages, raw_model = body.get("messages"), body.get("model")
        messages: list[Any] = raw_messages if isinstance(raw_messages, list) else []
        model = raw_model if isinstance(raw_model, str) else ""
        selection, config, fallback, routing_ms = await self._select(
            tools, messages, model, tool_choice
        )

        out = dict(body)  # every other field is forwarded unchanged
        _set_tools(out, selection)
        expl = selection.explanation
        headers = {
            "x-toolsift-tools": f"{len(tools)}->{len(selection.tools)}",
            "x-toolsift-categories": ",".join(expl.get("categories", ())) or "-",
        }
        if fallback:
            headers["x-toolsift-fallback"] = fallback
        searching = bool(expl.get("search_tool_added")) and self.settings.max_search_rounds > 0

        def record(status: int, rounds: int, final: Selection) -> None:
            if self.on_request is None:
                return
            fe = final.explanation
            self.on_request(
                RequestRecord(
                    model=model,
                    stream=bool(body.get("stream")),
                    tools_in=len(tools),
                    tools_out=len(final.tools),
                    tokens_in=int(expl.get("tokens_in", expl.get("tokens", 0))),
                    tokens_out=int(fe.get("tokens", expl.get("tokens", 0))),
                    strategy=str(expl.get("strategy", "")),
                    categories=tuple(expl.get("categories", ())),
                    chosen=tuple(fe.get("chosen", ())),
                    routing_ms=round(routing_ms, 2),
                    search_rounds=rounds,
                    fallback=fallback,
                    status=status,
                )
            )

        ctx = _Round(self, request, tools, tool_choice, config, searching)
        if body.get("stream"):
            return await ctx.stream(out, selection, headers, record)
        return await ctx.complete(out, selection, headers, record)


def _set_tools(body: dict[str, Any], selection: Selection) -> None:
    if selection.tools:
        body["tools"] = list(selection.tools)
    else:  # everything was denied: an empty list or a dangling tool_choice breaks backends
        body.pop("tools", None)
        body.pop("tool_choice", None)


@dataclass
class _Round:
    """One chat request and its backup search rounds."""

    proxy: Proxy
    request: Request
    tools: list[Any]
    tool_choice: Any
    config: Any
    searching: bool

    async def _next(
        self, body: dict[str, Any], current: Selection, message: dict[str, Any] | None,
        calls: list[dict[str, Any]], rounds: int,
    ) -> tuple[dict[str, Any], Selection]:  # fmt: skip
        """Answer the model's search_tools call(s) and build the next request."""
        query = parse_search_query(calls[0].get("function", {}).get("arguments"))
        last = rounds >= self.proxy.settings.max_search_rounds
        proxy = self.proxy
        selection, found = await asyncio.to_thread(
            search_selection, self.tools, query, current, self.config, proxy.cache,
            proxy.counter, self.tool_choice, offer_search=not last,
        )  # fmt: skip
        result = search_result_text(found, selection, last=last)
        assistant = {"role": "assistant", "content": (message or {}).get("content"),
                     "tool_calls": calls}  # fmt: skip
        replies = [
            {"role": "tool", "tool_call_id": c.get("id", ""),
             "content": result if i == 0 else "See the result above."}
            for i, c in enumerate(calls)
        ]  # fmt: skip
        nxt = dict(body)
        nxt["messages"] = [*body.get("messages", []), assistant, *replies]
        _set_tools(nxt, selection)
        return nxt, selection

    async def complete(
        self, body: dict[str, Any], selection: Selection, headers: dict[str, str],
        record: Callable[[int, int, Selection], None],
    ) -> Response:  # fmt: skip
        proxy, rounds, current = self.proxy, 0, selection
        while True:
            try:
                resp = await proxy.client.post(
                    "chat/completions", json=body, headers=proxy._headers(self.request)
                )
            except httpx.TransportError as err:
                record(502, rounds, current)
                return proxy._unreachable(err)
            if resp.status_code != 200 or not self.searching:
                record(resp.status_code, rounds, current)
                return proxy._relay(resp, headers)
            try:
                data = resp.json()
            except ValueError:
                record(resp.status_code, rounds, current)
                return proxy._relay(resp, headers)
            message, calls = _search_calls(data)
            if not calls or rounds >= proxy.settings.max_search_rounds:
                record(200, rounds, current)
                headers["x-toolsift-search"] = str(rounds)
                return JSONResponse(strip_search_calls(data), headers=headers)
            rounds += 1
            body, current = await self._next(body, current, message, calls, rounds)

    async def stream(
        self, body: dict[str, Any], selection: Selection, headers: dict[str, str],
        record: Callable[[int, int, Selection], None],
    ) -> Response:  # fmt: skip
        proxy = self.proxy

        async def open_stream(payload: dict[str, Any]) -> httpx.Response:
            req = proxy.client.build_request(
                "POST", "chat/completions", json=payload, headers=proxy._headers(self.request)
            )
            return await proxy.client.send(req, stream=True)

        try:
            first = await open_stream(body)
        except httpx.TransportError as err:
            record(502, 0, selection)
            return proxy._unreachable(err)
        if first.status_code != 200:
            await first.aread()
            await first.aclose()
            record(first.status_code, 0, selection)
            return proxy._relay(first, headers)

        async def events() -> AsyncIterator[bytes]:
            resp, payload, current, rounds, response_id = first, body, selection, 0, None
            try:
                while True:
                    filt = StreamFilter(
                        hide_search=self.searching,
                        continuation=rounds > 0,
                        response_id=response_id,
                    )
                    try:
                        async for data in sse_data(resp.aiter_lines()):
                            if data.strip() == "[DONE]":
                                continue
                            out = filt.feed(data)
                            if out is not None:
                                yield out
                    finally:
                        await resp.aclose()
                    response_id = filt.response_id
                    more = (
                        bool(filt.searches)
                        and not filt.streamed_other_calls
                        and rounds < proxy.settings.max_search_rounds
                    )
                    if more:
                        rounds += 1
                        calls = [
                            {"id": c.id or f"call_search_{rounds}_{i}", "type": "function",
                             "function": {"name": SEARCH_TOOL_NAME, "arguments": c.arguments}}
                            for i, c in enumerate(filt.searches.values())
                        ]  # fmt: skip
                        payload, current = await self._next(payload, current, None, calls, rounds)
                        try:
                            resp = await open_stream(payload)
                        except httpx.TransportError as err:
                            log.warning("backend error during search round: %s", err)
                            more = False
                        else:
                            if resp.status_code != 200:
                                await resp.aread()
                                await resp.aclose()
                                log.warning("backend returned %s in search round", resp.status_code)
                                more = False
                    if not more:
                        for out in filt.closing(more_rounds=False):
                            yield out
                        record(200, rounds, current)
                        return
            except Exception:  # the app already has a 200: end the stream cleanly
                log.exception("stream failed")
                yield encode("[DONE]")

        return StreamingResponse(events(), media_type="text/event-stream", headers=headers)
