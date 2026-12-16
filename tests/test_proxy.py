"""The proxy against an in-memory fake backend (Starlette over httpx.ASGITransport)."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import httpx
import pytest
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from tests.conftest import big_catalog, make_tool, user
from toolsift.config import Settings
from toolsift.proxy import Proxy, RequestRecord
from toolsift.routing import RoutingConfig

Reply = Callable[[dict[str, Any]], Response]
# Generous: a cold index build in a test run shouldn't trip the 200 ms fallback.
SETTINGS = Settings(backend_url="http://backend/v1", routing_timeout_ms=10_000)


def completion(message: dict[str, Any], finish: str = "stop") -> dict[str, Any]:
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "model": "m",
        "choices": [{"index": 0, "message": message, "finish_reason": finish}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
    }


def call(name: str, args: str, call_id: str = "c1") -> dict[str, Any]:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": args}}


def tool_reply(*calls: dict[str, Any]) -> Reply:
    msg = {"role": "assistant", "content": None, "tool_calls": list(calls)}
    return lambda _body: JSONResponse(completion(msg, "tool_calls"))


def text_reply(text: str) -> Reply:
    return lambda _body: JSONResponse(completion({"role": "assistant", "content": text}))


def sse(chunks: list[dict[str, Any]]) -> Reply:
    def reply(_body: dict[str, Any]) -> Response:
        async def gen():
            for c in chunks:
                yield f"data: {json.dumps(c)}\n\n".encode()
            yield b"data: [DONE]\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    return reply


def chunk(delta: dict[str, Any], finish: str | None = None) -> dict[str, Any]:
    return {
        "id": "chatcmpl-s",
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }


class FakeBackend:
    def __init__(self, replies: list[Reply], num_ctx: int | None = None) -> None:
        self.replies = replies
        self.bodies: list[dict[str, Any]] = []
        self.raw: list[bytes] = []
        self.headers: list[dict[str, str]] = []
        self.num_ctx = num_ctx

        async def chat(request: Request) -> Response:
            raw = await request.body()
            self.raw.append(raw)
            self.headers.append(dict(request.headers))
            self.bodies.append(json.loads(raw))
            reply = self.replies[min(len(self.bodies), len(self.replies)) - 1]
            return reply(self.bodies[-1])

        async def models(_request: Request) -> Response:
            return JSONResponse({"object": "list", "data": [{"id": "m"}]})

        async def show(_request: Request) -> Response:
            if self.num_ctx is None:
                return JSONResponse({"error": "not found"}, status_code=404)
            return JSONResponse({"parameters": f"temperature 0\nnum_ctx {self.num_ctx}"})

        self.app = Starlette(
            routes=[
                Route("/v1/chat/completions", chat, methods=["POST"]),
                Route("/v1/models", models),
                Route("/api/show", show, methods=["POST"]),
            ]
        )


def make(
    backend: FakeBackend | None, settings: Settings | None = None
) -> tuple[httpx.AsyncClient, list[RequestRecord]]:
    records: list[RequestRecord] = []
    transport: httpx.AsyncBaseTransport
    if backend is None:

        def refuse(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("refused", request=request)

        transport = httpx.MockTransport(refuse)
    else:
        transport = httpx.ASGITransport(app=backend.app)
    settings = settings or SETTINGS
    proxy = Proxy(settings, transport=transport, on_request=records.append)
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=proxy.app), base_url="http://ts")
    return client, records


def request_body(**extra: Any) -> dict[str, Any]:
    return {"model": "m", "messages": [user("Open a GitHub issue about the crash")]} | extra


async def test_request_without_tools_is_forwarded_untouched() -> None:
    backend = FakeBackend([text_reply("hi")])
    client, _ = make(backend)
    raw = b'{"model":"m",  "messages":[{"role":"user","content":"hi"}], "x_custom": 1}'
    resp = await client.post("/v1/chat/completions", content=raw)
    assert resp.status_code == 200 and backend.raw[0] == raw


async def test_cp10_other_fields_unchanged_and_tools_trimmed() -> None:
    backend = FakeBackend([text_reply("done")])
    client, records = make(backend)
    sent = request_body(tools=big_catalog(), temperature=0.2, x_vendor={"a": [1, 2]}, seed=4)
    resp = await client.post("/v1/chat/completions", json=sent)
    assert resp.status_code == 200
    got = backend.bodies[0]
    assert {k: v for k, v in got.items() if k != "tools"} == {
        k: v for k, v in sent.items() if k != "tools"
    }
    assert len(got["tools"]) <= 9 and got["tools"][-1]["function"]["name"] == "search_tools"
    assert resp.headers["x-toolsift-tools"] == "40->9"
    assert "git" in resp.headers["x-toolsift-categories"]
    assert records[0].tools_in == 40 and records[0].search_rounds == 0


async def test_authorization_is_forwarded() -> None:
    backend = FakeBackend([text_reply("ok")])
    client, _ = make(backend)
    headers = {"Authorization": "Bearer sk-test"}
    await client.post(
        "/v1/chat/completions", json=request_body(tools=big_catalog()), headers=headers
    )
    assert backend.headers[0]["authorization"] == "Bearer sk-test"


async def test_denied_tool_choice_is_a_400() -> None:
    settings = replace(SETTINGS, routing=RoutingConfig(deny=("slack__*",)))
    client, _ = make(FakeBackend([text_reply("x")]), settings)
    body = request_body(
        tools=big_catalog(),
        tool_choice={"type": "function", "function": {"name": "slack__post_message"}},
    )
    resp = await client.post("/v1/chat/completions", json=body)
    assert resp.status_code == 400
    err = resp.json()["error"]
    assert err["type"] == "toolsift_error" and err["code"] == "denied_tool"


async def test_backend_unreachable_is_a_502() -> None:
    client, _ = make(None)
    resp = await client.post("/v1/chat/completions", json=request_body(tools=big_catalog()))
    assert resp.status_code == 502
    assert "can't reach backend at http://backend/v1" in resp.json()["error"]["message"]


async def test_backend_errors_keep_status_and_body() -> None:
    backend = FakeBackend(
        [lambda _b: Response(b'{"error":"nope"}', 422, media_type="application/json")]
    )
    client, _ = make(backend)
    resp = await client.post("/v1/chat/completions", json=request_body(tools=big_catalog()))
    assert resp.status_code == 422 and resp.content == b'{"error":"nope"}'


async def test_models_pass_through() -> None:
    client, _ = make(FakeBackend([]))
    resp = await client.get("/v1/models")
    assert resp.json()["data"][0]["id"] == "m"


async def test_context_length_from_ollama() -> None:
    backend = FakeBackend([text_reply("x")], num_ctx=32768)
    client, _ = make(backend)
    await client.post("/v1/chat/completions", json=request_body(tools=big_catalog()))
    big = backend.bodies[0]["tools"]
    backend2 = FakeBackend([text_reply("x")])
    client2, _ = make(backend2)
    await client2.post("/v1/chat/completions", json=request_body(tools=big_catalog()))
    # A bigger context leaves more room: less shortening.
    assert len(json.dumps(big)) > len(json.dumps(backend2.bodies[0]["tools"]))


async def test_slow_or_broken_routing_fails_open(monkeypatch: pytest.MonkeyPatch) -> None:
    import toolsift.proxy as proxy_module

    def broken(*_a: Any, **_k: Any) -> Any:
        raise RuntimeError("boom")

    monkeypatch.setattr(proxy_module, "select_tools", broken)
    settings = replace(SETTINGS, routing=RoutingConfig(deny=("slack__*",)), routing_timeout_ms=200)
    backend = FakeBackend([text_reply("x")])
    client, records = make(backend, settings)
    tools = big_catalog()
    resp = await client.post("/v1/chat/completions", json=request_body(tools=tools))
    assert resp.headers["x-toolsift-fallback"] == "error"
    expected = [t for t in tools if not t["function"]["name"].startswith("slack__")]
    assert backend.bodies[0]["tools"] == expected and records[0].fallback == "error"

    def slow(*_a: Any, **_k: Any) -> Any:
        import time

        time.sleep(0.5)

    monkeypatch.setattr(proxy_module, "select_tools", slow)
    resp = await client.post("/v1/chat/completions", json=request_body(tools=tools))
    assert resp.headers["x-toolsift-fallback"] == "timeout"


async def test_all_tools_denied_drops_tools_and_tool_choice() -> None:
    settings = replace(SETTINGS, routing=RoutingConfig(deny=("*",)))
    backend = FakeBackend([text_reply("x")])
    client, _ = make(backend, settings)
    await client.post(
        "/v1/chat/completions", json=request_body(tools=[make_tool("a")], tool_choice="auto")
    )
    assert "tools" not in backend.bodies[0] and "tool_choice" not in backend.bodies[0]


async def test_cp6_backup_search_round_is_hidden() -> None:
    backend = FakeBackend(
        [
            tool_reply(call("search_tools", '{"query": "post a message to slack"}', "s1")),
            tool_reply(call("slack__post_message", '{"channel": "#dev"}', "c2")),
        ]
    )
    client, records = make(backend)
    body = request_body(messages=[user("read the readme file")], tools=big_catalog())
    resp = await client.post("/v1/chat/completions", json=body)
    data = resp.json()
    calls = data["choices"][0]["message"]["tool_calls"]
    assert [c["function"]["name"] for c in calls] == ["slack__post_message"]
    assert "search_tools" not in resp.text
    second = backend.bodies[1]
    assert "slack__post_message" in [t["function"]["name"] for t in second["tools"]]
    assert (
        second["messages"][-1]["role"] == "tool"
        and "slack__post_message" in second["messages"][-1]["content"]
    )
    assert second["messages"][-2]["tool_calls"][0]["id"] == "s1"
    assert resp.headers["x-toolsift-search"] == "1" and records[0].search_rounds == 1


async def test_search_rounds_are_capped() -> None:
    search = tool_reply(call("search_tools", '{"query": "anything"}'))
    backend = FakeBackend([search, search, search, search])
    client, _ = make(backend)
    resp = await client.post("/v1/chat/completions", json=request_body(tools=big_catalog()))
    assert len(backend.bodies) == 3
    last_names = [t["function"]["name"] for t in backend.bodies[2]["tools"]]
    assert "search_tools" not in last_names
    data = resp.json()
    assert "tool_calls" not in data["choices"][0]["message"]
    assert data["choices"][0]["finish_reason"] == "stop"


async def test_malformed_search_query_finds_nothing() -> None:
    backend = FakeBackend([tool_reply(call("search_tools", '{"q": 1}')), text_reply("fine")])
    client, _ = make(backend)
    await client.post("/v1/chat/completions", json=request_body(tools=big_catalog()))
    assert "No other tools match" in backend.bodies[1]["messages"][-1]["content"]


def _events(text: str) -> list[Any]:
    out = []
    for line in text.splitlines():
        if line.startswith("data: "):
            payload = line[6:]
            out.append(payload if payload == "[DONE]" else json.loads(payload))
    return out


async def test_stream_forwards_content_and_hides_search() -> None:
    first = [
        chunk({"role": "assistant", "content": ""}),
        chunk(
            {
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "s1",
                        "type": "function",
                        "function": {"name": "search_tools", "arguments": ""},
                    }
                ]
            }
        ),
        chunk(
            {"tool_calls": [{"index": 0, "function": {"arguments": '{"query": "slack message"}'}}]}
        ),
        chunk({}, "tool_calls"),
    ]
    second = [
        chunk({"role": "assistant", "content": "Posting "}),
        chunk({"content": "now."}),
        chunk(
            {
                "tool_calls": [
                    {
                        "index": 1,
                        "id": "c9",
                        "type": "function",
                        "function": {"name": "slack__post_message", "arguments": "{}"},
                    }
                ]
            }
        ),
        chunk({}, "tool_calls"),
    ]
    backend = FakeBackend([sse(first), sse(second)])
    client, records = make(backend)
    body = request_body(messages=[user("read the readme file")], tools=big_catalog(), stream=True)
    resp = await client.post("/v1/chat/completions", json=body)
    assert "search_tools" not in resp.text
    events = _events(resp.text)
    assert events[-1] == "[DONE]"
    text = "".join(e["choices"][0]["delta"].get("content") or "" for e in events[:-1])
    assert text == "Posting now."
    calls = [tc for e in events[:-1] for tc in e["choices"][0]["delta"].get("tool_calls", [])]
    assert calls[0]["index"] == 0 and calls[0]["function"]["name"] == "slack__post_message"
    assert events[-2]["choices"][0]["finish_reason"] == "tool_calls"
    assert backend.bodies[1]["messages"][-1]["role"] == "tool"
    assert records[0].search_rounds == 1 and records[0].stream


async def test_stream_holds_a_call_only_until_its_name_is_known() -> None:
    chunks = [
        chunk(
            {
                "tool_calls": [
                    {"index": 0, "id": "c1", "type": "function", "function": {"arguments": ""}}
                ]
            }
        ),
        chunk(
            {
                "tool_calls": [
                    {"index": 0, "function": {"name": "github__create_issue", "arguments": '{"ti'}}
                ]
            }
        ),
        chunk({"tool_calls": [{"index": 0, "function": {"arguments": 'tle": "x"}'}}]}),
        chunk({}, "tool_calls"),
    ]
    backend = FakeBackend([sse(chunks)])
    client, _ = make(backend)
    resp = await client.post(
        "/v1/chat/completions", json=request_body(tools=big_catalog(), stream=True)
    )
    events = _events(resp.text)
    deltas = [tc for e in events[:-1] for tc in e["choices"][0]["delta"].get("tool_calls", [])]
    assert deltas[0]["id"] == "c1" and deltas[0]["function"]["name"] == "github__create_issue"
    assert "".join(d["function"]["arguments"] for d in deltas) == '{"title": "x"}'


async def test_stream_without_tools_is_raw() -> None:
    backend = FakeBackend([sse([chunk({"content": "hey"}, "stop")])])
    client, _ = make(backend)
    resp = await client.post(
        "/v1/chat/completions", json={"model": "m", "messages": [user("x")], "stream": True}
    )
    assert '"hey"' in resp.text and resp.text.rstrip().endswith("[DONE]")


async def test_zero_search_rounds_offers_no_search_tool() -> None:
    settings = replace(SETTINGS, max_search_rounds=0)
    backend = FakeBackend([text_reply("x")])
    client, _ = make(backend, settings)
    await client.post("/v1/chat/completions", json=request_body(tools=big_catalog()))
    assert "search_tools" not in [t["function"]["name"] for t in backend.bodies[0]["tools"]]
