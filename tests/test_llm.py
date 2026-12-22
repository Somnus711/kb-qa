"""模型调用层的测试：用 httpx.MockTransport 打桩，不花钱、不联网。

MockTransport 就是「假的上游」：你给一个 handler 函数，httpx 不发网络请求，
而是把构造出来的 Request 交给它，它返回你编好的 Response。
"""

import asyncio
import json

import httpx
import pytest

from app.llm import LLMCallError, LLMClient, LLMConfigError


def _client(handler, **kwargs) -> LLMClient:
    """带上 mock 上游的客户端。key 随便填，请求不会真的发出去。"""
    transport = httpx.MockTransport(handler)
    return LLMClient(api_key="test-key", transport=transport, **kwargs)


def _ok(content: str) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})


def test_missing_key_is_config_error():
    with pytest.raises(LLMConfigError):
        LLMClient(api_key="")


def test_missing_magpie_config_names_the_right_env_vars():
    with pytest.raises(LLMConfigError, match="MAGPIE_API_KEY"):
        LLMClient(provider="magpie", api_key="")
    with pytest.raises(LLMConfigError, match="MAGPIE_BASE_URL"):
        LLMClient(provider="magpie", api_key="k", base_url="")
    with pytest.raises(LLMConfigError, match="MAGPIE_MODEL"):
        LLMClient(provider="magpie", api_key="k", base_url="https://x/v1", model="")


def test_chat_returns_content_and_sends_expected_request():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = request.read()
        return _ok("你好")

    client = _client(handler)
    reply = asyncio.run(client.chat([{"role": "user", "content": "hi"}]))

    assert reply == "你好"
    assert seen["path"] == "/chat/completions"
    assert seen["auth"] == "Bearer test-key"
    assert b'"stream"' not in seen["body"]  # 非流式请求不带 stream 字段
    assert b'"model"' in seen["body"]


def test_chat_sends_temperature_in_upstream_body():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.read())
        return _ok("ok")

    client = _client(handler)
    assert asyncio.run(
        client.chat([{"role": "user", "content": "hi"}], temperature=0.7)
    ) == "ok"
    assert seen["body"]["temperature"] == 0.7


def test_chat_retries_429_then_succeeds():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, text="rate limited")
        return _ok("ok")

    client = _client(handler, max_retries=2)
    assert asyncio.run(client.chat([{"role": "user", "content": "hi"}])) == "ok"
    assert calls["n"] == 2


def test_chat_does_not_retry_on_400():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(400, text="bad request")

    client = _client(handler, max_retries=2)
    with pytest.raises(LLMCallError) as exc_info:
        asyncio.run(client.chat([{"role": "user", "content": "hi"}]))
    assert exc_info.value.status == 400
    assert calls["n"] == 1


def test_stream_chat_joins_deltas_and_stops_at_done():
    body = (
        'data: {"choices":[{"delta":{"content":"你"}}]}\n\n'
        'data: {"choices":[{"delta":{"content":"好"}}]}\n\n'
        "data: [DONE]\n\n"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=body.encode("utf-8"))

    client = _client(handler)

    async def collect() -> list[str]:
        return [chunk async for chunk in client.stream_chat([{"role": "user", "content": "hi"}])]

    assert asyncio.run(collect()) == ["你", "好"]


def test_stream_chat_retries_before_first_chunk_only():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(500, text="upstream down")
        return httpx.Response(
            200,
            content=b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\ndata: [DONE]\n\n',
        )

    client = _client(handler, max_retries=1)

    async def collect() -> list[str]:
        return [chunk async for chunk in client.stream_chat([{"role": "user", "content": "hi"}])]

    assert asyncio.run(collect()) == ["hi"]
    assert calls["n"] == 2
