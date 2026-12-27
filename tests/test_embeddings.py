"""embedding 调用层的测试：MockTransport 假上游，不联网、不花钱。"""

import asyncio
import json

import httpx
import pytest

from app.embeddings import EmbeddingCallError, EmbeddingClient, EmbeddingConfigError


def _client(handler, **kwargs) -> EmbeddingClient:
    options = dict(api_key="test-key", base_url="http://fake/v1", model="embed-test", dim=3)
    options.update(kwargs)
    return EmbeddingClient(transport=httpx.MockTransport(handler), **options)


def _resp(vectors) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "data": [{"index": i, "embedding": v} for i, v in enumerate(vectors)],
            "model": "embed-test",
        },
    )


def test_missing_config_is_config_error():
    with pytest.raises(EmbeddingConfigError, match="API key"):
        EmbeddingClient(api_key="", base_url="http://x/v1", model="m")
    with pytest.raises(EmbeddingConfigError, match="base_url"):
        EmbeddingClient(api_key="k", base_url="", model="m")
    with pytest.raises(EmbeddingConfigError, match="EMBEDDING_MODEL"):
        EmbeddingClient(api_key="k", base_url="http://x/v1", model="")


def test_embed_posts_openai_format_and_sorts_by_index():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["auth"] = request.headers.get("authorization")
        seen["body"] = json.loads(request.read())
        # 故意乱序返回：必须按 index 还原成入参顺序
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": 1, "embedding": [0.0, 1.0, 0.0]},
                    {"index": 0, "embedding": [1.0, 0.0, 0.0]},
                ]
            },
        )

    client = _client(handler)
    out = asyncio.run(client.embed(["甲", "乙"]))

    assert out == [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    assert seen["path"] == "/v1/embeddings"
    assert seen["auth"] == "Bearer test-key"
    assert seen["body"] == {"model": "embed-test", "input": ["甲", "乙"]}


def test_embed_batched_splits_and_keeps_order():
    sizes = []

    def handler(request: httpx.Request) -> httpx.Response:
        texts = json.loads(request.read())["input"]
        sizes.append(len(texts))
        # 每个向量的第一维 = 文本长度，方便校验顺序没乱
        return _resp([[float(len(t)), 0.0, 0.0] for t in texts])

    client = _client(handler)
    progress = []
    out = asyncio.run(
        client.embed_batched(["a", "bb", "ccc", "dddd", "eeeee"], batch_size=2, on_batch=lambda d, n: progress.append((d, n)))
    )

    assert sizes == [2, 2, 1]
    assert [int(v[0]) for v in out] == [1, 2, 3, 4, 5]
    assert progress == [(2, 5), (4, 5), (5, 5)]
    assert asyncio.run(client.embed([])) == []


def test_dimension_mismatch_is_reported():
    client = _client(lambda request: _resp([[1.0, 2.0, 3.0, 4.0]]))
    with pytest.raises(EmbeddingCallError, match="维度不符"):
        asyncio.run(client.embed(["甲"]))


def test_count_mismatch_is_reported():
    client = _client(lambda request: _resp([[1.0, 2.0, 3.0]]))
    with pytest.raises(EmbeddingCallError, match="条数不符"):
        asyncio.run(client.embed(["甲", "乙"]))


def test_429_is_retried_then_succeeds(monkeypatch):
    calls = {"n": 0}

    async def no_sleep(_):
        return None

    monkeypatch.setattr("app.embeddings.asyncio.sleep", no_sleep)

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, text="rate limited")
        return _resp([[1.0, 0.0, 0.0]])

    out = asyncio.run(_client(handler, max_retries=2).embed(["甲"]))
    assert out == [[1.0, 0.0, 0.0]]
    assert calls["n"] == 2


def test_400_is_not_retried():
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(400, text="bad request")

    with pytest.raises(EmbeddingCallError) as info:
        asyncio.run(_client(handler, max_retries=2).embed(["甲"]))
    assert info.value.status == 400
    assert calls["n"] == 1
