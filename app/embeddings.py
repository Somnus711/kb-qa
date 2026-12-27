"""向量化（embedding）调用层：POST /embeddings，OpenAI 兼容协议。

和 app/llm.py 的 LLMClient 是同一个网关、同一种鉴权，但单独成类：
- 入参是一批字符串，出参是一批定长浮点数组，没有流式、没有工具调用；
- 模型和 chat 模型解耦：EMBEDDING_MODEL / EMBEDDING_DIM 单独配；
- 连接信息缺省回退到 MAGPIE_API_KEY / MAGPIE_BASE_URL（同一个网关）。
"""

from __future__ import annotations

import asyncio
import os
import random
from typing import Any, Callable, Sequence

import httpx

from app.config import load_dotenv


class EmbeddingConfigError(RuntimeError):
    """配置缺失。重试没有意义，直接报出来。"""


class EmbeddingCallError(RuntimeError):
    """上游调用失败或返回了不合法的向量。status 为 None 表示连接层错误。"""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


def _backoff(attempt: int) -> float:
    """指数退避 + 抖动（和 LLMClient 同一套思路）。"""
    return min(0.2 * (2**attempt) + random.uniform(0, 0.1), 2.0)


class EmbeddingClient:
    def __init__(
        self,
        *,
        api_key: str,
        base_url: str,
        model: str,
        dim: int = 1536,
        timeout: float = 30.0,
        max_retries: int = 2,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not api_key:
            raise EmbeddingConfigError(
                "缺少 embedding API key：在 .env 设置 EMBEDDING_API_KEY（或回退用的 MAGPIE_API_KEY）"
            )
        if not base_url:
            raise EmbeddingConfigError(
                "缺少 embedding base_url：在 .env 设置 EMBEDDING_BASE_URL（或回退用的 MAGPIE_BASE_URL）"
            )
        if not model:
            raise EmbeddingConfigError("缺少 embedding 模型名：在 .env 设置 EMBEDDING_MODEL")
        if dim <= 0:
            raise EmbeddingConfigError(f"EMBEDDING_DIM 必须是正整数，收到 {dim}")
        self.model = model
        self.dim = dim
        self.max_retries = max_retries
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            timeout=httpx.Timeout(timeout, connect=5.0),
            headers={"Authorization": f"Bearer {api_key}"},
            transport=transport,
        )

    @classmethod
    def from_env(cls, **overrides: Any) -> "EmbeddingClient":
        """从 .env / 环境变量构造。EMBEDDING_* 缺省回退到 MAGPIE_*。"""
        load_dotenv()
        options: dict[str, Any] = {
            "api_key": os.getenv("EMBEDDING_API_KEY") or os.getenv("MAGPIE_API_KEY", ""),
            "base_url": os.getenv("EMBEDDING_BASE_URL") or os.getenv("MAGPIE_BASE_URL", ""),
            "model": os.getenv("EMBEDDING_MODEL") or "chatbox-ai/text-embedding-3-small",
            "dim": int(os.getenv("EMBEDDING_DIM", "1536")),
            "timeout": float(os.getenv("EMBEDDING_TIMEOUT", os.getenv("LLM_TIMEOUT", "30"))),
            "max_retries": int(os.getenv("LLM_MAX_RETRIES", "2")),
        }
        options.update(overrides)
        return cls(**options)

    async def aclose(self) -> None:
        await self._client.aclose()

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """一次请求：把一批文本变成向量，顺序与入参一致（按响应里的 index 排序）。

        429 / 5xx / 连接错误会退避重试；400 / 401 / 维度不符不重试。
        """
        if not texts:
            return []
        payload = {"model": self.model, "input": list(texts)}
        last: EmbeddingCallError | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = await self._client.post("/embeddings", json=payload)
                if resp.status_code >= 400:
                    msg = f"embedding 上游 {resp.status_code}: {resp.text[:200]}"
                    if resp.status_code == 429 or resp.status_code >= 500:
                        last = EmbeddingCallError(msg, status=resp.status_code)
                    else:
                        raise EmbeddingCallError(msg, status=resp.status_code)
                else:
                    return self._parse(resp.json(), len(texts))
            except (httpx.TransportError, httpx.TimeoutException) as exc:
                last = EmbeddingCallError(f"embedding 连接失败: {exc}")
            if attempt < self.max_retries:
                await asyncio.sleep(_backoff(attempt))
        assert last is not None
        raise last

    def _parse(self, body: dict[str, Any], expected: int) -> list[list[float]]:
        data = body.get("data")
        if not isinstance(data, list) or len(data) != expected:
            raise EmbeddingCallError(
                f"embedding 响应条数不符：期望 {expected}，实际 {len(data) if isinstance(data, list) else '无 data'}"
            )
        try:
            ordered = sorted(data, key=lambda item: item["index"])
            vectors = [list(item["embedding"]) for item in ordered]
        except (KeyError, TypeError) as exc:
            raise EmbeddingCallError(f"embedding 响应结构不合法: {exc}") from exc
        for vec in vectors:
            if len(vec) != self.dim:
                raise EmbeddingCallError(
                    f"向量维度不符：期望 {self.dim}，实际 {len(vec)}（检查 EMBEDDING_MODEL 与 EMBEDDING_DIM）"
                )
        return vectors

    async def embed_batched(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = 64,
        on_batch: Callable[[int, int], None] | None = None,
    ) -> list[list[float]]:
        """把长列表切成批次顺序调用；on_batch(已完成条数, 总数) 用来打进度。"""
        if batch_size <= 0:
            raise ValueError("batch_size 必须是正整数")
        out: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = list(texts[start : start + batch_size])
            out.extend(await self.embed(batch))
            if on_batch is not None:
                on_batch(min(start + batch_size, len(texts)), len(texts))
        return out
