"""模型调用层：一次模型调用就是一次 HTTP POST。

为什么自己用 httpx 调，不直接上 openai SDK：
1. 这一课要学的是协议本身（HTTP + SSE），SDK 会把它藏起来；
2. 重试、限流、超时这些策略 SDK 也有，但不透明，出问题你看不见；
3. DeepSeek / 通义 / 本地 Ollama 都是 OpenAI 兼容协议，写会一次到处能用。
"""

from __future__ import annotations

import asyncio
import json
import random
from typing import Any, AsyncIterator

import httpx


class LLMConfigError(RuntimeError):
    """配置错误（比如没配 key）。这种错误重试一万次也没用。"""


class LLMCallError(RuntimeError):
    """上游调用失败。status 为 None 表示连接层错误（超时、断连）。"""

    def __init__(self, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class _Retryable(Exception):
    """内部信号：这次失败值得重试，把原因包一层带上去。"""

    def __init__(self, error: LLMCallError) -> None:
        super().__init__(str(error))
        self.error = error


def _backoff(attempt: int) -> float:
    """指数退避 + 抖动。抖动是必须的：否则一批客户端会同时醒来再打一次。"""
    return min(0.2 * (2**attempt) + random.uniform(0, 0.1), 2.0)


class LLMClient:
    def __init__(
        self,
        *,
        api_key: str,
        base_url: str = "https://api.deepseek.com",
        model: str = "deepseek-chat",
        provider: str = "deepseek",
        timeout: float = 30.0,
        max_retries: int = 2,
        max_concurrency: int = 4,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        env_prefix = provider.upper()
        if not api_key:
            raise LLMConfigError(
                f"缺少 API key：请在 .env 里设置 {env_prefix}_API_KEY"
            )
        if not base_url:
            raise LLMConfigError(
                f"缺少 base_url：请在 .env 里设置 {env_prefix}_BASE_URL"
            )
        if not model:
            raise LLMConfigError(
                f"缺少模型名：请在 .env 里设置 {env_prefix}_MODEL"
            )
        self.model = model
        self.max_retries = max_retries
        # 限流：一个进程内最多同时 N 个上游请求在飞。防止自己把自己打成 429。
        self._sem = asyncio.Semaphore(max_concurrency)
        self._client = httpx.AsyncClient(
            base_url=base_url,
            timeout=httpx.Timeout(timeout, connect=5.0),  # 连接超时和读超时分开
            headers={"Authorization": f"Bearer {api_key}"},
            transport=transport,
        )

    async def aclose(self) -> None:
        await self._client.aclose()

    def _raise_for_status(self, status: int, body: str) -> None:
        message = f"上游 {status}: {body[:200]}"
        if status == 429 or status >= 500:
            raise _Retryable(LLMCallError(message, status=status))
        # 400/401/402/422：请求本身有问题，重试只会得到同样的结果
        raise LLMCallError(message, status=status)

    async def chat(self, messages: list[dict[str, Any]], **params: Any) -> str:
        """非流式：一次拿到完整回答。"""
        payload = {"model": self.model, "messages": messages, **params}
        last: LLMCallError | None = None
        for attempt in range(self.max_retries + 1):
            try:
                async with self._sem:
                    resp = await self._client.post("/chat/completions", json=payload)
                if resp.status_code >= 400:
                    self._raise_for_status(resp.status_code, resp.text)
                data = resp.json()
                return data["choices"][0]["message"]["content"] or ""
            except (httpx.TransportError, httpx.TimeoutException) as exc:
                last = LLMCallError(f"连接失败: {exc}")
            except _Retryable as exc:
                last = exc.error
            if attempt < self.max_retries:
                await asyncio.sleep(_backoff(attempt))
        assert last is not None
        raise last

    async def stream_chat(
        self, messages: list[dict[str, Any]], **params: Any
    ) -> AsyncIterator[str]:
        """流式：边生成边吐出增量文本。

        流式重试有一条铁律：**已经开始吐字就不能重试**，否则用户会看到重复内容。
        所以这里只在收到第一个字符之前允许重试。
        """
        payload = {"model": self.model, "messages": messages, "stream": True, **params}
        last: LLMCallError | None = None
        for attempt in range(self.max_retries + 1):
            emitted = False
            try:
                async with self._sem:
                    async with self._client.stream(
                        "POST", "/chat/completions", json=payload
                    ) as resp:
                        if resp.status_code >= 400:
                            body = (await resp.aread()).decode("utf-8", "replace")
                            self._raise_for_status(resp.status_code, body)
                        done = False
                        async for line in resp.aiter_lines():
                            if not line.startswith("data:"):
                                continue  # SSE 的注释行、空行直接跳过
                            data = line[len("data:") :].strip()
                            if data == "[DONE]":
                                done = True
                                break
                            if not data:
                                continue
                            chunk = json.loads(data)
                            choices = chunk.get("choices") or []
                            if not choices:
                                continue  # 有的网关最后会补一条只有 usage 的块
                            delta = choices[0].get("delta") or {}
                            content = delta.get("content")
                            if content:
                                emitted = True
                                yield content
                        if not done:
                            raise LLMCallError("上游流提前结束（未收到 [DONE]）")
                return
            except (httpx.TransportError, httpx.TimeoutException) as exc:
                last = LLMCallError(f"连接失败: {exc}")
            except _Retryable as exc:
                last = exc.error
            if emitted or attempt == self.max_retries:
                assert last is not None
                raise last
            await asyncio.sleep(_backoff(attempt))
