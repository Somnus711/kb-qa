"""D5 实验：结构化输出闭环跑 10 个问题，看通过率与修复次数。

用法:
    .venv\\Scripts\\python.exe -m scripts.structured_lab [runs]

每个问题都经过：请求 → 抠 JSON → pydantic 校验 → 失败回喂错误 → 重试。
打印每个问题的结果（是否通过、尝试次数、doc 是否正确、耗时）。
"""

from __future__ import annotations

import asyncio
import sys
import time

from app.config import Settings
from app.llm import LLMClient
from app.structured import RouteAnswer, StructuredOutputError, structured_call

SYSTEM = (
    "你是一个问题路由助手。判断这个问题应该去哪本文档里找答案："
    "git / fastapi / python。"
    '只输出一个 JSON 对象，格式：{"doc": "...", "confidence": 0到1之间的数字, "keywords": ["..."]}'
)

QUESTIONS = [
    ("git rebase 和 merge 有什么区别？", "git"),
    ("git 怎么撤销一次已经推送的 commit？", "git"),
    ("git stash 的用法是什么？", "git"),
    ("FastAPI 里怎么用 pydantic 做响应模型的字段校验？", "fastapi"),
    ("FastAPI 的依赖注入 Depends 怎么用？", "fastapi"),
    ("FastAPI 里怎么定义路径参数和查询参数？", "fastapi"),
    ("Python 的列表推导式怎么写？", "python"),
    ("Python 里 GIL 是什么？", "python"),
    ("Python 的 with 语句怎么用？", "python"),
    ("Python 里怎么用 dataclass？", "python"),
]


async def run(runs: int) -> None:
    s = Settings.from_env()
    name = s.provider
    cfg = s.get_provider(name)
    client = LLMClient(
        provider=name,
        api_key=cfg.api_key,
        base_url=cfg.base_url,
        model=cfg.model,
        timeout=60,
    )
    print(f"provider={name} model={cfg.model} runs={runs}")

    ok = repaired = 0
    total_attempts = 0
    t_all = time.perf_counter()

    for i in range(runs):
        question, expected = QUESTIONS[i % len(QUESTIONS)]
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": question},
        ]
        t0 = time.perf_counter()
        try:
            res = await structured_call(client, messages, RouteAnswer)
            ms = (time.perf_counter() - t0) * 1000
            ok += 1
            total_attempts += res.attempts
            if res.attempts > 1:
                repaired += 1
            doc = res.value.doc
            right = doc == expected
            print(
                f"[{i + 1}/{runs}] OK attempts={res.attempts} doc={doc} "
                f"{'✓' if right else '✗ expected ' + expected} {ms:.0f}ms"
            )
        except StructuredOutputError as exc:
            ms = (time.perf_counter() - t0) * 1000
            total_attempts += exc.attempts
            print(f"[{i + 1}/{runs}] FAIL attempts={exc.attempts} {ms:.0f}ms | {exc.last_error[:80]}")
        except Exception as exc:  # 网络/上游错误
            ms = (time.perf_counter() - t0) * 1000
            print(f"[{i + 1}/{runs}] ERROR {ms:.0f}ms | {exc}")

    elapsed = time.perf_counter() - t_all
    await client.aclose()
    print(
        f"\n汇总: 通过 {ok}/{runs} | 触发修复 {repaired} | 平均尝试 {total_attempts / max(runs, 1):.2f} | 总耗时 {elapsed:.1f}s"
    )


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    asyncio.run(run(n))
