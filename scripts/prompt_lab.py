"""D4 Prompt 实验：同一个任务，四种写法，各跑 5 次，比较输出稳定性。

用法:
    .venv\\Scripts\\python.exe -m scripts.prompt_lab [runs]

任务：把一个问题路由到三本手册之一（git / fastapi / python），输出 JSON。
五种写法：
  zero_shot   只靠系统提示约束格式
  few_shot    给 2 个示例
  cot         要求先推理再给答案（推理写在 JSON 外面）
  json_schema 用 response_format=json_schema 强制结构
  cot_json    CoT 的推理写进 JSON 的 reasoning 字段，再套 json_schema
"""

from __future__ import annotations

import asyncio
import json
import sys
import time

from app.config import Settings
from app.llm import LLMClient

QUESTION = "FastAPI 里怎么用 pydantic 做响应模型的字段校验？"
EXPECTED_DOC = "fastapi"

ROUTE_SCHEMA = {
    "name": "route_question",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "doc": {"type": "string", "enum": ["git", "fastapi", "python"]},
            "confidence": {"type": "number"},
            "keywords": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["doc", "confidence", "keywords"],
        "additionalProperties": False,
    },
}

SYSTEM = (
    "你是一个问题路由助手。判断这个问题应该去哪本文档里找答案："
    "git / fastapi / python。"
    '只输出一个 JSON 对象，不要任何其他文字，格式：{"doc": "...", '
    '"confidence": 0到1之间的数字, "keywords": ["..."]}'
)

# 带 reasoning 字段的 schema：思考必须放进 JSON 里，而不是散在 JSON 外面。
# strict: true 要求每个 properties 都出现在 required 里，且 additionalProperties 为 false。
ROUTE_SCHEMA_WITH_REASONING = {
    "name": "route_question_with_reasoning",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "reasoning": {"type": "string"},
            "doc": {"type": "string", "enum": ["git", "fastapi", "python"]},
            "confidence": {"type": "number"},
            "keywords": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["reasoning", "doc", "confidence", "keywords"],
        "additionalProperties": False,
    },
}

SYSTEM_COT_JSON = (
    "你是一个问题路由助手。判断这个问题应该去哪本文档里找答案："
    "git / fastapi / python。"
    "先在 reasoning 字段里写简要推理，再给 doc / confidence / keywords。"
    "只输出一个 JSON 对象，不要任何其他文字。"
)


def messages_zero_shot() -> list[dict[str, str]]:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": QUESTION}]


def messages_few_shot() -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "git rebase 和 merge 有什么区别？"},
        {"role": "assistant", "content": '{"doc": "git", "confidence": 0.95, "keywords": ["rebase", "merge"]}'},
        {"role": "user", "content": "Python 的列表推导式怎么写？"},
        {"role": "assistant", "content": '{"doc": "python", "confidence": 0.9, "keywords": ["列表推导式"]}'},
        {"role": "user", "content": QUESTION},
    ]


def messages_cot() -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": "你是一个问题路由助手。先一步步推理这个问题在问什么、属于哪本文档，再给出最终 JSON。",
        },
        {
            "role": "user",
            "content": QUESTION + '\n\n请按如下格式输出：\n思考：...\n答案：{"doc": "...", '
            '"confidence": 0到1之间的数字, "keywords": ["..."]}',
        },
    ]


def messages_cot_json() -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_COT_JSON},
        {"role": "user", "content": QUESTION},
    ]


VARIANTS = {
    "zero_shot": (messages_zero_shot, {}),
    "few_shot": (messages_few_shot, {}),
    "cot": (messages_cot, {}),
    "json_schema": (
        messages_zero_shot,
        {"response_format": {"type": "json_schema", "json_schema": ROUTE_SCHEMA}},
    ),
    "cot_json": (
        messages_cot_json,
        {"response_format": {"type": "json_schema", "json_schema": ROUTE_SCHEMA_WITH_REASONING}},
    ),
}


def parse_result(text: str) -> tuple[bool, bool, str]:
    """返回 (是否合法 JSON, doc 是否正确, 备注)。"""
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        return False, False, f"not JSON: {exc.msg}"
    if not isinstance(obj, dict) or "doc" not in obj:
        return False, False, "missing doc"
    return True, obj.get("doc") == EXPECTED_DOC, str(obj.get("doc"))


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
    results: dict[str, dict] = {}
    for vname, (builder, params) in VARIANTS.items():
        msgs = builder()
        ok = correct = 0
        t0 = time.perf_counter()
        for i in range(runs):
            text = await client.chat(msgs, **params)
            parsed, is_right, note = parse_result(text)
            ok += int(parsed)
            correct += int(is_right)
            if not (parsed and is_right):
                print(f"  [{vname} #{i + 1}] {note} | {text[:80]!r}")
        avg_ms = (time.perf_counter() - t0) * 1000 / runs
        results[vname] = {"json_ok": ok, "correct": correct, "avg_ms": round(avg_ms, 0)}
    await client.aclose()
    print("\n| 写法 | JSON 合法 | doc 正确 | 平均耗时 ms |")
    print("|---|---|---|---|")
    for vname, r in results.items():
        print(f"| {vname} | {r['json_ok']}/{runs} | {r['correct']}/{runs} | {r['avg_ms']} |")


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    asyncio.run(run(n))
