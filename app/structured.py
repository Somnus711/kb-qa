"""结构化输出闭环：schema 约束 + pydantic 校验 + 校验失败自动修复重试。

模型不是数据库：即使传了 response_format=json_schema，输出也可能
- 被中转忽略或降级
- 包在 markdown 代码围栏里
- 漏字段、类型不对、枚举值不在范围里、数值越界
- 多出 schema 之外的字段（输出漂移）

所以这里把它做成一个闭环：
    请求 → 抠 JSON → pydantic 校验 → 失败就把错误回喂给模型 → 再请求
直到通过，或重试 max_repair 次后抛 StructuredOutputError。
"""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Any, Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from app.llm import LLMClient

logger = logging.getLogger(__name__)

M = TypeVar("M", bound=BaseModel)

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL)


class StructuredOutputError(RuntimeError):
    """重试 max_repair 次之后仍然拿不到合法输出。"""

    def __init__(self, message: str, *, last_error: str, attempts: int) -> None:
        super().__init__(message)
        self.last_error = last_error
        self.attempts = attempts


class RouteAnswer(BaseModel):
    """路由任务的结构化输出模型。

    extra="forbid"：模型多吐字段算失败，让漂移暴露出来，而不是被静默丢掉。
    """

    model_config = ConfigDict(extra="forbid")

    doc: Literal["git", "fastapi", "python"]
    confidence: float = Field(ge=0, le=1)
    keywords: list[str] = Field(min_length=1, max_length=5)

    @model_validator(mode="after")
    def keywords_clean(self):
        if any(not k.strip() for k in self.keywords):
            raise ValueError("keywords 不能包含空字符串")
        if len(set(self.keywords)) != len(self.keywords):
            raise ValueError("keywords 不能重复")
        return self


@dataclass(frozen=True)
class StructuredResult:
    """一次成功的结构化调用结果。"""

    value: BaseModel
    attempts: int


def extract_json(text: str) -> str:
    """从模型输出里抠出 JSON 文本：去 markdown 围栏，取第一个 { 到最后一个 }。"""
    t = (text or "").strip()
    m = _FENCE_RE.search(t)
    if m:
        t = m.group(1).strip()
    start, end = t.find("{"), t.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("输出里没有 JSON 对象")
    return t[start : end + 1]


def to_strict_schema(model_cls: type[BaseModel]) -> dict[str, Any]:
    """把 pydantic 模型转成 OpenAI 风格 strict json_schema 的 response_format。

    strict 模式要求：每个 object 的 additionalProperties 为 false，且所有
    properties 都出现在 required 里（不能有可选字段）。
    """
    schema = model_cls.model_json_schema()

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            node.pop("title", None)  # 去掉 pydantic 生成的 title，减少上游不认的键
            props = node.get("properties")
            if isinstance(props, dict):
                node["additionalProperties"] = False
                node["required"] = list(props.keys())
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(schema)
    return {"name": model_cls.__name__, "strict": True, "schema": schema}


async def structured_call(
    client: LLMClient,
    messages: list[dict[str, Any]],
    model_cls: type[M],
    *,
    max_repair: int = 2,
    **params: Any,
) -> StructuredResult:
    """请求模型按 model_cls 的结构输出；校验失败时把错误回喂给它修复。

    max_repair=2 表示最多总共尝试 3 次（1 次原始 + 2 次修复）。
    """
    response_format = {"type": "json_schema", "json_schema": to_strict_schema(model_cls)}
    convo = list(messages)
    last_error = ""
    for attempt in range(1, max_repair + 2):
        raw = await client.chat(convo, response_format=response_format, **params)
        try:
            data = json.loads(extract_json(raw))
            value = model_cls.model_validate(data)
            return StructuredResult(value=value, attempts=attempt)
        except (ValueError, ValidationError) as exc:
            last_error = str(exc)
            logger.info("structured attempt %d/%d failed: %s", attempt, max_repair + 1, last_error)
            if attempt > max_repair:
                break
            convo = [
                *convo,
                {"role": "assistant", "content": raw},
                {
                    "role": "user",
                    "content": (
                        "上一次输出没有通过校验，请修正后只输出一个 JSON 对象，不要任何其他文字。\n"
                        f"错误：{last_error[:1500]}"
                    ),
                },
            ]
    raise StructuredOutputError(
        f"结构化输出在 {max_repair + 1} 次尝试后仍不合法",
        last_error=last_error,
        attempts=max_repair + 1,
    )
