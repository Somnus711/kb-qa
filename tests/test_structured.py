"""D5 结构化输出闭环测试：假客户端脚本化回复，验证解析、校验与修复重试。"""

import asyncio
import json

import pytest

from app.structured import (
    RouteAnswer,
    StructuredOutputError,
    extract_json,
    structured_call,
    to_strict_schema,
)


class ScriptedClient:
    """按顺序吐出预设回复的假客户端，记录每次收到的消息和参数。"""

    def __init__(self, replies: list[str]) -> None:
        self._replies = list(replies)
        self.calls: list[dict] = []

    async def chat(self, messages, **params) -> str:
        self.calls.append({"messages": list(messages), "params": params})
        return self._replies.pop(0)


VALID = '{"doc": "git", "confidence": 0.9, "keywords": ["rebase"]}'


def test_to_strict_schema_marks_all_required_and_forbids_extra():
    fmt = to_strict_schema(RouteAnswer)
    schema = fmt["schema"]

    assert fmt["strict"] is True
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == {"doc", "confidence", "keywords"}


def test_extract_json_strips_markdown_fence():
    raw = '```json\n{"doc": "git", "confidence": 0.9, "keywords": ["rebase"]}\n```'

    assert json.loads(extract_json(raw))["doc"] == "git"


def test_extract_json_takes_object_out_of_prose():
    raw = '思考：这是 git 问题。\n答案：{"doc": "git", "confidence": 0.9, "keywords": ["rebase"]}'

    assert json.loads(extract_json(raw))["doc"] == "git"


def test_valid_first_try():
    client = ScriptedClient([VALID])

    res = asyncio.run(
        structured_call(client, [{"role": "user", "content": "q"}], RouteAnswer)
    )

    assert res.attempts == 1
    assert res.value.doc == "git"
    assert client.calls[0]["params"]["response_format"]["type"] == "json_schema"


def test_invalid_json_then_repaired():
    client = ScriptedClient(["思考：这是 git 问题，不是 JSON", VALID])

    res = asyncio.run(
        structured_call(client, [{"role": "user", "content": "q"}], RouteAnswer)
    )

    assert res.attempts == 2
    # 第二次请求必须把上一次的错误回喂给模型
    feedback = client.calls[1]["messages"][-1]["content"]
    assert "上一次输出没有通过校验" in feedback


def test_business_rule_violation_then_repaired():
    bad = '{"doc": "git", "confidence": 1.5, "keywords": ["rebase"]}'
    client = ScriptedClient([bad, VALID])

    res = asyncio.run(
        structured_call(client, [{"role": "user", "content": "q"}], RouteAnswer)
    )

    assert res.attempts == 2
    assert res.value.confidence == 0.9


def test_gives_up_after_max_repair():
    client = ScriptedClient(["不是 JSON"] * 5)

    with pytest.raises(StructuredOutputError) as exc_info:
        asyncio.run(
            structured_call(
                client, [{"role": "user", "content": "q"}], RouteAnswer, max_repair=2
            )
        )

    assert exc_info.value.attempts == 3
    assert len(client.calls) == 3


def test_duplicate_keywords_then_repaired():
    bad = '{"doc": "git", "confidence": 0.9, "keywords": ["rebase", "rebase"]}'
    client = ScriptedClient([bad, VALID])
    res = asyncio.run(structured_call(client, [{"role": "user", "content": "q"}], RouteAnswer))
    assert res.attempts == 2
    assert "keywords 不能重复" in client.calls[1]["messages"][-1]["content"]