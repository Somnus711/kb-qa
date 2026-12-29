"""接口的数据契约。

在 Java 里这个文件对应的是 DTO + Bean Validation 注解；
在 FastAPI 里它是 pydantic 模型，同时承担三件事：
1. 运行时校验（进来的请求、出去的响应都按它检查）
2. 类型提示（编辑器能补全，mypy 能查）
3. 文档（/docs 里的 schema 由它自动生成，不用手写 Swagger 注解）
"""

from typing import Literal

from pydantic import BaseModel, Field


class HealthOut(BaseModel):
    """健康检查的响应体。"""

    status: str = Field(description="服务状态，ok 表示可用")
    version: str = Field(description="服务版本号")


class EchoOut(BaseModel):
    """回显接口的响应体。"""

    echo: str = Field(description="原样返回路径参数 name")
    length: int = Field(description="name 的字符长度")


class ChatMessage(BaseModel):
    """一条对话消息。role 只有三种：系统设定、用户、模型。"""

    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1, description="消息正文")


class ChatIn(BaseModel):
    """聊天请求体。"""

    messages: list[ChatMessage] = Field(
        min_length=1,
        max_length=50,
        description="本轮上下文。多轮对话由调用方把历史也一起带上来",
    )
    provider: str | None = Field(
        default=None,
        min_length=1,
        max_length=32,
        description="模型提供方：deepseek / magpie。不传则用 LLM_PROVIDER 配置的默认值",
    )
    model: str | None = Field(
        default=None,
        min_length=1,
        max_length=128,
        description="覆盖该提供方的默认模型名；不传则用提供方配置的模型",
    )
    temperature: float | None = Field(
        default=None,
        ge=0,
        le=2,
        description="采样温度，范围 0–2；不传则使用上游默认值",
    )


class ChatOut(BaseModel):
    """聊天响应体。"""

    reply: str = Field(description="模型回复正文")
    model: str = Field(description="实际使用的模型名")


class AskIn(BaseModel):
    """RAG 问答请求体。"""

    question: str = Field(min_length=1, max_length=500, description="用户问题")
    top_k: int = Field(default=8, ge=1, le=20, description="向量召回条数（重排前）")
    source: str | None = Field(
        default=None,
        min_length=1,
        max_length=32,
        description="限定语料来源：fastapi / progit / python；不传则全库检索",
    )


class CitationOut(BaseModel):
    """一条引用：回答里 [index] 对应的那块资料。"""

    index: int = Field(description="回答里的引用编号 [n]")
    source: str = Field(description="语料来源")
    section: str = Field(description="章节路径")
    snippet: str = Field(description="所用资料正文的前 160 字")
    score: float = Field(description="向量相似度分数（0–1）")
    chunk_id: str = Field(description="命中的子块 id")
    parent_id: str | None = Field(default=None, description="所属父块 id；没有父块时为 null")


class AskOut(BaseModel):
    """RAG 问答响应体。"""

    question: str = Field(description="原始问题")
    answer: str = Field(description="回答正文；拒答时为固定拒答句")
    citations: list[CitationOut] = Field(description="回答里真正引用到的资料块")
    refused: bool = Field(description="是否拒答")
    refusal_reason: str | None = Field(
        default=None, description="no_retrieval_hit / no_context_budget / model_refused"
    )
    citation_ok: bool = Field(description="引用校验是否通过")
    attempts: int = Field(description="生成尝试次数（含引用不合格后的重写）")
    model: str = Field(description="实际使用的模型名")
    elapsed_ms: float = Field(description="总耗时（毫秒）")
    stage_ms: dict[str, float] = Field(
        default_factory=dict, description="各阶段耗时：retrieve / rerank / context / generate"
    )
