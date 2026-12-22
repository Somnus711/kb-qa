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
