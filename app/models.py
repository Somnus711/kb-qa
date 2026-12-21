"""接口的数据契约。

在 Java 里这个文件对应的是 DTO + Bean Validation 注解；
在 FastAPI 里它是 pydantic 模型，同时承担三件事：
1. 运行时校验（进来的请求、出去的响应都按它检查）
2. 类型提示（编辑器能补全，mypy 能查）
3. 文档（/docs 里的 schema 由它自动生成，不用手写 Swagger 注解）
"""

from pydantic import BaseModel, Field


class HealthOut(BaseModel):
    """健康检查的响应体。"""

    status: str = Field(description="服务状态，ok 表示可用")
    version: str = Field(description="服务版本号")


class EchoOut(BaseModel):
    """回显接口的响应体。"""

    echo: str = Field(description="原样返回路径参数 name")
    length: int = Field(description="name 的字符长度")
