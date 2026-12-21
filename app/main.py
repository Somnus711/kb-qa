"""服务入口。

对照 Java：@RestController + @GetMapping 在这里是 @app.get；
依赖注入（Depends）后面几天会用到，今天先不用。
"""

from fastapi import FastAPI

from app.models import HealthOut

app = FastAPI(title="KB-QA Service", version="0.1.0")


@app.get("/health", response_model=HealthOut)
def health() -> HealthOut:
    """给运维和负载均衡探活用。返回体必须符合 HealthOut。"""
    return HealthOut(status="ok", version=app.version)
