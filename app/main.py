"""服务入口。

对照 Java：@RestController + @GetMapping 在这里是 @app.get；
依赖注入（Depends）后面几天会用到，今天先不用。
"""

from fastapi import FastAPI, Path

from app.models import EchoOut, HealthOut

app = FastAPI(title="KB-QA Service", version="0.1.0")


@app.get("/health", response_model=HealthOut)
def health() -> HealthOut:
    """给运维和负载均衡探活用。返回体必须符合 HealthOut。"""
    return HealthOut(status="ok", version=app.version)

@app.get("/echo/{name}", response_model=EchoOut)
def echo_name(name: str = Path(..., min_length=1, max_length=20)) -> EchoOut:
    """原样回显 name，并返回它的长度。长度需在 1–20 之间，否则 422。"""
    return EchoOut(echo=name, length=len(name))
