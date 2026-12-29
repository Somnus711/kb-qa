"""服务入口。

对照 Java：@RestController + @GetMapping 在这里是 @app.get；
依赖注入（Depends）后面几天会用到，今天先不用。
"""

import json
import os
from pathlib import Path as FsPath

from fastapi import FastAPI, HTTPException, Path
from fastapi.responses import StreamingResponse

from app.config import ROOT, ProviderConfig, Settings, UnknownProviderError
from app.embedding_backend import create_embedder
from app.embeddings import EmbeddingConfigError
from app.llm import LLMCallError, LLMClient, LLMConfigError
from app.local_embeddings import LocalEmbeddingError
from app.models import AskIn, AskOut, ChatIn, ChatOut, EchoOut, HealthOut
from app.rag import answer_question
from app.vectorstore import connect

from app.logging_conf import configure_logging

configure_logging()

import logging

logger = logging.getLogger(__name__)

app = FastAPI(title="KB-QA Service", version="0.1.0")

import time
import uuid

from fastapi import Request


@app.middleware("http")
async def access_log(request: Request, call_next):
    rid = uuid.uuid4().hex[:8]
    start = time.perf_counter()
    response = await call_next(request)
    dur = (time.perf_counter() - start) * 1000
    logger.info(
        "rid=%s %s %s -> %s %.1fms",
        rid, request.method, request.url.path, response.status_code, dur,
    )
    response.headers["X-Request-Id"] = rid
    return response

_client: LLMClient | None = None
_clients: dict[str, LLMClient] = {}


def _build_client(
        settings: Settings, provider: str, cfg: ProviderConfig, model: str
) -> LLMClient:
    return LLMClient(
        provider=provider,
        api_key=cfg.api_key,
        base_url=cfg.base_url,
        model=model,
        timeout=settings.timeout,
        max_retries=settings.max_retries,
        max_concurrency=settings.max_concurrency,
    )


def get_client(provider: str | None = None, model: str | None = None) -> LLMClient:
    """按 provider/model 取客户端；连接池按组合缓存，只建一次。

    默认组合沿用 _client 单例；其他提供方或覆盖模型时按 "provider:model" 缓存。
    """
    global _client
    s = Settings.from_env()
    name = (provider or s.provider).strip().lower()
    cfg = s.get_provider(name)
    chosen_model = (model or "").strip() or cfg.model
    if name == s.provider and chosen_model == cfg.model:
        if _client is None:
            _client = _build_client(s, name, cfg, chosen_model)
        return _client
    key = f"{name}:{chosen_model}"
    client = _clients.get(key)
    if client is None:
        client = _build_client(s, name, cfg, chosen_model)
        _clients[key] = client
    return client


def _resolve_client(provider: str | None, model: str | None) -> LLMClient:
    """把 get_client 的配置错误翻译成 HTTP 状态码。"""
    try:
        return get_client(provider, model)
    except UnknownProviderError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except LLMConfigError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/health", response_model=HealthOut)
def health() -> HealthOut:
    """给运维和负载均衡探活用。返回体必须符合 HealthOut。"""
    return HealthOut(status="ok", version=app.version)


@app.get("/echo/{name}", response_model=EchoOut)
def echo_name(name: str = Path(..., min_length=1, max_length=20)) -> EchoOut:
    """原样回显 name，并返回它的长度。长度需在 1–20 之间，否则 422。"""
    return EchoOut(echo=name, length=len(name))


def _completion_params(body: ChatIn) -> dict[str, float]:
    """只把调用方显式传入的可选参数带给上游，不传就不出现在请求体里。"""
    params: dict[str, float] = {}
    if body.temperature is not None:
        params["temperature"] = body.temperature
    return params


@app.post("/chat", response_model=ChatOut)
async def chat(body: ChatIn) -> ChatOut:
    """非流式：等模型说完，一次性返回。"""
    client = _resolve_client(body.provider, body.model)
    messages = [m.model_dump() for m in body.messages]
    try:
        reply = await client.chat(messages, **_completion_params(body))
    except LLMCallError as exc:
        # 上游挂了不是调用方的错：502；如果上游说限流，就 429 让调用方自己退避
        raise HTTPException(status_code=exc.status or 502, detail=str(exc)) from exc
    return ChatOut(reply=reply, model=client.model)


@app.post("/chat/stream")
async def chat_stream(body: ChatIn) -> StreamingResponse:
    """流式：SSE，每吐一个增量就发一行 `data: {...}`，结束时发 `data: [DONE]`。"""
    client = _resolve_client(body.provider, body.model)
    messages = [m.model_dump() for m in body.messages]
    params = _completion_params(body)

    async def event_gen():
        try:
            async for chunk in client.stream_chat(messages, **params):
                yield f"data: {json.dumps({'delta': chunk}, ensure_ascii=False)}\n\n"
        except LLMCallError as exc:
            yield f"data: {json.dumps({'error': str(exc)}, ensure_ascii=False)}\n\n"
        except Exception as exc:  # 流已开始，状态码改不了，只能在流里报错
            logger.exception("stream failed")
            yield f"data: {json.dumps({'error': f'内部错误: {exc}'}, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")


_rag_conn = None
_embedder = None


def get_rag_conn():
    """向量库连接：第一次用时打开并常驻（只读检索，单连接复用）。"""
    global _rag_conn
    if _rag_conn is None:
        db_path = os.getenv("KB_DB_PATH") or str(ROOT / "data" / "kb.sqlite3")
        if not FsPath(db_path).exists():
            raise HTTPException(
                status_code=503, detail=f"向量库不存在：{db_path}，先运行 scripts.build_index"
            )
        _rag_conn = connect(db_path, check_same_thread=False)
    return _rag_conn


def get_embedder():
    """embedding 后端：第一次用时加载本地模型（约 95MB ONNX，首次加载要几秒）。"""
    global _embedder
    if _embedder is None:
        _embedder = create_embedder()
    return _embedder


@app.post("/ask", response_model=AskOut)
async def ask(body: AskIn) -> AskOut:
    """RAG 问答：检索 → 重排 → 拼上下文 → 带引用回答（或拒答）。"""
    client = _resolve_client(None, None)
    try:
        conn = get_rag_conn()
        embedder = get_embedder()
        res = await answer_question(
            body.question,
            conn=conn,
            embedder=embedder,
            llm=client,
            top_k=body.top_k,
            source=body.source,
        )
    except LLMCallError as exc:
        raise HTTPException(status_code=exc.status or 502, detail=str(exc)) from exc
    except (EmbeddingConfigError, LocalEmbeddingError) as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    return AskOut(
        question=res.question,
        answer=res.answer,
        citations=res.citations,
        refused=res.refused,
        refusal_reason=res.refusal_reason,
        citation_ok=res.citation_ok,
        attempts=res.attempts,
        model=client.model,
        elapsed_ms=res.elapsed_ms,
        stage_ms=res.stage_ms,
    )
