"""按 EMBEDDING_BACKEND 选 embedding 实现：local（默认）或 http。

- local：fastembed + ONNX，512 维 bge-small-zh-v1.5（D7 实际使用，免费、离线）
- http：OpenAI 兼容 /embeddings（magpie 网关等；D7 曾用 chatbox-ai 1536 维，后因配额耗尽弃用）
两者接口一致：.model / .dim / async embed(texts) / async embed_batched(...)。
"""

from __future__ import annotations

import os
from typing import Any

from app.config import load_dotenv
from app.embeddings import EmbeddingClient, EmbeddingConfigError
from app.local_embeddings import (
    DEFAULT_CACHE_DIR,
    DEFAULT_DIM,
    DEFAULT_MODEL,
    LocalEmbedding,
)


def create_embedder() -> Any:
    load_dotenv()
    backend = os.getenv("EMBEDDING_BACKEND", "local").strip().lower()
    if backend == "local":
        return LocalEmbedding(
            model_name=os.getenv("LOCAL_EMBEDDING_MODEL") or DEFAULT_MODEL,
            cache_dir=os.getenv("LOCAL_EMBEDDING_CACHE_DIR") or DEFAULT_CACHE_DIR,
            dim=int(os.getenv("LOCAL_EMBEDDING_DIM", str(DEFAULT_DIM))),
            threads=int(os.environ["LOCAL_EMBEDDING_THREADS"]) if os.getenv("LOCAL_EMBEDDING_THREADS") else None,
            local_files_only=os.getenv("EMBEDDING_LOCAL_ONLY", "0") == "1",
        )
    if backend == "http":
        return EmbeddingClient.from_env()
    raise EmbeddingConfigError(f"未知 EMBEDDING_BACKEND={backend}（可选 local / http）")
