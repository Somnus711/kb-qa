"""本地 embedding：fastembed + ONNX Runtime（CPU），不依赖外部 API 配额。

模型：BAAI/bge-small-zh-v1.5（fastembed 内置，Qdrant 的 ONNX 转换版 model_optimized.onnx），
512 维。它和 app.embeddings.EmbeddingClient 接口一致：
.model / .dim / async embed(texts) / async embed_batched(texts)。

首次使用会下载模型（约 95MB，另有 tokenizer 小文件）到 data/models/。
默认经 hf-mirror 下载（huggingface.co 直连不通），可用 HF_ENDPOINT 覆盖。
离线加载：设 EMBEDDING_LOCAL_ONLY=1（模型已缓存时不再联网）。
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any, Callable, Sequence

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = "BAAI/bge-small-zh-v1.5"
DEFAULT_DIM = 512
DEFAULT_CACHE_DIR = ROOT / "data" / "models"


class LocalEmbeddingError(RuntimeError):
    """模型加载 / 下载 / 输出维度出错。"""


class LocalEmbedding:
    def __init__(
        self,
        *,
        model_name: str = DEFAULT_MODEL,
        cache_dir: str | Path | None = None,
        dim: int = DEFAULT_DIM,
        threads: int | None = None,
        local_files_only: bool = False,
    ) -> None:
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:  # pragma: no cover - 环境问题
            raise LocalEmbeddingError("未安装 fastembed：pip install fastembed") from exc

        self.model = model_name
        self.dim = dim
        self.cache_dir = Path(cache_dir or DEFAULT_CACHE_DIR)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        supported = {m["model"]: m for m in TextEmbedding.list_supported_models()}
        if model_name not in supported:
            raise LocalEmbeddingError(
                f"fastembed 不支持模型 {model_name}（可选如 BAAI/bge-small-zh-v1.5）"
            )
        options: dict[str, Any] = {
            "model_name": model_name,
            "cache_dir": str(self.cache_dir),
            "local_files_only": local_files_only,
        }
        if threads:
            options["threads"] = threads
        try:
            self._model = TextEmbedding(**options)
        except Exception as exc:  # noqa: BLE001 - 下载/加载错误统一包一层
            raise LocalEmbeddingError(f"加载本地 embedding 模型失败: {exc}") from exc

    def _embed_sync(self, texts: list[str]) -> list[list[float]]:
        vectors = [list(map(float, vec)) for vec in self._model.embed(texts)]
        for vec in vectors:
            if len(vec) != self.dim:
                raise LocalEmbeddingError(
                    f"本地模型输出 {len(vec)} 维，配置是 {self.dim} 维（检查 LOCAL_EMBEDDING_DIM）"
                )
        return vectors

    async def embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        return await asyncio.to_thread(self._embed_sync, list(texts))

    async def embed_batched(
        self,
        texts: Sequence[str],
        *,
        batch_size: int = 64,
        on_batch: Callable[[int, int], None] | None = None,
    ) -> list[list[float]]:
        if batch_size <= 0:
            raise ValueError("batch_size 必须是正整数")
        out: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            out.extend(await self.embed(texts[start : start + batch_size]))
            if on_batch is not None:
                on_batch(min(start + batch_size, len(texts)), len(texts))
        return out

    async def aclose(self) -> None:
        return None
