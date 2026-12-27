"""D7 建库脚本：三本语料 → 父子切分 → embedding → sqlite-vec。

用法:
    .venv\\Scripts\\python.exe -m scripts.build_index
    .venv\\Scripts\\python.exe -m scripts.build_index --force        # 全部重新嵌入
    .venv\\Scripts\\python.exe -m scripts.build_index --db data\\test.sqlite3

- 切分口径与 D6 的 chunk_lab 完全一致：parent_child，child_size=400，overlap=50，合并/过滤 <80。
- 幂等：第二次跑内容没变时 embedded=0（不调用 embedding 接口）；改了某个块只重嵌那几块。
- 逐批提交：中途断网/超时，重跑会跳过已写好的块，从缺口接着嵌。
- 库默认放 data/kb.sqlite3（已 gitignore），可用 KB_DB_PATH 或 --db 覆盖。
"""

from __future__ import annotations

import argparse
import asyncio
import os
import time
from pathlib import Path

from app.embedding_backend import create_embedder
from app.embeddings import EmbeddingCallError, EmbeddingConfigError
from app.local_embeddings import LocalEmbeddingError
from app.vectorstore import VectorStoreError, build_index, connect, count_chunks
from scripts.chunk_lab import build_chunks, load_docs

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB = os.environ.get("KB_DB_PATH") or str(ROOT / "data" / "kb.sqlite3")


async def run(args: argparse.Namespace) -> int:
    docs = load_docs()
    chunks, parents, dropped = build_chunks("parent_child", docs)
    print(f"corpus: {list(docs)} | chars={sum(len(t) for t in docs.values()):,}")
    print(f"chunks: children={len(chunks)} parents={len(parents)} dropped={dropped}")

    embedder = create_embedder()
    print(f"embedder: model={embedder.model} dim={embedder.dim}")
    db_path = Path(args.db)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = connect(db_path)
    try:
        last_pct = [-1]

        def on_progress(done: int, total: int) -> None:
            pct = done * 100 // total
            if pct >= last_pct[0] + 10 or done == total:
                print(f"  embed {done}/{total} ({pct}%)", flush=True)
                last_pct[0] = pct

        t0 = time.perf_counter()
        stats = await build_index(
            conn, parents, chunks, embedder,
            batch_size=args.batch_size, force=args.force, on_progress=on_progress,
        )
        elapsed = time.perf_counter() - t0
        print(
            f"done in {elapsed:.1f}s: embedded={stats.embedded} skipped={stats.skipped} "
            f"removed={stats.removed} parents={stats.parents} total={stats.total}"
        )
        per_source = ", ".join(f"{s}={count_chunks(conn, s)}" for s in docs)
        print(f"db: {db_path} ({db_path.stat().st_size / 1024 / 1024:.1f} MB) | {per_source}")
        return 0
    finally:
        conn.close()
        await embedder.aclose()


def main() -> None:
    parser = argparse.ArgumentParser(description="建向量库（幂等）")
    parser.add_argument("--db", default=DEFAULT_DB, help="sqlite 文件路径，默认 data/kb.sqlite3")
    parser.add_argument("--batch-size", type=int, default=64, help="每次 embedding 请求的文本条数")
    parser.add_argument("--force", action="store_true", help="忽略 sha256，全部重新嵌入")
    args = parser.parse_args()
    try:
        raise SystemExit(asyncio.run(run(args)))
    except (EmbeddingConfigError, EmbeddingCallError, LocalEmbeddingError, VectorStoreError) as exc:
        print(f"ERROR: {exc}")
        raise SystemExit(2)


if __name__ == "__main__":
    main()
