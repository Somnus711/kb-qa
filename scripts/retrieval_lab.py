"""D7 实验：向量检索（sqlite-vec）对比词面检索，top-k、阈值、元数据过滤。

用法:
    .venv\\Scripts\\python.exe -m scripts.retrieval_lab

前置：已跑过 python -m scripts.build_index（data/kb.sqlite3 存在），magpie 网关开着。
思路和 D6 的 chunk_lab 完全对齐：同一批 6 个问题 + 同一个锚点，只是把「词面打分」
换成「embedding 余弦相似度」，这样命中率可比。
"""

from __future__ import annotations

import asyncio
import os
import re
import sys
from pathlib import Path

from app.embedding_backend import create_embedder
from app.embeddings import EmbeddingConfigError
from app.local_embeddings import LocalEmbeddingError
from app.vectorstore import connect, count_chunks, parent_text, search
from scripts.chunk_lab import QUERIES, build_chunks, lexical_hit, load_docs

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB = os.environ.get("KB_DB_PATH") or str(ROOT / "data" / "kb.sqlite3")

# 和语料无关的问题：用来观察「不该召回时，最高分是多少」。
OFF_TOPIC = [
    "今天北京的天气怎么样，适合出门吗",
    "红烧肉怎么做才好吃",
    "2026 年世界杯的冠军是谁",
    "如何给新生儿办理出生证明",
    "Kubernetes Pod 一直 CrashLoopBackOff 怎么排查",
    "React 的 useEffect 依赖数组怎么写才正确",
]

THRESHOLDS = [0.30, 0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.73, 0.75]
TOP_KS = [1, 3, 5, 8]


def _snip(text: str, n: int = 40) -> str:
    s = re.sub(r"\s+", " ", text).strip()
    return s[:n] + ("…" if len(s) > n else "")


def _anchor_hit(hits, anchor: str) -> bool:
    return any(anchor in h.text for h in hits)


async def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    db_path = Path(DEFAULT_DB)
    if not db_path.exists():
        print(f"找不到向量库 {db_path}，先跑: .venv\\Scripts\\python.exe -m scripts.build_index")
        return 2
    try:
        embedder = create_embedder()
    except (EmbeddingConfigError, LocalEmbeddingError) as exc:
        print(f"embedding 配置错误: {exc}")
        return 2

    conn = connect(db_path)
    try:
        total = count_chunks(conn)
        per_source = ", ".join(f"{s}={count_chunks(conn, s)}" for s in ("progit", "fastapi", "python"))
        print(f"向量库: {db_path} | chunks={total} ({per_source}) | model={embedder.model} dim={embedder.dim}")
        if total == 0:
            print("库是空的，先建库。")
            return 2

        on_qs = [q for q, _ in QUERIES]
        vectors = await embedder.embed(on_qs + OFF_TOPIC)
        on_vecs, off_vecs = vectors[: len(on_qs)], vectors[len(on_qs) :]

        # ---------- 1. 词面 vs 向量：同一个命中@3 口径 ----------
        docs = load_docs()
        chunks, _parents, _dropped = build_chunks("parent_child", docs)
        lex_hits, lex_avg = lexical_hit(chunks, QUERIES)
        vec_hits = 0
        vec_ctx: list[int] = []
        for (q, anchor), qv in zip(QUERIES, on_vecs):
            hs = search(conn, qv, top_k=3)
            if _anchor_hit(hs, anchor):
                vec_hits += 1
                vec_ctx.append(sum(len(h.text) for h in hs))
        print("\n## 1. 词面检索 vs 向量检索（top-3，命中的平均上下文为命中题目的均值）")
        print("| 方法 | 命中@3 | 命中时 top-3 字符合计 |")
        print("|---|---|---|")
        print(f"| 词面 bigram+idf（D6） | {lex_hits}/{len(QUERIES)} | {lex_avg:.0f} |")
        print(f"| 向量 cosine top-3 | {vec_hits}/{len(QUERIES)} | {sum(vec_ctx) / len(vec_ctx) if vec_ctx else 0:.0f} |")

        # ---------- 2. top-k 扫描 ----------
        print("\n## 2. top-k 扫描（无阈值）")
        print("| top_k | 命中@k | 命中题目平均上下文字符（子块合计） |")
        print("|---|---|---|")
        for k in TOP_KS:
            hits = 0
            ctx: list[int] = []
            for (q, anchor), qv in zip(QUERIES, on_vecs):
                hs = search(conn, qv, top_k=k)
                if _anchor_hit(hs, anchor):
                    hits += 1
                    ctx.append(sum(len(h.text) for h in hs))
            print(f"| {k} | {hits}/{len(QUERIES)} | {sum(ctx) / len(ctx) if ctx else 0:.0f} |")

        # ---------- 3. 相似度分布：应答题 vs 无关题 ----------
        print("\n## 3. top-8 的相似度分布（score = 1 - cosine distance，越大越相似）")
        print("| 类型 | 问题 | top-1 | top-3 最低分 | top-8 最低分 |")
        print("|---|---|---|---|---|")
        on_scores: list[tuple[float, float]] = []
        off_scores: list[tuple[float, float]] = []
        for (q, _anchor), qv in zip(QUERIES, on_vecs):
            hs = search(conn, qv, top_k=8)
            s1, s3, s8 = hs[0].score, hs[min(2, len(hs) - 1)].score, hs[-1].score
            on_scores.append((s1, s3))
            print(f"| 应答题 | {q[:22]} | {s1:.3f} | {s3:.3f} | {s8:.3f} |")
        for q, qv in zip(OFF_TOPIC, off_vecs):
            hs = search(conn, qv, top_k=8)
            s1, s3, s8 = hs[0].score, hs[min(2, len(hs) - 1)].score, hs[-1].score
            off_scores.append((s1, s3))
            print(f"| 无关题 | {q[:22]} | {s1:.3f} | {s3:.3f} | {s8:.3f} |")
        print(f"应答题 top-1 最低 {min(s for s, _ in on_scores):.3f}；无关题 top-1 最高 {max(s for s, _ in off_scores):.3f}")

        # ---------- 4. 阈值扫描 ----------
        print("\n## 4. 阈值扫描（top_k=8 之后再按阈值丢低分，不足不回填）")
        print("| min_score | 6 道应答题里至少留 1 条的 | 6 道无关题里被全部挡掉的 | 应答题平均保留条数 |")
        print("|---|---|---|---|")
        for t in THRESHOLDS:
            on_kept = [len(search(conn, qv, top_k=8, min_score=t)) for qv in on_vecs]
            off_kept = [len(search(conn, qv, top_k=8, min_score=t)) for qv in off_vecs]
            print(
                f"| {t:.2f} | {sum(1 for n in on_kept if n)}/{len(on_vecs)} | "
                f"{sum(1 for n in off_kept if n == 0)}/{len(off_vecs)} | {sum(on_kept) / len(on_kept):.1f} |"
            )

        # ---------- 5. 元数据过滤 ----------
        qi = 2  # git rebase 原理 共同祖先
        q, anchor = QUERIES[qi]
        print(f"\n## 5. 元数据过滤（问题: {q}，锚点在第 {qi + 1} 题）")
        print("| 过滤条件 | 返回条数 | top-1 来源 | top-1 分数 | top-1 章节 | 命中锚点 |")
        print("|---|---|---|---|---|---|")
        for label, src in [("无过滤", None), ("source=fastapi", "fastapi"), ("source=progit", "progit"), ("source=python", "python")]:
            hs = search(conn, on_vecs[qi], top_k=3, source=src)
            top = hs[0] if hs else None
            if src is not None:
                assert all(h.source == src for h in hs)
            top_src = top.source if top else "-"
            top_score = f"{top.score:.3f}" if top else "-"
            top_sec = _snip(top.section, 26) if top else "-"
            print(
                f"| {label} | {len(hs)} | {top_src} | {top_score} | {top_sec} | "
                f"{'是' if _anchor_hit(hs, anchor) else '否'} |"
            )

        # ---------- 6. 子块检索 → 父块当上下文 ----------
        print("\n## 6. 同一批命中：子块合计字符 vs 去重后的父块合计字符（top-3）")
        print("| 问题 | 子块字符 | 父块数 | 父块字符 | top-1 子块片段 |")
        print("|---|---|---|---|---|")
        child_sum = 0
        parent_sum = 0
        for (q, _anchor), qv in zip(QUERIES, on_vecs):
            hs = search(conn, qv, top_k=3)
            pids = list(dict.fromkeys(h.parent_id for h in hs if h.parent_id))
            pchars = sum(len(parent_text(conn, pid) or "") for pid in pids)
            cchars = sum(len(h.text) for h in hs)
            child_sum += cchars
            parent_sum += pchars
            print(f"| {q[:22]} | {cchars} | {len(pids)} | {pchars} | {_snip(hs[0].text, 30)} |")
        print(f"平均：子块 {child_sum / len(QUERIES):.0f} 字符，父块 {parent_sum / len(QUERIES):.0f} 字符")
        print("\n[lab done]")
        return 0
    finally:
        conn.close()
        await embedder.aclose()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
