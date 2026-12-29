"""向量库：sqlite-vec 封装（零服务，一个 .sqlite3 文件）。

三张表各管一件事：
- chunks：块正文 + 元数据（业务主表，rowid 是自增整数）
- parents：父块（整节）正文，检索命中子块后再取它拼上下文
- vec_chunks：vec0 虚拟表，只有向量和过滤用的 metadata 列；rowid 对齐 chunks.rowid

距离用 cosine distance（0 最相似，2 最不相似）；对外一律换算成 similarity = 1 - distance。
"""

from __future__ import annotations

import hashlib
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import sqlite_vec

from app.chunking import Chunk


class VectorStoreError(RuntimeError):
    """库结构、维度或索引模型不匹配。"""


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    parent_id: str | None
    source: str
    section: str
    text: str
    distance: float
    score: float


@dataclass
class IndexStats:
    parents: int = 0
    total: int = 0
    embedded: int = 0
    skipped: int = 0
    removed: int = 0


def connect(path: str | Path, *, check_same_thread: bool = True) -> sqlite3.Connection:
    """打开库并加载 sqlite-vec 扩展（扩展加载开关用完立即关回去）。

    check_same_thread=False 供服务端复用一条连接：请求可能落在不同线程上。
    """
    conn = sqlite3.connect(str(path), check_same_thread=check_same_thread)
    conn.row_factory = sqlite3.Row
    conn.enable_load_extension(True)
    try:
        sqlite_vec.load(conn)
    finally:
        conn.enable_load_extension(False)
    return conn


def init_schema(conn: sqlite3.Connection, *, dim: int, model: str) -> None:
    """建表（幂等）。库里已有索引时校验维度与模型：不同模型的向量不能混在一个空间里。"""
    conn.execute("CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    existing = {r["key"]: r["value"] for r in conn.execute("SELECT key, value FROM meta")}
    if existing:
        if existing.get("embedding_dim") not in (None, str(dim)):
            raise VectorStoreError(
                f"向量维度不匹配：库里是 {existing['embedding_dim']}，本次是 {dim}"
            )
        if existing.get("embedding_model") not in (None, model):
            raise VectorStoreError(
                f"embedding 模型不匹配：库里是 {existing['embedding_model']}，本次是 {model}（向量空间不同，需重建库）"
            )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS parents(parent_id TEXT PRIMARY KEY, source TEXT NOT NULL, "
        "section TEXT NOT NULL DEFAULT '', text TEXT NOT NULL)"
    )
    conn.execute(
        "CREATE TABLE IF NOT EXISTS chunks(rowid INTEGER PRIMARY KEY, chunk_id TEXT NOT NULL UNIQUE, "
        "parent_id TEXT, source TEXT NOT NULL, section TEXT NOT NULL DEFAULT '', "
        "text TEXT NOT NULL, sha256 TEXT NOT NULL)"
    )
    conn.execute(
        f"CREATE VIRTUAL TABLE IF NOT EXISTS vec_chunks USING vec0("
        f"embedding float[{dim}] distance_metric=cosine, source text)"
    )
    conn.execute(
        "INSERT OR REPLACE INTO meta(key, value) VALUES ('embedding_dim', ?), ('embedding_model', ?)",
        (str(dim), model),
    )
    conn.commit()


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


async def build_index(
    conn: sqlite3.Connection,
    parents: Sequence[Chunk],
    children: Sequence[Chunk],
    embedder: Any,
    *,
    batch_size: int = 64,
    force: bool = False,
    on_progress: Callable[[int, int], None] | None = None,
) -> IndexStats:
    """把切分结果同步进库：新块嵌入，变了的块重嵌，没变的跳过，不在列表里的删掉。

    同步范围 = children/parents 里出现过的 source；其他 source 原样保留。
    嵌入在事务之外先算好；任何一批失败都不会写库，下一次重跑会从缺口继续（幂等）。
    """
    dim = int(getattr(embedder, "dim"))
    model = str(getattr(embedder, "model"))
    init_schema(conn, dim=dim, model=model)

    sources = {c.source for c in children} | {p.source for p in parents}
    existing = {
        r["chunk_id"]: r
        for r in conn.execute("SELECT rowid, chunk_id, source, sha256 FROM chunks")
    }
    new_ids = {c.id for c in children}
    stale = [
        r
        for r in existing.values()
        if r["source"] in sources and r["chunk_id"] not in new_ids
    ]

    to_embed: list[Chunk] = []
    for c in children:
        row = existing.get(c.id)
        if row is not None and not force and row["sha256"] == _sha(c.text):
            continue
        to_embed.append(c)

    skipped = len(children) - len(to_embed)

    def write_base() -> None:
        """同步范围 = 本次传入的 source：删掉这些 source 里不在列表的旧块，upsert 父块。"""
        for r in stale:
            conn.execute("DELETE FROM vec_chunks WHERE rowid = ?", (r["rowid"],))
            conn.execute("DELETE FROM chunks WHERE rowid = ?", (r["rowid"],))
        keep_parents = {p.id for p in parents}
        for p in parents:
            conn.execute(
                "INSERT INTO parents(parent_id, source, section, text) VALUES (?, ?, ?, ?) "
                "ON CONFLICT(parent_id) DO UPDATE SET source=excluded.source, "
                "section=excluded.section, text=excluded.text",
                (p.id, p.source, p.section, p.text),
            )
        old_parents = [
            r["parent_id"]
            for r in conn.execute("SELECT parent_id, source FROM parents")
            if r["source"] in sources and r["parent_id"] not in keep_parents
        ]
        conn.executemany("DELETE FROM parents WHERE parent_id = ?", [(pid,) for pid in old_parents])

    # 逐批嵌入 + 逐批提交：内存里只留一批向量；中途失败时已提交的批重跑会被 sha256 跳过（断点续跑）。
    # 第一批嵌入并校验通过之前不碰库，所以 embedder 配置错误（如维度不对）不会留下半成品。
    embedded = 0
    first = True
    for start in range(0, len(to_embed), batch_size):
        batch = to_embed[start : start + batch_size]
        vecs = await embedder.embed([c.text for c in batch])
        if len(vecs) != len(batch):
            raise VectorStoreError(f"embedder 返回 {len(vecs)} 条向量，期望 {len(batch)} 条")
        for v in vecs:
            if len(v) != dim:
                raise VectorStoreError(f"embedder 返回维度 {len(v)}，期望 {dim}")
        with conn:
            if first:
                write_base()
                first = False
            for c, vec in zip(batch, vecs):
                row = existing.get(c.id)
                if row is None:
                    cur = conn.execute(
                        "INSERT INTO chunks(chunk_id, parent_id, source, section, text, sha256) "
                        "VALUES (?, ?, ?, ?, ?, ?)",
                        (c.id, c.parent_id, c.source, c.section, c.text, _sha(c.text)),
                    )
                    rid = cur.lastrowid
                else:
                    rid = row["rowid"]
                    conn.execute(
                        "UPDATE chunks SET parent_id=?, source=?, section=?, text=?, sha256=? WHERE rowid=?",
                        (c.parent_id, c.source, c.section, c.text, _sha(c.text), rid),
                    )
                    conn.execute("DELETE FROM vec_chunks WHERE rowid = ?", (rid,))
                conn.execute(
                    "INSERT INTO vec_chunks(rowid, embedding, source) VALUES (?, ?, ?)",
                    (rid, sqlite_vec.serialize_float32(vec), c.source),
                )
        embedded += len(batch)
        if on_progress is not None:
            on_progress(embedded, len(to_embed))
    if first:
        with conn:
            write_base()

    total = conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    return IndexStats(parents=len(parents), total=total, embedded=embedded, skipped=skipped, removed=len(stale))


def search(
    conn: sqlite3.Connection,
    query_vector: Sequence[float],
    *,
    top_k: int = 8,
    min_score: float | None = None,
    source: str | None = None,
) -> list[Hit]:
    """向量检索：先取 top_k 个最近邻（元数据过滤在选邻居时就生效），再按阈值丢掉低分。

    top_k 是阈值之前的候选数；过阈值的结果不足 top_k 时不回填。
    """
    if top_k <= 0:
        return []
    meta = {r["key"]: r["value"] for r in conn.execute("SELECT key, value FROM meta")}
    dim = int(meta.get("embedding_dim", "0"))
    if len(query_vector) != dim:
        raise VectorStoreError(f"查询向量维度 {len(query_vector)} 与库维度 {dim} 不一致")

    sql = "SELECT rowid, distance FROM vec_chunks WHERE embedding MATCH ? AND k = ?"
    params: list[Any] = [sqlite_vec.serialize_float32(list(query_vector)), top_k]
    if source is not None:
        sql += " AND source = ?"
        params.append(source)
    if min_score is not None:
        sql += " AND distance <= ?"
        params.append(1.0 - min_score)
    neighbors = conn.execute(sql, params).fetchall()

    if not neighbors:
        return []
    rows = {
        r["rowid"]: r
        for r in conn.execute(
            "SELECT rowid, chunk_id, parent_id, source, section, text FROM chunks WHERE rowid IN (%s)"
            % ",".join("?" * len(neighbors)),
            [n["rowid"] for n in neighbors],
        )
    }
    hits: list[Hit] = []
    for n in neighbors:
        row = rows.get(n["rowid"])
        if row is None:
            continue
        distance = float(n["distance"])
        score = 1.0 - distance
        if min_score is not None and score < min_score:
            continue
        hits.append(
            Hit(
                chunk_id=row["chunk_id"],
                parent_id=row["parent_id"],
                source=row["source"],
                section=row["section"],
                text=row["text"],
                distance=distance,
                score=score,
            )
        )
    hits.sort(key=lambda h: (-h.score, h.chunk_id))
    return hits


def search_diverse(
    conn: sqlite3.Connection,
    query_vector: Sequence[float],
    *,
    top_k: int = 8,
    min_score: float | None = None,
    source: str | None = None,
    max_per_parent: int = 1,
) -> list[Hit]:
    """按父块去重的检索：同一父块最多留 max_per_parent 条（分数最高的）。

    先多取 top_k * 4 个候选（防止去重后不够），再去重取前 top_k 条；去重后不够就返回现有的。
    """
    if top_k <= 0:
        return []
    if max_per_parent <= 0:
        raise ValueError("max_per_parent 必须是正整数")
    candidates = search(conn, query_vector, top_k=top_k * 4, min_score=min_score, source=source)
    counts: dict[str, int] = {}
    picked: list[Hit] = []
    for hit in candidates:
        key = hit.parent_id or hit.chunk_id  # 没有父块的块自己算一组
        if counts.get(key, 0) >= max_per_parent:
            continue
        counts[key] = counts.get(key, 0) + 1
        picked.append(hit)
        if len(picked) >= top_k:
            break
    return picked


def parent_text(conn: sqlite3.Connection, parent_id: str) -> str | None:
    """取父块（整节）正文，给生成阶段拼上下文用。"""
    row = conn.execute("SELECT text FROM parents WHERE parent_id = ?", (parent_id,)).fetchone()
    return row["text"] if row else None


def count_chunks(conn: sqlite3.Connection, source: str | None = None) -> int:
    if source is None:
        return conn.execute("SELECT count(*) FROM chunks").fetchone()[0]
    return conn.execute("SELECT count(*) FROM chunks WHERE source = ?", (source,)).fetchone()[0]
