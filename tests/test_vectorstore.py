"""向量库测试：真 sqlite-vec 文件库 + 假 embedder（不联网）。"""

import asyncio

import pytest

from app.chunking import Chunk
from app.vectorstore import (
    VectorStoreError,
    build_index,
    connect,
    count_chunks,
    parent_text,
    search,
    search_diverse,
)


class FakeEmbedder:
    """按文本查表返回向量；没配置的文本给一个固定方向。记录每次调用的批次。"""

    def __init__(self, table=None, dim=4, model="fake-embed"):
        self.table = table or {}
        self.dim = dim
        self.model = model
        self.calls: list[list[str]] = []

    async def embed(self, texts):
        self.calls.append(list(texts))
        return [list(self.table.get(t, [0.0, 0.0, 0.0, 1.0][: self.dim])) for t in texts]


def _chunk(chunk_id: str, source: str, text: str, parent_id: str) -> Chunk:
    return Chunk(chunk_id, source, f"section-{source}", text, 0, len(text), parent_id)


def _fixture():
    parents = [
        Chunk("a#p00000", "a", "section-a", "A section text.", 0, 10),
        Chunk("b#p00000", "b", "section-b", "B section text.", 0, 10),
    ]
    children = [
        _chunk("a#p00000c000", "a", "alpha apple", "a#p00000"),
        _chunk("a#p00000c001", "a", "beta banana", "a#p00000"),
        _chunk("b#p00000c000", "b", "gamma grape", "b#p00000"),
    ]
    table = {
        "alpha apple": [1, 0, 0, 0],
        "beta banana": [0.8, 0.6, 0, 0],
        "gamma grape": [0, 1, 0, 0],
        "alpha apricot": [0.6, 0.8, 0, 0],
    }
    return parents, children, FakeEmbedder(table)


def _run(coro):
    return asyncio.run(coro)


def test_build_search_order_threshold_and_source_filter(tmp_path):
    parents, children, embedder = _fixture()
    conn = connect(tmp_path / "kb.sqlite3")
    try:
        stats = _run(build_index(conn, parents, children, embedder))
        assert (stats.embedded, stats.skipped, stats.total, stats.parents) == (3, 0, 3, 2)
        assert embedder.calls == [[c.text for c in children]]
        assert count_chunks(conn) == 3 and count_chunks(conn, "a") == 2

        q = [1, 0, 0, 0]
        hits = search(conn, q, top_k=2)
        assert [h.chunk_id for h in hits] == ["a#p00000c000", "a#p00000c001"]
        assert hits[0].score == pytest.approx(1.0, abs=1e-5)
        assert hits[1].score == pytest.approx(0.8, abs=1e-5)
        assert hits[0].section == "section-a" and hits[0].source == "a"

        # 阈值在 top_k 之后过滤：只留分数 >= 0.9 的，不回填
        only = search(conn, q, top_k=2, min_score=0.9)
        assert [h.chunk_id for h in only] == ["a#p00000c000"]

        # 元数据过滤在选邻居时生效：a 的两条更近，但 source=b 仍能取到 b 自己的邻居
        b_hits = search(conn, q, top_k=2, source="b")
        assert [h.chunk_id for h in b_hits] == ["b#p00000c000"]
        assert search(conn, q, top_k=0) == []

        assert parent_text(conn, "a#p00000") == "A section text."
        assert parent_text(conn, "nope") is None

        with pytest.raises(VectorStoreError, match="维度"):
            search(conn, [1, 0, 0], top_k=1)
    finally:
        conn.close()


def test_rebuild_is_idempotent_and_only_reembeds_changes(tmp_path):
    parents, children, embedder = _fixture()
    conn = connect(tmp_path / "kb.sqlite3")
    try:
        _run(build_index(conn, parents, children, embedder))
        again = _run(build_index(conn, parents, children, embedder))
        assert (again.embedded, again.skipped, again.removed, again.total) == (0, 3, 0, 3)
        assert len(embedder.calls) == 1  # 第二次一条都没重新嵌入

        changed = list(children)
        changed[0] = _chunk("a#p00000c000", "a", "alpha apricot", "a#p00000")
        stats = _run(build_index(conn, parents, changed, embedder))
        assert (stats.embedded, stats.skipped, stats.removed) == (1, 2, 0)
        assert embedder.calls[-1] == ["alpha apricot"]
        top = search(conn, [0.6, 0.8, 0, 0], top_k=1)[0]
        assert top.chunk_id == "a#p00000c000" and top.text == "alpha apricot"
        # 旧的 [1,0,0,0] 方向已经删掉：问它时最近的应当是 beta（0.8 相似）而不是旧向量
        assert search(conn, [1, 0, 0, 0], top_k=1)[0].chunk_id == "a#p00000c001"

        # 同步范围 = 本次传入的 source（a）；a 里不在列表的旧块被删掉，没传的 source b 原样保留
        stats = _run(build_index(conn, parents[:1], changed[:1], embedder))
        assert (stats.removed, stats.total, stats.skipped, stats.embedded) == (1, 2, 1, 0)
        assert search(conn, [1, 0, 0, 0], top_k=3, source="b")[0].chunk_id == "b#p00000c000"
        assert parent_text(conn, "b#p00000") == "B section text."
        assert parent_text(conn, "a#p00000") == "A section text."

        forced = _run(build_index(conn, parents[:1], changed[:1], embedder, force=True))
        assert (forced.embedded, forced.skipped) == (1, 0)
    finally:
        conn.close()


def test_model_or_dim_mismatch_is_rejected(tmp_path):
    parents, children, embedder = _fixture()
    conn = connect(tmp_path / "kb.sqlite3")
    try:
        _run(build_index(conn, parents, children, embedder))
        with pytest.raises(VectorStoreError, match="模型不匹配"):
            _run(build_index(conn, parents, children, FakeEmbedder(model="another-embed")))
        with pytest.raises(VectorStoreError, match="维度不匹配"):
            _run(build_index(conn, parents, children, FakeEmbedder(dim=8)))
    finally:
        conn.close()


def test_embedder_returning_wrong_dimension_writes_nothing(tmp_path):
    parents, children, embedder = _fixture()
    embedder.table["alpha apple"] = [1, 0, 0]  # 期望 4 维
    conn = connect(tmp_path / "kb.sqlite3")
    try:
        with pytest.raises(VectorStoreError, match="维度"):
            _run(build_index(conn, parents, children, embedder))
        assert count_chunks(conn) == 0
    finally:
        conn.close()


def test_search_diverse_keeps_at_most_n_per_parent(tmp_path):
    parents, children, embedder = _fixture()
    conn = connect(tmp_path / "kb.sqlite3")
    try:
        _run(build_index(conn, parents, children, embedder))
        q = [1, 0, 0, 0]
        # 不去重时前两条来自同一个父块 a
        assert [h.parent_id for h in search(conn, q, top_k=2)] == ["a#p00000", "a#p00000"]
        picks = search_diverse(conn, q, top_k=2, max_per_parent=1)
        assert [h.chunk_id for h in picks] == ["a#p00000c000", "b#p00000c000"]
        assert len(search_diverse(conn, q, top_k=2, max_per_parent=2)) == 2
        assert search_diverse(conn, q, top_k=0) == []
    finally:
        conn.close()
