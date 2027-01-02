"""D13 词面检索与 RRF 融合的单元测试（不联网）。"""
from app.lexical import BM25Index, rrf_fuse, tokenize


def _index():
    # row: (rowid, chunk_id, parent_id, source, section, text)
    rows = [
        (1, "fastapi#1", "fastapi#1", "fastapi", "响应模型 > 总结", "使用 response_model 参数可以过滤私有数据 password 字段。"),
        (2, "progit#1", "progit#1", "progit", "关于", "Pro Git book written by Scott Chacon and Ben Straub"),
        (3, "progit#2", "progit#2", "progit", "变基", "git rebase --onto master server client 把 client 里的提交重放到 master"),
        (4, "fastapi#2", "fastapi#2", "fastapi", "其它", "今天天气不错我们去公园散步"),
    ]
    return BM25Index(rows)


def test_tokenize_english_and_chinese_bigram():
    toks = tokenize("Query(max_length=50) 变基")
    assert "query" in toks and "max_length" in toks
    assert "变基" in toks  # 中文 bigram 保留关键词


def test_bm25_keyword_match_and_source_filter():
    idx = _index()
    hits = idx.query("谁写的 Pro Git", top_n=3)
    assert hits and hits[0].chunk_id == "progit#1"
    # source 过滤生效：限定 progit 搜私有数据不应返回 fastapi 的块
    assert all(h.source == "progit" for h in idx.query("私有数据", source="progit"))


def test_rrf_fusion_lets_keyword_hit_rise():
    vec = ["a", "b", "c"]          # 向量路没召回真块（在后面的列表里）
    lex = ["d", "e"]               # 词面路第一命中 d
    fused = dict(rrf_fuse([vec, lex], rrf_k=60))
    # d 在词面第 1 → 1/61；a 在向量第 1 且只出现一次 → 也是 1/61，并列按字典序
    assert abs(fused["d"] - 1 / 61) < 1e-9
    assert fused["d"] > fused["c"]
    # 两路都出现的 c 应该超过只出现一次且名次靠后的 b
    vec2, lex2 = ["x", "c"], ["y", "c"]
    scores = dict(rrf_fuse([vec2, lex2]))
    assert scores["c"] > scores["x"]

import asyncio
from types import SimpleNamespace

import app.rag as rag


async def _done(v):
    return v


def test_answer_question_hybrid_uses_hybrid_search(monkeypatch):
    # 集成点：retrieval=hybrid 时走混合检索，不被向量 min_score 硬门挡掉
    called = {}

    def fake_hybrid(conn, query, qvec, *, top_k, source, pool):
        called["params"] = {"top_k": top_k, "source": source, "pool": pool}
        return []  # 返回空 -> 走检索门拒答，不再调 LLM

    monkeypatch.setattr(rag, "search_hybrid", fake_hybrid)
    fake_embedder = SimpleNamespace(embed=lambda texts: _done([[0.1] * 4]))
    out = asyncio.run(rag.answer_question("q", conn=None, embedder=fake_embedder, llm=None, retrieval="hybrid", min_score=0.99))
    assert out.refused and out.refusal_reason == "no_retrieval_hit"
    assert called["params"]["top_k"] == 8
