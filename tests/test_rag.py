import asyncio
import sqlite3

import app.rag as rag
from app.rag import (
    REFUSAL_TEXT,
    ContextBlock,
    answer_question,
    build_context,
    build_messages,
    generate_with_citation_check,
    is_refusal,
    llm_rerank,
    verify_citations,
)
from app.vectorstore import Hit


def _hit(cid, pid, text, score=0.9, source="fastapi", section="响应模型"):
    return Hit(
        chunk_id=cid, parent_id=pid, source=source, section=section, text=text,
        distance=1 - score, score=score,
    )


def _parents(*texts):
    conn = sqlite3.connect(":memory:")
    conn.row_factory = sqlite3.Row
    conn.execute("CREATE TABLE parents(parent_id TEXT PRIMARY KEY, source TEXT, section TEXT, text TEXT)")
    for i, t in enumerate(texts, 1):
        conn.execute("INSERT INTO parents VALUES (?,?,?,?)", (f"p{i}", "fastapi", "节", t))
    return conn


class FakeLLM:
    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []

    async def chat(self, messages, **params):
        self.calls.append(messages)
        item = self.replies.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class FakeEmbedder:
    async def embed(self, texts):
        return [[0.1, 0.2] for _ in texts]


class BoomLLM:
    async def chat(self, *args, **kwargs):
        raise AssertionError("这条路径不应该调用 LLM")


def test_build_context_prefers_parent_and_dedupes():
    conn = _parents("父块一节内容" * 3, "第二父块")
    hits = [_hit("c1", "p1", "子块1"), _hit("c2", "p1", "子块2"), _hit("c3", "p2", "子块3"), _hit("c4", "p9", "没有父块的子块")]
    blocks = build_context(conn, hits)
    assert [b.index for b in blocks] == [1, 2, 3]
    assert blocks[0].expanded and blocks[0].text.startswith("父块一节内容")
    assert blocks[0].hit.chunk_id == "c1"
    assert blocks[1].expanded and blocks[1].hit.chunk_id == "c3"  # c2 同一父块被跳过
    assert not blocks[2].expanded and blocks[2].text == "没有父块的子块"


def test_build_context_falls_back_when_parent_too_big():
    conn = _parents("长" * 100)
    blocks = build_context(conn, [_hit("c1", "p1", "子块原文")], per_block_max=50)
    assert len(blocks) == 1 and not blocks[0].expanded and blocks[0].text == "子块原文"


def test_build_context_respects_char_budget():
    conn = _parents("甲" * 80, "乙" * 80, "丙" * 80)
    hits = [_hit("c1", "p1", "x"), _hit("c2", "p2", "x"), _hit("c3", "p3", "x")]
    blocks = build_context(conn, hits, max_chars=260, per_block_max=500)
    assert [b.index for b in blocks] == [1, 2]
    assert sum(len(b.text) for b in blocks) < 260
    tiny = build_context(conn, hits[:1], max_chars=60, per_block_max=500)
    assert len(tiny) == 1 and tiny[0].truncated and len(tiny[0].text) == 60 - len("[1] 来源：fastapi · 响应模型\n")


def test_verify_citations():
    ok = verify_citations("响应模型用于过滤输出 [1]，也能校验类型 [2]。", 3)
    assert ok.ok and ok.cited == [1, 2] and ok.unknown == []
    unknown = verify_citations("引用了一个不存在的资料 [5]。", 3)
    assert not unknown.ok and unknown.unknown == [5]
    missing = verify_citations("没有任何引用的回答。", 3)
    assert not missing.ok and missing.problems == ["回答没有任何 [n] 引用编号"]
    assert verify_citations(REFUSAL_TEXT, 3).ok and is_refusal(REFUSAL_TEXT)


def test_build_messages_contains_rules_and_context():
    block = ContextBlock(1, _hit("c1", None, "正文"), "正文", True)
    msgs = build_messages("问题？", [block])
    assert msgs[0]["role"] == "system" and REFUSAL_TEXT in msgs[0]["content"]
    assert "[1] 来源：fastapi · 响应模型\n正文" in msgs[1]["content"]
    assert "问题？" in msgs[1]["content"]


def test_answer_question_refuses_without_llm_when_no_hits(monkeypatch):
    monkeypatch.setattr(rag, "search", lambda *a, **k: [])
    res = asyncio.run(answer_question("今天天气", conn=None, embedder=FakeEmbedder(), llm=BoomLLM()))
    assert res.refused and res.refusal_reason == "no_retrieval_hit"
    assert res.attempts == 0 and res.answer == REFUSAL_TEXT and res.citations == []


def test_answer_question_returns_only_cited_blocks(monkeypatch):
    hit = _hit("c1", None, "response_model 用来做响应过滤与校验。")
    monkeypatch.setattr(rag, "search", lambda *a, **k: [hit])
    llm = FakeLLM(["response_model 用于过滤输出并校验字段 [1]。"])
    res = asyncio.run(
        answer_question("response_model 做什么", conn=None, embedder=FakeEmbedder(), llm=llm, use_rerank=False)
    )
    assert not res.refused and res.citation_ok and res.cited == [1]
    assert res.citations[0]["index"] == 1 and res.citations[0]["source"] == "fastapi"
    assert "snippet" in res.citations[0] and res.attempts == 1
    assert len(res.blocks) == 1 and not res.blocks[0].expanded


def test_answer_question_passes_source_to_search(monkeypatch):
    hit = _hit("c1", None, "response_model 用来做响应过滤与校验。", source="fastapi")
    seen = {}

    def fake_search(conn, qvec, **kw):
        seen.update(kw)
        return [hit]

    monkeypatch.setattr(rag, "search", fake_search)
    llm = FakeLLM(["response_model 用于过滤输出并校验字段 [1]。"])
    res = asyncio.run(
        answer_question(
            "response_model 做什么", conn=None, embedder=FakeEmbedder(), llm=llm,
            use_rerank=False, source="fastapi",
        )
    )
    assert seen.get("source") == "fastapi"
    assert seen.get("top_k") == 8 and seen.get("min_score") == 0.70
    assert not res.refused and res.citation_ok
    assert res.citations[0]["source"] == "fastapi" and res.attempts == 1


def test_generate_repairs_missing_citation():
    block = ContextBlock(1, _hit("c1", None, "正文"), "正文", False)
    llm = FakeLLM(["没有引用。", "补上引用 [1]。"])
    answer, report, attempts = asyncio.run(generate_with_citation_check(llm, "q", [block]))
    assert attempts == 2 and report.ok and "[1]" in answer and len(llm.calls) == 2
    second = llm.calls[1]
    assert second[-2]["role"] == "assistant" and second[-2]["content"] == "没有引用。"
    assert "引用检查" in second[-1]["content"]


def test_generate_refusal_needs_no_citation():
    block = ContextBlock(1, _hit("c1", None, "正文"), "正文", False)
    llm = FakeLLM([REFUSAL_TEXT])
    answer, report, attempts = asyncio.run(generate_with_citation_check(llm, "q", [block]))
    assert answer == REFUSAL_TEXT and attempts == 1 and report.ok and not report.has_citation


def test_llm_rerank_reorders_and_falls_back_on_bad_json():
    h1, h2 = _hit("c1", None, "甲"), _hit("c2", None, "乙")
    llm = FakeLLM(['{"ranking": [{"id": 2, "score": 9}, {"id": 1, "score": 3}]}'])
    ordered, fallback = asyncio.run(llm_rerank("问题", [h1, h2], llm))
    assert [h.chunk_id for h in ordered] == ["c2", "c1"] and not fallback

    broken = FakeLLM(["不是 JSON", "还不是 JSON"])
    ordered, fallback = asyncio.run(llm_rerank("问题", [h1, h2], broken))
    assert [h.chunk_id for h in ordered] == ["c1", "c2"] and fallback and len(broken.calls) == 2
