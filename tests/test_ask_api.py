"""POST /ask 接口测试：用假的 RAG 结果验证路由、校验、状态码和字段透传。"""

from fastapi.testclient import TestClient

from app import main
from app.llm import LLMCallError
from app.rag import RAGResult


class FakeClient:
    model = "fake-model"


def _result(**overrides) -> RAGResult:
    base = dict(
        question="response_model 做什么",
        answer="response_model 用于过滤和校验输出 [1]。",
        citations=[
            {
                "index": 1,
                "source": "fastapi",
                "section": "响应模型",
                "snippet": "response_model 用于过滤和校验输出",
                "score": 0.75,
                "chunk_id": "c1",
                "parent_id": "p1",
            }
        ],
        blocks=[],
        hits=[],
        used_hits=[],
        refused=False,
        refusal_reason=None,
        citation_ok=True,
        cited=[1],
        unknown_citations=[],
        rerank_fallback=False,
        attempts=1,
        elapsed_ms=12.5,
        stage_ms={"retrieve": 1.0, "rerank": 2.0, "context": 0.5, "generate": 9.0},
    )
    base.update(overrides)
    return RAGResult(**base)


def _client(monkeypatch) -> TestClient:
    monkeypatch.setattr(main, "_resolve_client", lambda provider, model: FakeClient())
    monkeypatch.setattr(main, "get_rag_conn", lambda: object())
    monkeypatch.setattr(main, "get_embedder", lambda: object())
    return TestClient(main.app)


def test_ask_returns_answer_and_citations(monkeypatch):
    seen = {}

    async def fake_answer(question, **kwargs):
        seen.update(kwargs)
        seen["question"] = question
        return _result(question=question)

    monkeypatch.setattr(main, "answer_question", fake_answer)
    client = _client(monkeypatch)
    resp = client.post("/ask", json={"question": "response_model 做什么", "top_k": 6, "source": "fastapi"})

    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"].startswith("response_model")
    assert body["model"] == "fake-model"
    assert body["refused"] is False and body["citation_ok"] is True
    assert body["citations"][0]["source"] == "fastapi"
    assert body["citations"][0]["index"] == 1
    assert body["stage_ms"]["generate"] == 9.0
    assert seen["question"] == "response_model 做什么"
    assert seen["top_k"] == 6 and seen["source"] == "fastapi"


def test_ask_returns_refusal(monkeypatch):
    async def fake_answer(question, **kwargs):
        return _result(
            question=question, answer="资料中没有找到相关内容", citations=[],
            refused=True, refusal_reason="no_retrieval_hit", cited=[], attempts=0,
        )

    monkeypatch.setattr(main, "answer_question", fake_answer)
    client = _client(monkeypatch)
    resp = client.post("/ask", json={"question": "今天天气怎么样"})

    assert resp.status_code == 200
    body = resp.json()
    assert body["refused"] is True and body["refusal_reason"] == "no_retrieval_hit"
    assert body["citations"] == [] and body["attempts"] == 0


def test_ask_validates_request(monkeypatch):
    _client(monkeypatch)
    client = TestClient(main.app)
    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert client.post("/ask", json={"question": "hi", "top_k": 0}).status_code == 422
    assert client.post("/ask", json={"question": "hi", "top_k": 99}).status_code == 422


def test_ask_missing_db_returns_503(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "_rag_conn", None)
    monkeypatch.setattr(main, "_embedder", None)
    monkeypatch.setenv("KB_DB_PATH", str(tmp_path / "nope.sqlite3"))
    monkeypatch.setattr(main, "_resolve_client", lambda provider, model: FakeClient())
    client = TestClient(main.app)
    resp = client.post("/ask", json={"question": "hi"})
    assert resp.status_code == 503
    assert "向量库不存在" in resp.json()["detail"]


def test_ask_upstream_error_returns_status(monkeypatch):
    async def fake_answer(question, **kwargs):
        raise LLMCallError("上游 429: 限流", status=429)

    monkeypatch.setattr(main, "answer_question", fake_answer)
    client = _client(monkeypatch)
    resp = client.post("/ask", json={"question": "hi"})
    assert resp.status_code == 429
    assert "429" in resp.json()["detail"]


def test_ask_upstream_connection_error_returns_502(monkeypatch):
    async def fake_answer(question, **kwargs):
        raise LLMCallError("连接失败: timeout")

    monkeypatch.setattr(main, "answer_question", fake_answer)
    client = _client(monkeypatch)
    resp = client.post("/ask", json={"question": "hi"})
    assert resp.status_code == 502
