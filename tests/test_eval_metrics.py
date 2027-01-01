"""D12 指标公式的单元测试（不联网）。"""
import pytest

from app.eval_metrics import (
    context_precision_score,
    context_recall_score,
    evidence_hit_ratio,
    faithfulness_score,
    parent_of,
    render_for_judge,
)


def test_faithfulness_score_basic_and_empty():
    assert faithfulness_score([True, True, False, True]) == pytest.approx(0.75)
    assert faithfulness_score([]) is None


def test_context_precision_rewards_front_relevant():
    assert context_precision_score([True, False]) == pytest.approx(1.0)
    assert context_precision_score([False, True]) == pytest.approx(0.5)
    assert context_precision_score([True, True, False]) == pytest.approx(1.0)
    assert context_precision_score([False, False]) == 0.0
    assert context_precision_score([]) == 0.0


def test_context_precision_middle_value():
    got = context_precision_score([True, False, True])
    assert got == pytest.approx((1 + 2 / 3) / 2)
    assert context_precision_score([True, True, False]) > context_precision_score([False, True, True])


def test_context_recall_and_evidence_hit():
    assert context_recall_score([True, False, True, True]) == pytest.approx(0.75)
    assert context_recall_score([]) is None
    assert parent_of("fastapi#p00111c001") == "fastapi#p00111"
    ev = ["fastapi#p00111c001", "python#p00036c001"]
    assert evidence_hit_ratio(ev, {"fastapi#p00111"}) == pytest.approx(0.5)
    assert evidence_hit_ratio(ev, {"fastapi#p00111c001", "python#p00036"}) == pytest.approx(1.0)
    assert evidence_hit_ratio([], set()) is None


def test_render_for_judge_numbers_and_truncates():
    out = render_for_judge(["abc", "x" * 2000])
    assert out.startswith("[1] abc\n\n[2] ")
    assert "…（截断）" in out


import asyncio
from types import SimpleNamespace

import app.eval_metrics as em
from scripts.eval_run import summarize


def _patch_structured(monkeypatch, value):
    async def fake(*args, **kwargs):
        return SimpleNamespace(value=value, attempts=1)
    monkeypatch.setattr(em, "structured_call", fake)


def test_judge_faithfulness_parses_and_computes(monkeypatch):
    out = em._FaithfulnessOut(claims=[
        em._ClaimVerdict(claim="a", supported=True),
        em._ClaimVerdict(claim="b", supported=False),
    ])
    _patch_structured(monkeypatch, out)
    score, detail = asyncio.run(em.judge_faithfulness(None, "q", "a [1]", ["ctx"]))
    assert score == 0.5
    assert detail["n_claims"] == 2 and detail["unsupported"] == ["b"]


def test_judge_context_precision_fills_missing_index(monkeypatch):
    out = em._ContextPrecisionOut(items=[em._BlockRel(index=1, relevant=True)])
    _patch_structured(monkeypatch, out)
    score, detail = asyncio.run(em.judge_context_precision(None, "q", ["c1", "c2"]))
    # 模型漏报第 2 块 → 视为不相关 → rels=[True, False] → score=1.0
    assert detail["relevances"] == [True, False]
    assert score == 1.0


def test_summarize_counts_denominators():
    rows = [
        {
            "id": "E01", "expected": "answer", "refused": False, "citation_ok": True, "elapsed_ms": 100,
            "metrics": {"faithfulness": 1.0, "answer_relevancy": 0.8, "context_precision": 1.0, "context_recall": 0.5},
            "details": {"context_precision": {"relevant_ratio": 0.5}},
            "evidence_recall_ctx": 1.0, "evidence_recall_hits": 1.0, "behavior_ok": True, "judge_errors": [],
        },
        {
            # 可答题被模型拒答：faithfulness/relevancy 为 None，不进分母，但 context 指标仍评
            "id": "E02", "expected": "answer", "refused": True, "citation_ok": True, "elapsed_ms": 100,
            "metrics": {"faithfulness": None, "answer_relevancy": None, "context_precision": 0.0, "context_recall": 0.0},
            "details": {"context_precision": {"relevant_ratio": 0.0}},
            "evidence_recall_ctx": 0.0, "evidence_recall_hits": 0.0, "behavior_ok": False, "judge_errors": [],
        },
        {
            "id": "E16", "expected": "refuse", "refused": True, "citation_ok": True, "elapsed_ms": 100,
            "metrics": {"faithfulness": None, "answer_relevancy": None, "context_precision": None, "context_recall": None},
            "details": {}, "evidence_recall_ctx": None, "evidence_recall_hits": None, "behavior_ok": True, "judge_errors": [],
        },
    ]
    s = summarize(rows)
    assert s["metrics"]["faithfulness"] == {"mean": 1.0, "n": 1, "min": 1.0, "max": 1.0}
    assert s["metrics"]["context_recall"] == {"mean": 0.25, "n": 2, "min": 0.0, "max": 0.5}
    assert s["behavior"]["answer_answered"] == 1 and s["behavior"]["answer_refused"] == 1
    assert s["behavior"]["refuse_correct"] == 1
