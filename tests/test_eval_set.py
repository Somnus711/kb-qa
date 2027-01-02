"""D11 评测集守卫：题库结构不被改坏，标准答案的证据必须真的在语料库里。"""
from pathlib import Path

import pytest

from scripts.eval_check import DB_PATH, load_eval_set, grounding_report, summarize, validate_structure


def test_eval_set_structure():
    items = load_eval_set()
    assert validate_structure(items) == []
    stats = summarize(items)
    assert stats["total"] == 20
    # D13：E18 由「语料缺口」修订为可答题（python.md 7.2/8.8 确有 with 用法）
    assert stats["by_expected"] == {"answer": 16, "refuse": 4}
    assert stats["by_source"] == {"fastapi": 5, "progit": 6, "python": 5}


def test_eval_set_evidence_is_grounded_in_corpus():
    if not Path(DB_PATH).exists():
        pytest.skip("data/kb.sqlite3 未建库（先跑 scripts.build_index）")
    items = load_eval_set()
    errors, checked = grounding_report(items)
    assert errors == []
    assert checked >= 40


def test_corpus_gap_requires_semantic_confirmation():
    # 护栏：corpus_gap 不能只靠关键词搜不到就下结论
    fake = [{
        "id": "E99", "question": "q", "source": None, "expected": "refuse",
        "refuse_kind": "corpus_gap", "category": "refusal", "difficulty": "refusal",
        "tags": [], "gold_answer": None, "key_points": [], "evidence": [],
        "origin": "test", "notes": "test", "absence_keywords": ["不存在词"],
    }]
    errors = validate_structure(fake, check_total=False)
    assert any("gap_confirmed_by" in e for e in errors)
    fake[0]["gap_confirmed_by"] = "人工查过目录与全文检索，确认无相关章节（示例）"
    assert validate_structure(fake, check_total=False) == []
