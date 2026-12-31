"""D11 评测集守卫：题库结构不被改坏，标准答案的证据必须真的在语料库里。"""
from pathlib import Path

import pytest

from scripts.eval_check import DB_PATH, load_eval_set, grounding_report, summarize, validate_structure


def test_eval_set_structure():
    items = load_eval_set()
    assert validate_structure(items) == []
    stats = summarize(items)
    assert stats["total"] == 20
    assert stats["by_expected"] == {"answer": 15, "refuse": 5}
    assert stats["by_source"] == {"fastapi": 5, "progit": 6, "python": 4}


def test_eval_set_evidence_is_grounded_in_corpus():
    if not Path(DB_PATH).exists():
        pytest.skip("data/kb.sqlite3 未建库（先跑 scripts.build_index）")
    items = load_eval_set()
    errors, checked = grounding_report(items)
    assert errors == []
    assert checked >= 30
