"""D11 评测集自检：结构校验 + 标准答案证据回查语料库。

用法：
  .venv\\Scripts\\python.exe -X utf8 -m scripts.eval_check
退出码：0 = 全部通过；1 = 有校验错误（逐条打印）。

为什么要查「证据」：评测集最容易自欺的地方，是标准答案其实是凭印象写的、语料里根本没有。
这里要求每道可答题的 evidence.quote 必须在对应 chunk 的原文里逐字找到（空白归一化后比较），
拒答题的 absence_keywords 必须在语料里一次都不出现。题库进 CI，改坏了 pytest 会红。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
EVAL_PATH = ROOT / "evals" / "qa_set.json"
DB_PATH = Path(os.environ.get("KB_DB_PATH") or (ROOT / "data" / "kb.sqlite3"))

EXPECTED_TOTAL = 20
SOURCES = {"fastapi", "progit", "python"}
EXPECTED_VALUES = {"answer", "refuse"}
DIFFICULTIES = {"easy", "medium", "hard", "refusal"}
CATEGORIES = {"how_to", "single_fact", "comparison", "concept", "command", "refusal"}
REFUSE_KINDS = {"out_of_domain", "not_in_corpus", "corpus_gap", "source_mismatch"}
REQUIRED_KEYS = [
    "id", "question", "source", "expected", "refuse_kind", "category",
    "difficulty", "tags", "gold_answer", "key_points", "evidence", "origin", "notes",
]


def normalize(text: str) -> str:
    return " ".join(text.split())


def load_eval_set(path: str | Path | None = None) -> list[dict[str, Any]]:
    with open(path or EVAL_PATH, encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list):
        raise ValueError("qa_set.json 顶层必须是数组")
    return data


def validate_structure(items: list[dict[str, Any]], *, check_total: bool = True) -> list[str]:
    errors: list[str] = []
    if check_total and len(items) != EXPECTED_TOTAL:
        errors.append(f"总题数应为 {EXPECTED_TOTAL}，实际 {len(items)}")
    seen: Counter[str] = Counter()
    for idx, item in enumerate(items):
        eid = item.get("id", f"#{idx}")
        for key in REQUIRED_KEYS:
            if key not in item:
                errors.append(f"{eid}: 缺字段 {key}")
        if not re.fullmatch(r"E\d{2}", str(eid)):
            errors.append(f"{eid}: id 必须形如 E01")
        seen[eid] += 1
        if not str(item.get("question", "")).strip():
            errors.append(f"{eid}: question 为空")
        source = item.get("source")
        if source is not None and source not in SOURCES:
            errors.append(f"{eid}: source 只能是 null/{'/'.join(sorted(SOURCES))}，实际 {source!r}")
        expected = item.get("expected")
        if expected not in EXPECTED_VALUES:
            errors.append(f"{eid}: expected 只能是 answer/refuse，实际 {expected!r}")
            continue
        if not isinstance(item.get("tags"), list) or not all(isinstance(t, str) for t in item["tags"]):
            errors.append(f"{eid}: tags 必须是字符串数组")
        if not str(item.get("origin", "")).strip():
            errors.append(f"{eid}: origin 为空（写清是 D9 继承还是新题）")
        evidence = item.get("evidence")
        if not isinstance(evidence, list):
            errors.append(f"{eid}: evidence 必须是数组")
            evidence = []
        if expected == "answer":
            if item.get("category") not in CATEGORIES - {"refusal"}:
                errors.append(f"{eid}: 可答题 category 非法：{item.get('category')!r}")
            if item.get("difficulty") not in DIFFICULTIES - {"refusal"}:
                errors.append(f"{eid}: 可答题 difficulty 非法：{item.get('difficulty')!r}")
            if item.get("refuse_kind") is not None:
                errors.append(f"{eid}: 可答题 refuse_kind 必须为 null")
            if not str(item.get("gold_answer") or "").strip():
                errors.append(f"{eid}: 可答题缺 gold_answer")
            if not item.get("key_points"):
                errors.append(f"{eid}: 可答题至少要有 1 条 key_points")
            if not evidence:
                errors.append(f"{eid}: 可答题至少要有一条 evidence（原句证据）")
            for ev in evidence:
                if not isinstance(ev, dict) or not ev.get("chunk_id") or not str(ev.get("quote", "")).strip():
                    errors.append(f"{eid}: evidence 每项必须有 chunk_id 和非空 quote：{ev!r}")
        else:
            if item.get("category") != "refusal" or item.get("difficulty") != "refusal":
                errors.append(f"{eid}: 拒答题 category/difficulty 必须都是 refusal")
            if item.get("refuse_kind") not in REFUSE_KINDS:
                errors.append(f"{eid}: 拒答题 refuse_kind 非法：{item.get('refuse_kind')!r}")
            if item.get("gold_answer") is not None:
                errors.append(f"{eid}: 拒答题 gold_answer 必须为 null")
            if item.get("key_points"):
                errors.append(f"{eid}: 拒答题不需要 key_points")
            if evidence:
                errors.append(f"{eid}: 拒答题不应有 evidence")
            # 护栏（D13 新增）：语料缺口不能只靠「关键词搜不到」判定（E18 踩过坑）
            if item.get("refuse_kind") == "corpus_gap":
                confirmed = str(item.get("gap_confirmed_by") or "").strip()
                if not confirmed:
                    errors.append(
                        f"{eid}: corpus_gap 必须填 gap_confirmed_by（写清做过哪些语义确认，如查过哪些目录章节/同义说法），不能只靠 absence_keywords"
                    )
    for eid, n in seen.items():
        if n > 1:
            errors.append(f"{eid}: id 重复 {n} 次")
    return errors


def grounding_report(items: Iterable[dict[str, Any]], db_path: str | Path | None = None) -> tuple[list[str], int]:
    """逐条回查证据。返回 (errors, 已回查的 evidence 条数)。"""
    errors: list[str] = []
    checked = 0
    path = Path(db_path or DB_PATH)
    if not path.exists():
        return [f"找不到向量库 {path}（先跑 scripts.build_index）"], 0
    conn = sqlite3.connect(str(path))
    try:
        for item in items:
            eid = item.get("id", "?")
            if item.get("expected") != "answer":
                scope = item.get("absence_scope") or item.get("source")
                for kw in item.get("absence_keywords") or []:
                    if scope:
                        row = conn.execute(
                            "select count(*) from chunks where source=? and text like ?",
                            (scope, f"%{kw}%"),
                        ).fetchone()
                        where = scope
                    else:
                        row = conn.execute("select count(*) from chunks where text like ?", (f"%{kw}%",)).fetchone()
                        where = "全部语料"
                    if row[0] != 0:
                        errors.append(f"{eid}: absence_keywords {kw!r} 在 {where} 里出现了 {row[0]} 次，不是缺口")
                continue
            for ev in item.get("evidence", []):
                checked += 1
                cid = ev.get("chunk_id", "")
                quote = str(ev.get("quote", ""))
                row = conn.execute("select source, text from chunks where chunk_id=?", (cid,)).fetchone()
                if row is None:
                    errors.append(f"{eid}: chunk {cid} 不存在于 {path.name}")
                    continue
                source, text = row
                if item.get("source") and source != item["source"]:
                    errors.append(f"{eid}: chunk {cid} 属于 {source}，与题目限定 source={item['source']} 不符")
                if normalize(quote) not in normalize(text):
                    errors.append(f"{eid}: 引文在 {cid} 里找不到：{quote!r}")
    finally:
        conn.close()
    return errors, checked


def summarize(items: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "total": len(items),
        "by_expected": dict(Counter(i["expected"] for i in items)),
        "by_source": dict(Counter(
            i["evidence"][0]["chunk_id"].split("#")[0]
            for i in items
            if i["expected"] == "answer" and i.get("evidence")
        )),
        "by_difficulty": dict(Counter(i["difficulty"] for i in items)),
        "by_category": dict(Counter(i["category"] for i in items)),
        "by_refuse_kind": dict(Counter(i["refuse_kind"] for i in items if i["expected"] == "refuse")),
        "by_origin": dict(Counter("D9 继承" if str(i["origin"]).startswith("D9") else "新题" for i in items)),
        "by_tag": dict(Counter(t for i in items for t in i["tags"] if not t.startswith("D9#"))),
    }


def print_report(items: list[dict[str, Any]], stats: dict[str, Any], checked: int) -> None:
    print(f"评测集：{len(items)} 题 | 可答 {stats['by_expected'].get('answer', 0)} | 拒答 {stats['by_expected'].get('refuse', 0)} | 已回查证据 {checked} 条")
    print("可答题来源：", stats["by_source"])
    print("难度分布：  ", stats["by_difficulty"])
    print("类别分布：  ", stats["by_category"])
    print("拒答类型：  ", stats["by_refuse_kind"])
    print("来源：      ", stats["by_origin"])
    print("标签：      ", stats["by_tag"])
    print("\n题号 | 预期 | 来源 | 难度 | 题目")
    for item in items:
        print(f"{item['id']} | {item['expected']} | {item['source'] or 'all'} | {item['difficulty']} | {item['question']}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="校验 D11 评测集")
    parser.add_argument("path", nargs="?", default=None, help="qa_set.json 路径（默认 evals/qa_set.json）")
    parser.add_argument("--db", default=None, help="向量库路径（默认 KB_DB_PATH 或 data/kb.sqlite3）")
    args = parser.parse_args(argv)
    try:
        items = load_eval_set(args.path)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"读取失败：{exc}")
        return 1
    errors = validate_structure(items)
    g_errors, checked = grounding_report(items, args.db)
    errors += g_errors
    stats = summarize(items)
    print_report(items, stats, checked)
    print()
    if errors:
        print(f"FAIL：{len(errors)} 个问题")
        for err in errors:
            print("  -", err)
        return 1
    print(f"OK：结构检查通过，{checked} 条证据全部能在语料库原文里逐字找到。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
