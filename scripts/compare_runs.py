"""D13 · 两次评测结果的前后对比（修复前后同批题对照表）。

用法：
  .venv\Scripts\python.exe -X utf8 -m scripts.compare_runs v2_base v2_hybrid
输出一张 Markdown 表 + 哪些题「变好了 / 变差了」的清单，方便直接贴进报告。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def _load_rows(tag: str) -> dict[str, dict]:
    p = Path(f"data/eval_results_{tag}.jsonl")
    rows: dict[str, dict] = {}
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                rows[r["id"]] = r  # 后写的覆盖先写的（补跑修正）
    return rows


def _mean(vals: list[float]) -> str:
    vals = [v for v in vals if v is not None]
    return f"{sum(vals) / len(vals):.3f} (N={len(vals)})" if vals else "- (N=0)"


def compare(tag_a: str, tag_b: str) -> str:
    a, b = _load_rows(tag_a), _load_rows(tag_b)
    ids = sorted(set(a) | set(b))
    lines = [
        f"| 指标 | {tag_a} | {tag_b} |",
        "|---|---|---|",
    ]
    for label, key, get in [
        ("faithfulness", "faithfulness", lambda r: r["metrics"]["faithfulness"]),
        ("answer_relevancy", "answer_relevancy", lambda r: r["metrics"]["answer_relevancy"]),
        ("context_precision", "context_precision", lambda r: r["metrics"]["context_precision"]),
        ("context_recall", "context_recall", lambda r: r["metrics"]["context_recall"]),
    ]:
        lines.append(f"| {label} | {_mean([get(r) for r in a.values() if 'error' not in r])} | {_mean([get(r) for r in b.values() if 'error' not in r])} |")

    def beh(d: dict, exp: str, cond) -> str:
        sub = [r for r in d.values() if r.get("expected") == exp and "error" not in r]
        ok = sum(1 for r in sub if cond(r))
        return f"{ok}/{len(sub)}"

    lines.append(f"| 应答题答出 | {beh(a, 'answer', lambda r: not r['refused'] and r['citation_ok'])} | {beh(b, 'answer', lambda r: not r['refused'] and r['citation_ok'])} |")
    lines.append(f"| 正确拒答 | {beh(a, 'refuse', lambda r: r['refused'])} | {beh(b, 'refuse', lambda r: r['refused'])} |")
    for label, key in [("gold 证据块进上下文(确定性)", "evidence_recall_ctx")]:
        va = [r.get(key) for r in a.values() if r.get("expected") == "answer" and r.get(key) is not None]
        vb = [r.get(key) for r in b.values() if r.get("expected") == "answer" and r.get(key) is not None]
        lines.append(f"| {label} | {sum(va)/len(va):.3f} | {sum(vb)/len(vb):.3f} |")
    ea = [r.get("elapsed_ms") for r in a.values() if "error" not in r and r.get("elapsed_ms") is not None]
    eb = [r.get("elapsed_ms") for r in b.values() if "error" not in r and r.get("elapsed_ms") is not None]
    lines.append(f"| 平均耗时 ms | {round(sum(ea)/len(ea)) if ea else '-'} | {round(sum(eb)/len(eb)) if eb else '-'} |")

    better, worse = [], []
    for i in ids:
        ra, rb = a.get(i), b.get(i)
        if not ra or not rb or "error" in ra or "error" in rb:
            continue
        good_a = (not ra["refused"] and ra["citation_ok"]) if ra["expected"] == "answer" else ra["refused"]
        good_b = (not rb["refused"] and rb["citation_ok"]) if rb["expected"] == "answer" else rb["refused"]
        if not good_a and good_b:
            better.append(i)
        elif good_a and not good_b:
            worse.append(i)
    lines.append(f"\n行为变好：{', '.join(better) or '无'}")
    lines.append(f"行为变差：{', '.join(worse) or '无'}")
    errs_b = [i for i, r in b.items() if "error" in r]
    lines.append(f"{tag_b} 报错题：{', '.join(errs_b) or '无'}")
    return "\n".join(lines)


if __name__ == "__main__":
    argv = sys.argv[1:]
    if len(argv) < 2:
        print("用法: python -m scripts.compare_runs <tag_a> <tag_b>")
        sys.exit(2)
    print(compare(argv[0], argv[1]))
