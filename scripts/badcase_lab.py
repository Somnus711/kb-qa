"""D9 实验：对运行中的 /ask 接口跑 10 条手工 bad case 探针。

用法（先启动服务：uvicorn app.main:app --host 127.0.0.1 --port 8000）:
    .venv\\Scripts\\python.exe -X utf8 -m scripts.badcase_lab
    .venv\\Scripts\\python.exe -X utf8 -m scripts.badcase_lab http://127.0.0.1:8000

每条输出：预期（该答/该拒）、实际（refused / reason / 引用数 / 耗时）、答案首段，
完整响应存到 data/bad_cases.json 供逐条归因。
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "bad_cases.json"

# (问题, 预期: answer/refuse, 想看什么)
CASES: list[tuple[str, str, str]] = [
    ("FastAPI 怎么把返回的敏感字段藏起来？", "answer", "换词问 response_model 过滤私有数据"),
    ("git rebase --onto 的三个参数分别是什么？", "answer", "细节命令参数"),
    ("Python 的列表推导式和生成器表达式有什么区别？", "answer", "跨节概念对比"),
    ("FastAPI 里怎么用 Query 给查询参数加长度限制？", "answer", "参数校验细节"),
    ("Pro Git 这本书是谁写的？", "answer", "书本身的信息，可能被阈值挡"),
    ("git 怎么修改最近一次提交的说明？", "answer", "git commit --amend"),
    ("git merge 和 git rebase 有什么区别？", "answer", "经典对比题"),
    ("Python 里 with 语句怎么用？", "answer", "上下文管理器"),
    ("怎么用 FastAPI 部署到 Kubernetes？", "refuse", "资料外：K8s 部署"),
    ("红烧肉怎么做？", "refuse", "明显无关"),
]


def _one_line(text: str, n: int = 110) -> str:
    s = " ".join((text or "").split())
    return s[:n] + ("…" if len(s) > n else "")


async def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    base = (sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000").rstrip("/")
    records = []
    async with httpx.AsyncClient(base_url=base, timeout=180.0) as client:
        for i, (q, expect, why) in enumerate(CASES, 1):
            try:
                resp = await client.post("/ask", json={"question": q})
            except httpx.HTTPError as exc:
                print(f"[{i:02d}] 请求失败：{exc}")
                continue
            if resp.status_code != 200:
                print(f"[{i:02d}] HTTP {resp.status_code}: {resp.text[:200]}")
                records.append({"q": q, "expect": expect, "why": why, "status": resp.status_code, "body": resp.text[:500]})
                continue
            b = resp.json()
            records.append({"q": q, "expect": expect, "why": why, "status": 200, "body": b})
            actual = "refuse" if b["refused"] else "answer"
            verdict = "OK" if actual == expect else "MISMATCH"
            cits = b.get("citations") or []
            secs = "; ".join(f"{c['source']}:{c['section'][:28]}" for c in cits[:3])
            print(f"\n[{i:02d}] {q}")
            print(f"  预期={expect}（{why}） 实际={actual} [{verdict}] refused={b['refused']} reason={b['refusal_reason']} citations={len(cits)} attempts={b['attempts']} citation_ok={b['citation_ok']} {b['elapsed_ms']:.0f}ms")
            if secs:
                print(f"  引用：{secs}")
            print(f"  答：{_one_line(b['answer'])}")
    OUT.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已写入 {OUT}（{len(records)} 条）")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
