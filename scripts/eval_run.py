"""D12 · 用评测集跑 RAG 基线并计算四个 RAGAS 指标（LLM 判官）。

用法（在仓库根目录）：
  .venv\Scripts\python.exe -X utf8 -m scripts.eval_run --tag baseline
  # 只跑前 2 题试跑：
  .venv\Scripts\python.exe -X utf8 -m scripts.eval_run --tag smoke --limit 2
  # D13 调参对比（同一批题，不同参数，结果分开落盘）：
  .venv\Scripts\python.exe -X utf8 -m scripts.eval_run --tag low_threshold --min-score 0.60

输出：
  data/eval_results_<tag>.jsonl   每题一行：系统输出 + 中间块 + 四项指标与明细（可断点续跑）
  data/eval_summary_<tag>.json    汇总：四个指标的均值与样本数 N、行为符合率、耗时与分母说明
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path
from typing import Any

from app.embedding_backend import create_embedder
from app.eval_metrics import (
    evidence_hit_ratio,
    judge_answer_relevancy,
    judge_context_precision,
    judge_context_recall,
    judge_faithfulness,
)
from app.main import get_client
from app.rag import answer_question
from app.vectorstore import connect
from scripts.eval_check import DB_PATH, EVAL_PATH, load_eval_set

METRIC_NAMES = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")


def _present_ids(res: Any) -> set[str]:
    ids: set[str] = set()
    for b in res.blocks:
        ids.add(b.hit.chunk_id)
        if b.hit.parent_id:
            ids.add(b.hit.parent_id)
    return ids


def _hit_ids(res: Any) -> set[str]:
    ids: set[str] = set()
    for h in res.hits:
        ids.add(h.chunk_id)
        if h.parent_id:
            ids.add(h.parent_id)
    return ids


async def evaluate_one(
    item: dict[str, Any], *, conn: Any, embedder: Any, llm: Any, args: argparse.Namespace, sem: asyncio.Semaphore
) -> dict[str, Any]:
    async with sem:
        t0 = time.perf_counter()
        min_score = None if args.min_score is not None and args.min_score < 0 else (args.min_score if args.min_score is not None else 0.70)
        res = None
        last_exc: Exception | None = None
        # 整题重试：上游偶发断连不应该把这道题静默踢出分母（D12 实测 E11 就是这么丢的）
        for attempt in range(args.retries + 1):
            try:
                res = await answer_question(
                    item["question"],
                    conn=conn,
                    embedder=embedder,
                    llm=llm,
                    top_k=args.top_k or 8,
                    min_score=min_score,
                    source=item.get("source"),
                    use_rerank=not args.no_rerank,
                    retrieval=args.retrieval,
                )
                break
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt < args.retries:
                    print(f"  [{item['id']}] retry {attempt + 1}/{args.retries}: {type(exc).__name__}", flush=True)
                    await asyncio.sleep(1.5 * (attempt + 1))
        if res is None:
            return {"id": item["id"], "error": f"{type(last_exc).__name__}: {last_exc}"}

        contexts = [b.text for b in res.blocks]
        metrics: dict[str, float | None] = {k: None for k in METRIC_NAMES}
        details: dict[str, Any] = {}
        errors: list[str] = []

        async def run_metric(key: str, coro: Any) -> None:
            try:
                val, detail = await coro
                metrics[key] = val
                details[key] = detail
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{key}: {type(exc).__name__}: {exc}")

        if not res.refused and contexts:
            await run_metric("faithfulness", judge_faithfulness(llm, item["question"], res.answer, contexts))
            await run_metric("answer_relevancy", judge_answer_relevancy(llm, item["question"], res.answer))

        # context precision / recall 针对有标准答案的可答题；即使模型拒答，只要上下文非空也评，方便归因到检索层
        if item["expected"] == "answer" and item.get("gold_answer") and contexts:
            await run_metric("context_precision", judge_context_precision(llm, item["question"], contexts))
            await run_metric("context_recall", judge_context_recall(llm, item["question"], item["gold_answer"], contexts))

        ev_ids = [ev["chunk_id"] for ev in item.get("evidence", [])]
        behavior_ok = (item["expected"] == "answer" and not res.refused and res.citation_ok) or (
            item["expected"] == "refuse" and res.refused
        )
        return {
            "id": item["id"],
            "question": item["question"],
            "expected": item["expected"],
            "category": item["category"],
            "difficulty": item["difficulty"],
            "answer": res.answer,
            "refused": res.refused,
            "refusal_reason": res.refusal_reason,
            "citation_ok": res.citation_ok,
            "attempts": res.attempts,
            "rerank_fallback": res.rerank_fallback,
            "n_hits": len(res.hits),
            "n_blocks": len(res.blocks),
            "block_chars": sum(len(t) for t in contexts),
            "block_ids": [b.hit.chunk_id for b in res.blocks],
            "block_parents": [b.hit.parent_id for b in res.blocks],
            "citations": res.citations,
            "stage_ms": res.stage_ms,
            "elapsed_ms": res.elapsed_ms,
            "wall_ms": round((time.perf_counter() - t0) * 1000, 1),
            "metrics": metrics,
            "details": details,
            "judge_errors": errors,
            "evidence_recall_ctx": evidence_hit_ratio(ev_ids, _present_ids(res)),
            "evidence_recall_hits": evidence_hit_ratio(ev_ids, _hit_ids(res)),
            "behavior_ok": behavior_ok,
            "params": {
                "retrieval": args.retrieval,
                "top_k": args.top_k or 8,
                "min_score": (None if args.retrieval == "hybrid" else min_score),
                "use_rerank": not args.no_rerank,
            },
        }


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    valid = [r for r in rows if "error" not in r]
    out: dict[str, Any] = {
        "n_total": len(rows),
        "n_done": len(valid),
        "n_error": len(rows) - len(valid),
        # 失败题单列：它们会静默缩小每个指标的分母（D12 实测踩过）
        "error_ids": [r.get("id", "?") for r in rows if "error" in r],
    }
    metric_summary: dict[str, Any] = {}
    for name in METRIC_NAMES:
        vals = [r["metrics"][name] for r in valid if r["metrics"].get(name) is not None]
        metric_summary[name] = {
            "mean": round(sum(vals) / len(vals), 4) if vals else None,
            "n": len(vals),
            "min": round(min(vals), 4) if vals else None,
            "max": round(max(vals), 4) if vals else None,
        }
    out["metrics"] = metric_summary
    ans_expected = [r for r in valid if r["expected"] == "answer"]
    ref_expected = [r for r in valid if r["expected"] == "refuse"]
    ans_answered = [r for r in ans_expected if not r["refused"]]
    out["behavior"] = {
        "answer_expected": len(ans_expected),
        "answer_answered": len(ans_answered),
        "answer_refused": len(ans_expected) - len(ans_answered),
        "answer_with_citation_ok": sum(1 for r in ans_answered if r["citation_ok"]),
        "refuse_expected": len(ref_expected),
        "refuse_correct": sum(1 for r in ref_expected if r["refused"]),
        "refuse_wrong_answered": [r["id"] for r in ref_expected if not r["refused"]],
    }
    ev_ctx = [r["evidence_recall_ctx"] for r in ans_expected if r["evidence_recall_ctx"] is not None]
    ev_topk = [r["evidence_recall_hits"] for r in ans_expected if r["evidence_recall_hits"] is not None]
    rr = [r["details"]["context_precision"]["relevant_ratio"] for r in valid if "context_precision" in r.get("details", {}) and "relevant_ratio" in r["details"]["context_precision"]]
    out["diagnostics"] = {
        "evidence_recall_ctx_mean": round(sum(ev_ctx) / len(ev_ctx), 4) if ev_ctx else None,
        "evidence_recall_topk_mean": round(sum(ev_topk) / len(ev_topk), 4) if ev_topk else None,
        "context_relevant_ratio_mean": round(sum(rr) / len(rr), 4) if rr else None,
        "mean_elapsed_ms": round(sum(r["elapsed_ms"] for r in valid) / len(valid), 1) if valid else None,
        "total_judge_errors": sum(len(r.get("judge_errors", [])) for r in valid),
    }
    return out


async def main() -> int:
    p = argparse.ArgumentParser(description="跑评测集并计算 RAGAS 四指标")
    p.add_argument("--tag", default="baseline", help="结果文件后缀，便于区分基线/调参对比")
    p.add_argument("--only", default=None, help="只跑指定 id，逗号分隔，如 E01,E04")
    p.add_argument("--limit", type=int, default=None, help="最多跑几条（试跑用）")
    p.add_argument("--force", action="store_true", help="重跑已完成的题")
    p.add_argument("--concurrency", type=int, default=2, help="并发题数（默认 2）")
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--min-score", type=float, default=None, help="默认 0.70；传负数表示不设阈值")
    p.add_argument("--no-rerank", action="store_true")
    p.add_argument("--retrieval", choices=["vector", "hybrid"], default="vector", help="召回方式：vector 纯向量（过 min_score）/ hybrid 向量+BM25 RRF 融合（不走 min_score）")
    p.add_argument("--retries", type=int, default=2, help="整题失败重试次数（默认 2）")
    p.add_argument("--summarize-only", action="store_true", help="不跑题，只用已有 JSONL 重新生成汇总")
    args = p.parse_args()

    items = load_eval_set(EVAL_PATH)
    if args.only:
        wanted = {x.strip() for x in args.only.split(",") if x.strip()}
        items = [i for i in items if i["id"] in wanted]
    if args.limit:
        items = items[: args.limit]

    results_path = Path(f"data/eval_results_{args.tag}.jsonl")
    summary_path = Path(f"data/eval_summary_{args.tag}.json")
    done: dict[str, dict[str, Any]] = {}
    if results_path.exists() and not args.force:
        for line in results_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                done[row["id"]] = row

    todo = [i for i in items if args.force or i["id"] not in done or "error" in done.get(i["id"], {})]
    if args.summarize_only:
        todo = []
    print(f"题库 {len(items)} 题，已完成跳过 {len(items) - len(todo)} 题，本次要跑 {len(todo)} 题 → {results_path}")

    conn = connect(DB_PATH, check_same_thread=False)
    embedder = create_embedder()
    llm = get_client()
    sem = asyncio.Semaphore(max(1, args.concurrency))
    lock = asyncio.Lock()

    async def worker(item: dict[str, Any]) -> None:
        row = await evaluate_one(item, conn=conn, embedder=embedder, llm=llm, args=args, sem=sem)
        async with lock:
            done[row["id"]] = row
            results_path.parent.mkdir(parents=True, exist_ok=True)
            with results_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        m = row.get("metrics", {})
        vals = " ".join(f"{k[:4]}={m[k]:.2f}" if m.get(k) is not None else f"{k[:4]}=-" for k in METRIC_NAMES)
        print(f"[{row['id']}] refused={row.get('refused')} {vals} behavior_ok={row.get('behavior_ok')} elapsed={row.get('elapsed_ms')}ms", flush=True)
        if row.get("judge_errors"):
            print("   judge_errors:", row["judge_errors"], flush=True)
        if "error" in row:
            print("   ERROR:", row["error"], flush=True)

    try:
        await asyncio.gather(*(worker(it) for it in todo))
    finally:
        aclose = getattr(llm, "aclose", None)
        if aclose:
            await aclose()
        conn.close()

    ordered = [done[i["id"]] for i in items if i["id"] in done]
    summary = summarize(ordered)
    summary["params"] = {
        "tag": args.tag,
        "retrieval": args.retrieval,
        "top_k": args.top_k or 8,
        "min_score": None if (args.retrieval == "hybrid" or (args.min_score is not None and args.min_score < 0)) else (args.min_score if args.min_score is not None else 0.70),
        "use_rerank": not args.no_rerank,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== 汇总 ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
