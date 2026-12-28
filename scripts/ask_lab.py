"""D8 实验：rerank → 上下文拼装 → 带引用回答 → 引用校验 / 拒答。

用法:
    .venv\\Scripts\\python.exe -m scripts.ask_lab          # 全部（约 5 道题会调用 LLM 答题 + 6 次重排）
    .venv\\Scripts\\python.exe -m scripts.ask_lab rerank   # 只跑 rerank 对比

前置：data/kb.sqlite3 已建好，magpie 网关开着（LLM 配置在 .env）。
"""

from __future__ import annotations

import asyncio
import sys
import time

from app.config import Settings
from app.embedding_backend import create_embedder
from app.llm import LLMClient
from app.rag import RAGResult, answer_question, llm_rerank
from app.vectorstore import connect, count_chunks, search
from scripts.chunk_lab import QUERIES, load_docs
from scripts.retrieval_lab import DEFAULT_DB, OFF_TOPIC, _snip

# 自然说法的问题（不是 QUERIES 那种关键词堆叠），用来跑端到端
DEMO_QUESTIONS = [
    "FastAPI 的 response_model 有什么作用？",
    "git rebase 的原理是什么？",
    "Python 列表推导式怎么写？",
]

# 资料里沾边、但大概率没有答案的问题：考模型的拒答规则（检索能过 0.70 的阈值）
IN_DOMAIN_UNANSWERABLE = [
    "git rebase 默认使用哪一个合并策略？",
    "git rebase 和 git merge 哪个更快？",
]

# 检索门的拒答题：相似度低于 0.70，应该 0 条命中、不调用 LLM
RETRIEVAL_GATE_CASES = [OFF_TOPIC[0], OFF_TOPIC[4]]


def build_llm(settings: Settings) -> LLMClient:
    cfg = settings.get_provider()
    return LLMClient(
        provider=settings.provider,
        api_key=cfg.api_key,
        base_url=cfg.base_url,
        model=cfg.model,
        timeout=settings.timeout,
        max_retries=settings.max_retries,
        max_concurrency=settings.max_concurrency,
    )


def _anchor_rank(hits, anchor: str) -> int | None:
    for i, h in enumerate(hits, 1):
        if anchor in h.text:
            return i
    return None


def _fmt_rank(r: int | None) -> str:
    return str(r) if r is not None else "—"


async def run_rerank(conn, embedder, llm) -> None:
    print("\n## 1. rerank 前后：锚点所在名次（向量 top-8 候选，min_score=0.70）")
    print("| 问题 | 候选数 | 重排前 | 重排后 | 降级 | 重排 ms |")
    print("|---|---|---|---|---|---|")
    before = [0, 0, 0]
    after = [0, 0, 0]
    times: list[float] = []
    fallbacks = 0
    for q, anchor in QUERIES:
        qv = (await embedder.embed([q]))[0]
        hits = search(conn, qv, top_k=8, min_score=0.70)
        rb = _anchor_rank(hits, anchor)
        t = time.perf_counter()
        if len(hits) > 1:
            ordered, fallback = await llm_rerank(q, hits, llm)
        else:
            ordered, fallback = list(hits), False
        ms = (time.perf_counter() - t) * 1000
        ra = _anchor_rank(ordered, anchor)
        times.append(ms)
        fallbacks += int(fallback)
        for k, lim in enumerate((1, 3, 5)):
            before[k] += int(rb is not None and rb <= lim)
            after[k] += int(ra is not None and ra <= lim)
        print(f"| {_snip(q, 22)} | {len(hits)} | {_fmt_rank(rb)} | {_fmt_rank(ra)} | {'是' if fallback else '否'} | {ms:.0f} |")
    n = len(QUERIES)
    print(f"\n命中率（{n} 题）：")
    print("| | hit@1 | hit@3 | hit@5 |")
    print("|---|---|---|---|")
    print(f"| 重排前 | {before[0]}/{n} | {before[1]}/{n} | {before[2]}/{n} |")
    print(f"| 重排后 | {after[0]}/{n} | {after[1]}/{n} | {after[2]}/{n} |")
    print(f"重排平均耗时 {sum(times) / len(times):.0f} ms；降级 {fallbacks}/{n}")


def _print_result(res: RAGResult, docs: dict[str, str]) -> None:
    print(f"\n### Q：{res.question}")
    print(f"[{'拒答' if res.refused else '已回答'}] {res.answer}")
    for c in res.citations:
        print(
            f"  [{c['index']}] {c['source']} · {_snip(c['section'], 46)} | score={c['score']:.3f} | "
            f"{_snip(c['snippet'], 54)}"
        )
    print(
        f"  检查：refused={res.refused} reason={res.refusal_reason} citation_ok={res.citation_ok} "
        f"cited={res.cited} unknown={res.unknown_citations} attempts={res.attempts} rerank_fallback={res.rerank_fallback}"
    )
    stage = " ".join(f"{k}={v:.0f}" for k, v in res.stage_ms.items())
    print(f"  耗时 ms：总 {res.elapsed_ms:.0f} | {stage}")
    expanded = sum(1 for b in res.blocks if b.expanded)
    print(
        f"  上下文：blocks={len(res.blocks)}（父块展开={expanded}，退回子块={len(res.blocks) - expanded}）"
        f" 正文字符={sum(len(b.text) for b in res.blocks)}"
    )
    if res.citations:
        ok = sum(1 for c in res.citations if c["snippet"] in docs.get(c["source"], ""))
        print(f"  引用原文核对：{ok}/{len(res.citations)} 条 snippet 能在语料原文中找到")


async def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    only_rerank = "rerank" in sys.argv[1:]
    settings = Settings.from_env()
    embedder = create_embedder()
    llm = build_llm(settings)
    conn = connect(DEFAULT_DB)
    try:
        print(
            f"向量库: {DEFAULT_DB} | chunks={count_chunks(conn)} | embedding={embedder.model} "
            f"| LLM: provider={settings.provider} model={llm.model}"
        )
        await run_rerank(conn, embedder, llm)
        if only_rerank:
            print("\n[rerank done]")
            return 0

        docs = load_docs()
        print("\n## 2. 端到端：带引用回答（min_score=0.70，rerank 取 top-5）")
        answered = cited_ok = 0
        for q in DEMO_QUESTIONS:
            res = await answer_question(q, conn=conn, embedder=embedder, llm=llm)
            _print_result(res, docs)
            if not res.refused:
                answered += 1
                cited_ok += int(res.citation_ok)
        print(f"\n端到端小结：非拒答 {answered}/{len(DEMO_QUESTIONS)}，引用检查通过 {cited_ok}/{len(DEMO_QUESTIONS)}")

        print("\n## 3. 拒答演示")
        print("\n### 3a. 检索门：相似度不过 0.70 → 0 条命中 → 不调用 LLM")
        gate_blocked = 0
        for q in RETRIEVAL_GATE_CASES:
            qv = (await embedder.embed([q]))[0]
            raw_top1 = search(conn, qv, top_k=1)
            res = await answer_question(q, conn=conn, embedder=embedder, llm=llm)
            top1 = f"{raw_top1[0].score:.3f}" if raw_top1 else "—"
            print(f"\n### Q：{q}  （无阈值 top-1 分数 {top1}）")
            print(f"  → {res.answer} | refused={res.refused} reason={res.refusal_reason} attempts={res.attempts} 总耗时 {res.elapsed_ms:.0f}ms")
            gate_blocked += int(res.refused and res.refusal_reason == "no_retrieval_hit" and res.attempts == 0)
        print(f"\n检索门拒答：{gate_blocked}/{len(RETRIEVAL_GATE_CASES)} 题在 0 次 LLM 调用下拒答")

        print("\n### 3b. 过了检索门，但资料里没有答案 → 靠 prompt 规则让模型自己拒答")
        model_refused = 0
        for q in IN_DOMAIN_UNANSWERABLE:
            res = await answer_question(q, conn=conn, embedder=embedder, llm=llm)
            _print_result(res, docs)
            model_refused += int(res.refused)
        print(f"\n模型级拒答：{model_refused}/{len(IN_DOMAIN_UNANSWERABLE)} 题拒答")
        print("\n[lab done]")
        return 0
    finally:
        conn.close()
        await embedder.aclose()
        await llm.aclose()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
