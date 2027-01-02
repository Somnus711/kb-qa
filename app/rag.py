"""D8 · RAG 生成阶段：上下文拼装、LLM 重排、带引用回答、引用校验、拒答。

链路：
    question → embedding → search(top_k, min_score)
             → [LLM rerank：8 条候选重排取 top_n]
             → build_context（编号 [1]..[n]；父块超预算就退回命中子块）
             → LLM 只依据【资料】回答，句末标 [n]
             → verify_citations：编号越界 / 没标引用 → 把问题回喂让它重写
             → RAGResult（answer + 只包含回答里真正引用到的 citations）

三条防幻觉规则：
1. 限定上下文：system prompt 规定只用【资料】的内容；
2. 要求引用：事实性陈述标 [n]，且编号必须真的存在于拼进 prompt 的资料；
3. 拒答：检索 0 条命中 → 直接拒答，不调用 LLM；过了检索但资料回答不了 → 模型按规则输出 REFUSAL_TEXT。
"""

from __future__ import annotations

import logging
import re
import sqlite3
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.lexical import search_hybrid
from app.llm import LLMClient
from app.structured import StructuredOutputError, structured_call
from app.vectorstore import Hit, parent_text, search

logger = logging.getLogger(__name__)

REFUSAL_TEXT = "资料中没有找到相关内容"

_CITE_RE = re.compile(r"\[(\d+)\]")

SYSTEM_PROMPT = f"""你是知识库问答助手。你只能依据用户消息里【资料】的内容回答，不能使用资料以外的知识。

必须遵守：
1. 回答中的每个事实性陈述末尾要标注引用编号，例如 [1]；只能引用【资料】里实际出现的编号。
2. 如果【资料】里没有足以回答这个问题的信息，只输出这一句，不要加任何其他内容：{REFUSAL_TEXT}
3. 资料只是沾边、但没有直接答案时，同样按第 2 条拒答，不要猜测，也不要补充你自己的常识。
4. 不要编造【资料】里没有的版本号、数字、命令、链接或章节。
5. 用中文简洁作答，不要复述这些规则。
"""

RERANK_SYSTEM = """你是检索结果重排器。判断每条候选资料对回答用户问题的有用程度，打 0–10 的整数分：
10 = 直接包含答案；5–9 = 相关但可能不完整；1–4 = 弱相关；0 = 无关。
规则：
- 每条候选恰好出现一次，用它的编号（从 1 开始）；
- 按分数从高到低排序；
- 只输出一个 JSON 对象：{"ranking": [{"id": 1, "score": 9}, ...]}，不要任何其他文字。"""


@dataclass(frozen=True)
class ContextBlock:
    """拼进 prompt 的一块资料，index 就是回答里引用的编号。"""

    index: int
    hit: Hit
    text: str
    expanded: bool  # True = 用了父块整节，False = 退回命中的子块
    truncated: bool = False


@dataclass(frozen=True)
class CitationReport:
    cited: list[int]
    unknown: list[int]
    has_citation: bool
    problems: list[str]
    ok: bool


@dataclass
class RAGResult:
    question: str
    answer: str
    citations: list[dict[str, Any]]
    blocks: list[ContextBlock]
    hits: list[Hit]  # 阈值后的全部召回（重排前）
    used_hits: list[Hit]  # 实际进入上下文的前 rerank_top_n 条
    refused: bool
    refusal_reason: str | None  # no_retrieval_hit / no_context_budget / model_refused
    citation_ok: bool
    cited: list[int]
    unknown_citations: list[int]
    rerank_fallback: bool
    attempts: int
    elapsed_ms: float
    stage_ms: dict[str, float] = field(default_factory=dict)


def build_context(
    conn: sqlite3.Connection,
    hits: Sequence[Hit],
    *,
    max_chars: int = 6000,
    max_blocks: int = 5,
    per_block_max: int = 2500,
) -> list[ContextBlock]:
    """按顺序把命中拼成带编号的资料块。

    - 优先用父块整节；父块超过 per_block_max 或没有父块 → 退回命中的子块（更精准但上下文窄）。
    - 同一父块只出现一次（用了父块就跳过同一父块的其他子块命中）。
    - 总字符超过 max_chars 时：已有一块就跳过放不下的这条；第一块都放不下就截断它。
    """
    blocks: list[ContextBlock] = []
    seen_parents: set[str] = set()
    used = 0
    for hit in hits:
        if len(blocks) >= max_blocks:
            break
        if hit.parent_id and hit.parent_id in seen_parents:
            continue
        text = hit.text
        expanded = False
        if hit.parent_id:
            ptext = parent_text(conn, hit.parent_id)
            if ptext and len(ptext) <= per_block_max:
                text = ptext
                expanded = True
        header = f"[{len(blocks) + 1}] 来源：{hit.source} · {hit.section}\n"
        truncated = False
        block_len = len(header) + len(text)
        room = max_chars - used - (2 if blocks else 0)  # 块之间空两行
        if block_len > room:
            if blocks or room <= len(header) + 20:
                continue  # 放不下就跳过，不能打乱已有编号
            text = text[: room - len(header)]
            truncated = True
            block_len = len(header) + len(text)
        blocks.append(
            ContextBlock(
                index=len(blocks) + 1,
                hit=hit,
                text=text,
                expanded=expanded,
                truncated=truncated,
            )
        )
        used += block_len + (2 if len(blocks) > 1 else 0)
        if expanded and hit.parent_id:
            seen_parents.add(hit.parent_id)
    return blocks


def render_context(blocks: Sequence[ContextBlock]) -> str:
    return "\n\n".join(
        f"[{b.index}] 来源：{b.hit.source} · {b.hit.section}\n{b.text}" for b in blocks
    )


def build_messages(question: str, blocks: Sequence[ContextBlock]) -> list[dict[str, str]]:
    user = f"【资料】\n{render_context(blocks)}\n\n【问题】\n{question}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def is_refusal(answer: str) -> bool:
    return REFUSAL_TEXT in (answer or "")


def verify_citations(answer: str, n_blocks: int) -> CitationReport:
    """检查回答里的 [n]：编号必须在 1..n_blocks 里；非拒答回答至少标 1 个引用。"""
    text = answer or ""
    nums = [int(x) for x in _CITE_RE.findall(text)]
    cited = list(dict.fromkeys(nums))
    unknown = [n for n in cited if n < 1 or n > n_blocks]
    has_citation = bool(cited)
    problems: list[str] = []
    if unknown:
        problems.append(f"引用了不存在的资料编号 {unknown}（可用范围 1..{n_blocks}）")
    if not is_refusal(text) and not has_citation:
        problems.append("回答没有任何 [n] 引用编号")
    return CitationReport(
        cited=cited, unknown=unknown, has_citation=has_citation, problems=problems, ok=not problems
    )


class _RerankItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: int = Field(ge=1, le=64)
    score: int = Field(ge=0, le=10)


class _RerankOut(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ranking: list[_RerankItem] = Field(min_length=1, max_length=16)

    @field_validator("ranking")
    @classmethod
    def unique_ids(cls, v: list[_RerankItem]) -> list[_RerankItem]:
        ids = [i.id for i in v]
        if len(set(ids)) != len(ids):
            raise ValueError("ranking 里的 id 不能重复")
        return v


def _snip(text: str, n: int) -> str:
    s = re.sub(r"\s+", " ", text).strip()
    return s[:n] + ("…" if len(s) > n else "")


async def llm_rerank(
    question: str,
    hits: Sequence[Hit],
    llm: LLMClient,
    *,
    snippet_chars: int = 300,
) -> tuple[list[Hit], bool]:
    """LLM 重排：给每条候选打 0–10 分，按分数从高到低返回（含全部 hits）。

    返回 (重排后的 hits, 是否降级)。重排失败（重试用完仍不合法）就退回原顺序——
    重排只是加分项，不能因为它就答不了。
    """
    if len(hits) <= 1:
        return list(hits), False
    lines = [
        f"[{i}] {_snip(h.section, 60)} ｜ {_snip(h.text, snippet_chars)}"
        for i, h in enumerate(hits, 1)
    ]
    messages = [
        {"role": "system", "content": RERANK_SYSTEM},
        {"role": "user", "content": f"问题：{question}\n\n候选资料：\n" + "\n".join(lines)},
    ]
    try:
        res = await structured_call(llm, messages, _RerankOut, max_repair=1)
    except StructuredOutputError as exc:
        logger.warning("rerank fallback to original order: %s", exc)
        return list(hits), True
    ranked: list[_RerankItem] = res.value.ranking  # type: ignore[attr-defined]
    scores = {item.id: item.score for item in ranked if 1 <= item.id <= len(hits)}
    missing = [i for i in range(1, len(hits) + 1) if i not in scores]
    order = sorted(scores, key=lambda i: (-scores[i], i)) + missing
    return [hits[i - 1] for i in order], False


async def generate_with_citation_check(
    llm: LLMClient,
    question: str,
    blocks: Sequence[ContextBlock],
    *,
    max_repairs: int = 1,
) -> tuple[str, CitationReport, int]:
    """调用模型回答并检查引用；不合格就把问题回喂让它重写（最多 max_repairs 次）。"""
    messages = build_messages(question, blocks)
    answer = ""
    report = verify_citations("", len(blocks))
    for attempt in range(1, max_repairs + 2):
        answer = (await llm.chat(messages)).strip()
        report = verify_citations(answer, len(blocks))
        if is_refusal(answer) or report.ok:
            return answer, report, attempt
        if attempt > max_repairs:
            break
        messages = [
            *messages,
            {"role": "assistant", "content": answer},
            {
                "role": "user",
                "content": (
                    "上面的回答没有通过引用检查：" + "；".join(report.problems) + "。"
                    f"请只依据【资料】重写回答：每个事实性陈述标注 [编号]，编号只能用 1..{len(blocks)}；"
                    f"如果资料不足以回答，只输出：{REFUSAL_TEXT}"
                ),
            },
        ]
    return answer, report, max_repairs + 1


def _citation_dicts(blocks: Sequence[ContextBlock], cited: Sequence[int]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for n in cited:
        if 1 <= n <= len(blocks):
            b = blocks[n - 1]
            out.append(
                {
                    "index": b.index,
                    "source": b.hit.source,
                    "section": b.hit.section,
                    "snippet": b.text[:160],
                    "score": round(b.hit.score, 4),
                    "chunk_id": b.hit.chunk_id,
                    "parent_id": b.hit.parent_id,
                }
            )
    return out


async def answer_question(
    question: str,
    *,
    conn: sqlite3.Connection,
    embedder: Any,
    llm: LLMClient,
    top_k: int = 8,
    min_score: float | None = 0.70,
    source: str | None = None,
    use_rerank: bool = True,
    rerank_top_n: int = 5,
    max_chars: int = 6000,
    max_blocks: int = 5,
    per_block_max: int = 2500,
    max_citation_repairs: int = 1,
    retrieval: str = "vector",
    pool: int = 30,
) -> RAGResult:
    """一条问题的完整 RAG 链路。"""
    t_start = time.perf_counter()
    stage: dict[str, float] = {}

    t = time.perf_counter()
    qvec = (await embedder.embed([question]))[0]
    if retrieval == "hybrid":
        hits = search_hybrid(conn, question, qvec, top_k=top_k, source=source, pool=pool)
    else:
        hits = search(conn, qvec, top_k=top_k, min_score=min_score, source=source)
    stage["retrieve"] = round((time.perf_counter() - t) * 1000, 1)

    if not hits:
        return RAGResult(
            question=question, answer=REFUSAL_TEXT, citations=[], blocks=[], hits=[], used_hits=[],
            refused=True, refusal_reason="no_retrieval_hit", citation_ok=True, cited=[],
            unknown_citations=[], rerank_fallback=False, attempts=0,
            elapsed_ms=round((time.perf_counter() - t_start) * 1000, 1), stage_ms=stage,
        )

    rerank_fallback = False
    t = time.perf_counter()
    if use_rerank and len(hits) > 1:
        ordered, rerank_fallback = await llm_rerank(question, hits, llm)
    else:
        ordered = list(hits)
    stage["rerank"] = round((time.perf_counter() - t) * 1000, 1)

    used_hits = ordered[: max(0, rerank_top_n)]
    t = time.perf_counter()
    blocks = build_context(
        conn, used_hits, max_chars=max_chars, max_blocks=max_blocks, per_block_max=per_block_max
    )
    stage["context"] = round((time.perf_counter() - t) * 1000, 1)
    if not blocks:
        return RAGResult(
            question=question, answer=REFUSAL_TEXT, citations=[], blocks=[], hits=hits, used_hits=used_hits,
            refused=True, refusal_reason="no_context_budget", citation_ok=True, cited=[],
            unknown_citations=[], rerank_fallback=rerank_fallback, attempts=0,
            elapsed_ms=round((time.perf_counter() - t_start) * 1000, 1), stage_ms=stage,
        )

    t = time.perf_counter()
    answer, report, attempts = await generate_with_citation_check(
        llm, question, blocks, max_repairs=max_citation_repairs
    )
    stage["generate"] = round((time.perf_counter() - t) * 1000, 1)

    refused = is_refusal(answer)
    return RAGResult(
        question=question,
        answer=answer,
        citations=[] if refused else _citation_dicts(blocks, report.cited),
        blocks=blocks,
        hits=hits,
        used_hits=used_hits,
        refused=refused,
        refusal_reason="model_refused" if refused else None,
        citation_ok=True if refused else report.ok,
        cited=[] if refused else report.cited,
        unknown_citations=[] if refused else report.unknown,
        rerank_fallback=rerank_fallback,
        attempts=attempts,
        elapsed_ms=round((time.perf_counter() - t_start) * 1000, 1),
        stage_ms=stage,
    )
