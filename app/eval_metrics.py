"""D12 · RAGAS 四指标的评测实现（LLM 判官 + 明确公式）。

为什么不直接用 ragas 库：
- ragas 默认走 OpenAI/LangChain 封装，接本地 magpie 网关要额外适配，还会拉一堆依赖；
- 自己写 judge 能看到每个指标到底在算什么，面试被问「context precision 低说明什么」答的是原理。

四个指标（RAGAS 口径）：
1. faithfulness      忠实度：答案里的事实性声明有多少能由【上下文】推出（0..1）
2. answer_relevancy  答案相关性：答案是否切题、完整回答了问题（0..1）
3. context_precision 上下文精确率：送进模型的块里，相关块的比例与排位质量（precision@k 加权）
4. context_recall    上下文召回率：标准答案里的事实有多少能由【上下文】推出（0..1）

分母提醒：四项指标只在「有对应答案 / 有标准答案」的样本上计算，拒答样本不计入——
必须同时报告样本数 N，否则「答不上来的都拒答、指标自然高」就是幸存者偏差。
"""
from __future__ import annotations

from typing import Any, Sequence

from pydantic import BaseModel, ConfigDict, Field

from app.llm import LLMClient
from app.structured import structured_call

JUDGE_BLOCK_CHARS = 1500


def render_for_judge(contexts: Sequence[str]) -> str:
    parts = []
    for i, text in enumerate(contexts, start=1):
        body = text if len(text) <= JUDGE_BLOCK_CHARS else text[:JUDGE_BLOCK_CHARS] + "\n…（截断）"
        parts.append(f"[{i}] {body}")
    return "\n\n".join(parts)


# ---------- 纯公式 ----------


def faithfulness_score(supported: Sequence[bool]) -> float | None:
    if not supported:
        return None
    return sum(1 for x in supported if x) / len(supported)


def context_precision_score(relevances: Sequence[bool]) -> float:
    """RAGAS context precision（precision@k 加权）：相关块越靠前、噪声越少分越高。"""
    if not relevances:
        return 0.0
    total_relevant = sum(1 for r in relevances if r)
    if total_relevant == 0:
        return 0.0
    running = 0
    weighted = 0.0
    for i, rel in enumerate(relevances, start=1):
        if rel:
            running += 1
            weighted += running / i
    return weighted / total_relevant


def context_recall_score(covered: Sequence[bool]) -> float | None:
    if not covered:
        return None
    return sum(1 for c in covered if c) / len(covered)


def evidence_hit_ratio(evidence_chunk_ids: Sequence[str], present_ids: set[str]) -> float | None:
    """确定性对照：gold 证据块（或所在父块）有多少真的出现在上下文里（不经 LLM）。"""
    if not evidence_chunk_ids:
        return None
    hit = sum(1 for cid in evidence_chunk_ids if cid in present_ids or parent_of(cid) in present_ids)
    return hit / len(evidence_chunk_ids)


def parent_of(chunk_id: str) -> str:
    tail = chunk_id.split("#")[-1]
    idx = tail.rfind("c")
    if "#" in chunk_id and idx > 0:
        return chunk_id[: len(chunk_id) - (len(tail) - idx)]
    return chunk_id


# ---------- judge 结构化输出模型 ----------


class _ClaimVerdict(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claim: str
    supported: bool


class _FaithfulnessOut(BaseModel):
    model_config = ConfigDict(extra="forbid")
    claims: list[_ClaimVerdict]


class _RelevancyOut(BaseModel):
    model_config = ConfigDict(extra="forbid")
    score: float = Field(ge=0, le=1)
    reason: str


class _BlockRel(BaseModel):
    model_config = ConfigDict(extra="forbid")
    index: int
    relevant: bool


class _ContextPrecisionOut(BaseModel):
    model_config = ConfigDict(extra="forbid")
    items: list[_BlockRel]


class _StatementRecall(BaseModel):
    model_config = ConfigDict(extra="forbid")
    statement: str
    covered: bool


class _ContextRecallOut(BaseModel):
    model_config = ConfigDict(extra="forbid")
    statements: list[_StatementRecall]


# ---------- 四个 judge ----------


async def judge_faithfulness(llm: LLMClient, question: str, answer: str, contexts: Sequence[str]) -> tuple[float | None, dict[str, Any]]:
    prompt = (
        "你是 RAG 评测员。判断【答案】里的每一条事实性声明是否都能由【上下文】推出。\n"
        "规则：\n"
        "1. 只用【上下文】判断，不要动用你自己的知识，也不要因为答案看起来合理就判 supported=true。\n"
        "2. 先把答案拆成独立的原子声明（编号引用标记忽略掉，不是内容）。\n"
        "3. supported=true 表示该声明在上下文中能找到直接依据；上下文没有的参数、版本号、步骤、推论都算 false。\n"
        '4. 只输出 JSON：{"claims": [{"claim": ..., "supported": true/false}]}\n\n'
        f"【问题】{question}\n\n【上下文】\n{render_for_judge(contexts)}\n\n【答案】{answer}"
    )
    res = await structured_call(llm, [{"role": "user", "content": prompt}], _FaithfulnessOut, temperature=0)
    supported = [c.supported for c in res.value.claims]
    detail = {
        "n_claims": len(supported),
        "n_supported": sum(1 for x in supported if x),
        "unsupported": [c.claim for c in res.value.claims if not c.supported][:5],
    }
    return faithfulness_score(supported), detail


async def judge_answer_relevancy(llm: LLMClient, question: str, answer: str) -> tuple[float | None, dict[str, Any]]:
    prompt = (
        "你是 RAG 评测员。评价【答案】对【问题】的相关性（0..1 小数）。\n"
        "评分标准：1.0 = 直接回答了问题的核心且没有无关内容；0.6-0.8 = 基本切题但有明显遗漏或多余内容；"
        "0.3-0.5 = 只沾到一点边、答非所问为主；0.0 = 完全无关。\n"
        '只输出 JSON：{"score": 0..1 小数, "reason": "一句话理由"}\n\n'
        f"【问题】{question}\n\n【答案】{answer}"
    )
    res = await structured_call(llm, [{"role": "user", "content": prompt}], _RelevancyOut, temperature=0)
    return res.value.score, {"reason": res.value.reason}


async def judge_context_precision(llm: LLMClient, question: str, contexts: Sequence[str]) -> tuple[float, dict[str, Any]]:
    if not contexts:
        return 0.0, {"relevances": [], "relevant_ratio": 0.0}
    prompt = (
        "你是 RAG 评测员。下面给了按检索顺序排列的【上下文块】。"
        "逐块判断：这一块能不能为回答【问题】提供直接有用的信息（代码示例、参数说明、概念解释都算有用；只是提了一下名词、或讲另一件事不算）。\n"
        '只输出 JSON：{"items": [{"index": 1, "relevant": true/false}, ...]}，必须覆盖 1..N 每个编号。\n\n'
        f"【问题】{question}\n\n【上下文块】\n{render_for_judge(contexts)}"
    )
    res = await structured_call(llm, [{"role": "user", "content": prompt}], _ContextPrecisionOut, temperature=0)
    by_index = {it.index: it.relevant for it in res.value.items}
    rels = [bool(by_index.get(i, False)) for i in range(1, len(contexts) + 1)]
    relevant_ratio = sum(1 for r in rels if r) / len(rels)
    return context_precision_score(rels), {"relevances": rels, "relevant_ratio": round(relevant_ratio, 4)}


async def judge_context_recall(llm: LLMClient, question: str, gold_answer: str, contexts: Sequence[str]) -> tuple[float | None, dict[str, Any]]:
    if not contexts:
        return 0.0, {"statements": []}
    prompt = (
        "你是 RAG 评测员。判断【标准答案】里的关键事实点，有多少能由【上下文】直接支撑。\n"
        "规则：\n"
        "1. 把标准答案拆成关键事实声明（保留具体参数名、命令、步骤，不要合并成笼统的话）。\n"
        "2. covered=true 只表示该事实点能在上下文中找到依据（哪怕措辞不同）；上下文里没说就是 false，不许靠你的常识。\n"
        '3. 只输出 JSON：{"statements": [{"statement": ..., "covered": true/false}]}\n\n'
        f"【问题】{question}\n\n【上下文】\n{render_for_judge(contexts)}\n\n【标准答案】{gold_answer}"
    )
    res = await structured_call(llm, [{"role": "user", "content": prompt}], _ContextRecallOut, temperature=0)
    covered = [s.covered for s in res.value.statements]
    detail = {"statements": [{"statement": s.statement, "covered": s.covered} for s in res.value.statements][:12]}
    return context_recall_score(covered), detail
