"""D13 · 词面检索（BM25）与向量混合召回（RRF 融合）。

为什么加词面路：D11/D12 的 bad case 里，失败几乎都出在「语义相似但措辞对不上 / 专有名词被淹没」——
比如问题写「作者是谁」，原文是英文 "written by Scott Chacon"，向量分只有 0.575；
又如问题写「rebase --onto 的三个参数」，向量把整段意思揉在一起，真块的排名被「替换」章节抢走。
BM25 认「字面关键词」，向量认「语义」，两路互补：用 RRF（Reciprocal Rank Fusion）按名次融合，
不直接相加分数（向量分 0~1、BM25 分几十，量纲不同没法直接加）。

RRF 公式：score(d) = Σ 1 / (k + rank_i(d))，k 默认 60（越小越偏向排前面的块）。
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from app.vectorstore import Hit, search

_EN_RE = re.compile(r"[a-z][a-z0-9_+-]*")
_CN_RE = re.compile(r"[\u4e00-\u9fff]+")


def tokenize(text: str) -> list[str]:
    """中英文混合分词：英文按标识符/单词切，中文用 bigram（2 字滑窗），单字中文保留。"""
    text = text.lower()
    tokens = [m.group(0) for m in _EN_RE.finditer(text)]
    for seg in _CN_RE.findall(text):
        if len(seg) == 1:
            tokens.append(seg)
        else:
            tokens.extend(seg[i : i + 2] for i in range(len(seg) - 1))
    return tokens


def rrf_fuse(rank_lists: Sequence[Sequence[str]], *, rrf_k: int = 60, top_k: int | None = None) -> list[tuple[str, float]]:
    """把若干路「按名次排好的 chunk_id 列表」融合成一个排序，返回 [(chunk_id, rrf_score)]。"""
    scores: dict[str, float] = defaultdict(float)
    for ids in rank_lists:
        for rank, cid in enumerate(ids, start=1):
            scores[cid] += 1.0 / (rrf_k + rank)
    ordered = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return ordered if top_k is None else ordered[:top_k]


@dataclass
class LexHit:
    rowid: int
    chunk_id: str
    parent_id: str | None
    source: str
    section: str
    text: str
    score: float  # BM25 分数


class BM25Index:
    def __init__(self, rows: Iterable[tuple[int, str, str | None, str, str, str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.docs: list[tuple[int, str, str | None, str, str, str]] = list(rows)
        self.n = len(self.docs)
        self.doc_len: list[int] = []
        self.tf: list[dict[str, int]] = []
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        df: Counter[str] = Counter()
        for i, (_rowid, _cid, _pid, _src, section, text) in enumerate(self.docs):
            # 章节名拼进去，让「作者」「查询参数」这类标题词也能被词面搜到
            tokens = tokenize(f"{section} {section} {text}")
            self.doc_len.append(len(tokens) or 1)
            counts = dict(Counter(tokens))
            self.tf.append(counts)
            for tok, c in counts.items():
                self.postings[tok].append((i, c))
                df[tok] += 1
        self.avgdl = sum(self.doc_len) / self.n if self.n else 1.0
        self.idf = {
            tok: math.log(1.0 + (self.n - freq + 0.5) / (freq + 0.5)) for tok, freq in df.items()
        }

    def query(self, text: str, *, top_n: int = 30, source: str | None = None) -> list[LexHit]:
        tokens = set(tokenize(text))
        scores: dict[int, float] = defaultdict(float)
        for tok in tokens:
            postings = self.postings.get(tok)
            if not postings:
                continue
            idf = self.idf.get(tok, 0.0)
            for doc_idx, freq in postings:
                if source and self.docs[doc_idx][3] != source:
                    continue
                dl = self.doc_len[doc_idx]
                denom = freq + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                scores[doc_idx] += idf * (freq * (self.k1 + 1)) / denom
        ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_n]
        out: list[LexHit] = []
        for idx, sc in ranked:
            rowid, cid, pid, src, section, t = self.docs[idx]
            out.append(LexHit(rowid, cid, pid, src, section, t, sc))
        return out


_CACHE: dict[str, BM25Index] = {}


def _db_key(conn) -> str:
    for row in conn.execute("PRAGMA database_list"):
        if row[1] == "main":
            return row[2] or ":memory:"
    return ":memory:"


def get_bm25(conn) -> BM25Index:
    key = _db_key(conn)
    if key not in _CACHE:
        rows = conn.execute(
            "SELECT rowid, chunk_id, parent_id, source, section, text FROM chunks ORDER BY rowid"
        ).fetchall()
        _CACHE[key] = BM25Index(rows)
    return _CACHE[key]


def _cosine_scores(conn, qvec: Sequence[float], rowids: Sequence[int]) -> dict[int, float]:
    """给词面捞回来的块补真实向量分（只为展示和记录，不参与 RRF 排序）。"""
    if not rowids:
        return {}
    q = np.asarray(qvec, dtype=np.float32)
    qn = np.linalg.norm(q) or 1.0
    out: dict[int, float] = {}
    placeholders = ",".join("?" for _ in rowids)
    for rid, blob in conn.execute(f"SELECT rowid, embedding FROM vec_chunks WHERE rowid IN ({placeholders})", tuple(rowids)):
        v = np.frombuffer(blob, dtype=np.float32)
        vn = np.linalg.norm(v) or 1.0
        out[int(rid)] = float(np.dot(q, v) / (qn * vn))
    return out


def search_hybrid(
    conn,
    query: str,
    qvec: Sequence[float],
    *,
    top_k: int = 8,
    source: str | None = None,
    pool: int = 30,
    rrf_k: int = 60,
) -> list[Hit]:
    """两路召回 + RRF 融合，返回 top_k 个 Hit（Hit.score 仍是该块的真实向量余弦分，方便对照）。

    注意：不做 min_score 硬阈值过滤。理由：向量分阈值是「向量路的尺子」，
    词面路把向量分低但字面命中的块捞上来，再用同一把尺子砍掉，词面路就白做了。
    拒答交给后面的 rerank 与模型拒答（实验中观察拒答率变化）。
    """
    vec_hits: list[Hit] = search(conn, qvec, top_k=pool, min_score=None, source=source)
    lex_hits: list[LexHit] = get_bm25(conn).query(query, top_n=pool, source=source)

    vec_rank = [h.chunk_id for h in vec_hits]
    lex_rank = [h.chunk_id for h in lex_hits]
    fused = rrf_fuse([vec_rank, lex_rank], rrf_k=rrf_k, top_k=top_k)
    if not fused:
        return []

    by_cid: dict[str, Hit] = {h.chunk_id: h for h in vec_hits}
    lex_by_cid = {h.chunk_id: h for h in lex_hits}
    missing_lex = [h for h in lex_by_cid.values() if h.chunk_id not in by_cid]
    cos = _cosine_scores(conn, qvec, [h.rowid for h in missing_lex])

    out: list[Hit] = []
    for cid, rrf_score in fused:
        if cid in by_cid:
            out.append(by_cid[cid])
        else:
            lh = lex_by_cid[cid]
            out.append(Hit(
                chunk_id=lh.chunk_id, parent_id=lh.parent_id, source=lh.source,
                section=lh.section, text=lh.text, distance=0.0,
                score=cos.get(lh.rowid, 0.0),
            ))
    return out
