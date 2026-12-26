"""D6 实验：三种切分策略对比（在项目 A 的三本语料上实测）。

用法:
    .venv\\Scripts\\python.exe -m scripts.chunk_lab

对比指标：
- 块数 / 中位长度 / P90 / 最大长度
- 过小块（<100 字）占比、超大块（>800 字）占比
- 围栏断裂块数（chunk 里 ``` 个数为奇数 = 代码块被拦腰截断）
- 带 section 路径元数据的块占比
- 词面检索命中@3：6 个问题用字符 bigram 词面打分检索 top-3，看答案所在块是否命中
  （D6 还没有 embedding，先用词面检索做切分对比；D7 再换成向量召回）
- 命中时 top-3 上下文的平均字符数（大块命中容易但上下文贵）

语料目录可用环境变量 KB_CORPUS_DIR 覆盖。
"""

from __future__ import annotations

import math
import os
import pathlib
import re

from app.chunking import (
    filter_chunks,
    fixed_split,
    heading_split,
    merge_small_chunks,
    parent_child_split,
    strip_front_matter,
)

MIN_CHUNK = 80

CORPUS_DIR = pathlib.Path(
    os.environ.get(
        "KB_CORPUS_DIR",
        r"D:\Somnus777\Documents\obsidian-note\main\AI大模型应用开发转岗\05-项目作品集\语料",
    )
)
DOCS = [("progit", "progit.md"), ("fastapi", "fastapi.md"), ("python", "python.md")]

# (query, 期望命中块里包含的锚点)
QUERIES = [
    ("FastAPI response_model 过滤 输出数据 校验 类型声明", "FastAPI 会使用这个 `response_model` 来完成数据文档"),
    ("FastAPI 临时响应 状态码 cookies 头部 过滤", "**FastAPI**将使用这个*临时*响应来提取状态码"),
    ("git rebase 原理 共同祖先 C2 变基", "它的原理是首先找到这两个分支"),
    ("git rebase 推送 别人拉取 变基 问题 补丁", "要想上述方案有效，还需要对方在变基时确保"),
    ("python 列表推导式 创建列表 更简洁 用法 序列", "列表推导式创建列表的方式更简洁"),
    ("python 列表推导式 方括号 表达式 for if 子句", "列表推导式的方括号内包含以下内容"),
]

SIZE = 400
OVERLAP = 50


def percentile(sorted_vals: list[int], p: float) -> int:
    if not sorted_vals:
        return 0
    idx = min(len(sorted_vals) - 1, int(len(sorted_vals) * p))
    return sorted_vals[idx]


def load_docs() -> dict[str, str]:
    docs: dict[str, str] = {}
    for key, fn in DOCS:
        raw = (CORPUS_DIR / fn).read_text(encoding="utf-8")
        docs[key] = strip_front_matter(raw)
    return docs


def build_chunks(strategy: str, docs: dict[str, str]):
    chunks = []
    parents = []
    dropped = 0
    for key, text in docs.items():
        if strategy == "fixed":
            chunks += fixed_split(text, key, size=SIZE, overlap=OVERLAP)
        elif strategy == "heading":
            before = len(chunks)
            chunks += heading_split(text, key)
            merged = merge_small_chunks(chunks[before:], min_len=MIN_CHUNK, max_len=SIZE)
            kept = filter_chunks(merged, min_len=MIN_CHUNK)
            dropped += (len(chunks) - before) - len(kept)
            chunks[before:] = kept
        elif strategy == "parent_child":
            p, c = parent_child_split(text, key, child_size=SIZE, overlap=OVERLAP)
            parents += p
            before = len(chunks)
            chunks += c
            merged = merge_small_chunks(chunks[before:], min_len=MIN_CHUNK, max_len=SIZE)
            kept = filter_chunks(merged, min_len=MIN_CHUNK)
            dropped += (len(chunks) - before) - len(kept)
            chunks[before:] = kept
    return chunks, parents, dropped


def query_tokens(q: str) -> list[str]:
    """查询分词：ASCII 单词整词 + 中文 bigram（D6 的简易词面检索）。"""
    q = q.lower()
    toks = re.findall(r"[a-z0-9_]+", q)
    for run in re.findall(r"[\u4e00-\u9fff]+", q):
        if len(run) == 1:
            toks.append(run)
        else:
            toks += [run[i : i + 2] for i in range(len(run) - 1)]
    return list(dict.fromkeys(toks))


def lexical_hit(chunks, queries) -> tuple[int, float]:
    """词面打分：idf 加权、命中 token 数；返回 (命中@3 数, 命中时 top3 平均字符数)。"""
    n = len(chunks)
    tokens = list({t for q, _ in queries for t in query_tokens(q)})
    df = {t: sum(1 for c in chunks if t in c.text) for t in tokens}
    idf = {t: math.log((n + 1) / (df[t] + 1)) + 1.0 for t in tokens}

    hits = 0
    ctx_chars = []
    for q, anchor in queries:
        toks = query_tokens(q)
        scored = []
        for i, c in enumerate(chunks):
            s = sum(idf[t] for t in toks if t in c.text)
            if s > 0:
                scored.append((s, i))
        scored.sort(reverse=True)
        top = scored[:3]
        hit = any(anchor in chunks[i].text for _, i in top)
        if hit:
            hits += 1
            ctx_chars.append(sum(len(chunks[i].text) for _, i in top))
    return hits, (sum(ctx_chars) / len(ctx_chars) if ctx_chars else 0.0)


def summarize(name: str, chunks, parents, queries, dropped: int = 0):
    lens = sorted(len(c.text) for c in chunks)
    n = len(chunks)
    tiny = sum(1 for v in lens if v < 100)
    big = sum(1 for v in lens if v > 800)
    broken = sum(1 for c in chunks if c.text.count("```") % 2 == 1)
    with_sec = sum(1 for c in chunks if c.section)
    hits, avg_ctx = lexical_hit(chunks, queries)
    print(
        f"| {name:<12} | {n:>5} | {percentile(lens, 0.5):>4} | {percentile(lens, 0.9):>4} | {max(lens) if lens else 0:>5} | "
        f"{tiny / n * 100:>5.1f}% | {big / n * 100:>5.1f}% | {broken:>5} | {with_sec / n * 100:>5.1f}% | {hits}/{len(queries)} | {avg_ctx:>7.0f} |"
    )
    if dropped:
        print(f"        合并/丢弃过小块（<{MIN_CHUNK} 字）: {dropped}")
    return {"name": name, "n": n, "parents": len(parents), "broken": broken, "hits": hits}


def main() -> None:
    docs = load_docs()
    print(f"语料: {[k for k, _ in DOCS]}  共 {sum(len(v) for v in docs.values()):,} 字符")
    print(f"切分参数: child/fixed size={SIZE} overlap={OVERLAP}")
    print()
    print("| 策略 | 块数 | 中位 | P90 | 最大 | <100占比 | >800占比 | 围栏断裂 | section覆盖率 | 命中@3 | top3字符合计 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for strategy in ["fixed", "heading", "parent_child"]:
        chunks, parents, dropped = build_chunks(strategy, docs)
        summarize(strategy, chunks, parents, QUERIES, dropped)
    # 展示一个 fixed 断裂块的片段
    fchunks, _, _ = build_chunks("fixed", docs)
    bad = next((c for c in fchunks if c.text.count("```") % 2 == 1), None)
    if bad:
        print()
        print(f"[示例] fixed 断裂块 {bad.id}（``` 不成对）:")
        print("   " + bad.text[:200].replace("\n", " "))


if __name__ == "__main__":
    main()
