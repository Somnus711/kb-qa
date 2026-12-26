"""RAG ① 切分：把 Markdown 文档切成可检索的块。

三种策略（实验室对比用）：
- fixed_split        固定长度字符滑窗（不看结构，基线）
- heading_split      每个标题节一块，带 section path 元数据
- parent_child_split 父块=一节原文（生成时喂给模型的上下文），
                     子块=节内段落级小窗（检索用，带 overlap）

实现里踩过的坑：
1. 扫标题必须跳过 ``` 代码围栏 —— FastAPI 文档里代码注释 `# Code above omitted` 会被误认成标题。
2. 固定长度切分会把代码块拦腰截断：一个块里 ``` 围栏不成对，检索回来是半截代码。
3. 过长的代码块不能一刀切：parent_child 按行重切后每块重新包上 ``` 围栏。
4. 标题节有大量只有标题没正文的节（"## 总结¶" 这种），要先过滤再数。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_FENCE = "```"


@dataclass(frozen=True)
class Chunk:
    """一个可检索的块。"""

    id: str
    source: str
    section: str
    text: str
    start: int
    end: int
    parent_id: str | None = None


@dataclass(frozen=True)
class Section:
    """一个标题节（从标题行到下一个任意级标题之前）。"""

    level: int
    title: str
    path: str
    text: str
    start: int
    end: int


def strip_front_matter(text: str) -> str:
    """去掉 YAML front matter（--- 开头到下一个 --- 行）。"""
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end != -1:
            return text[end + 4 :].lstrip("\n")
    return text


def _clean_title(title: str) -> str:
    return re.sub(r"\s*¶$", "", title).strip()


def iter_sections(text: str) -> list[Section]:
    """按标题切节（忽略代码围栏里的 # 行）。"""
    lines = text.splitlines(keepends=True)
    offsets: list[int] = []
    off = 0
    for ln in lines:
        offsets.append(off)
        off += len(ln)

    in_fence = False
    headings: list[tuple[int, int, str, int, int]] = []
    for i, line in enumerate(lines):
        if line.lstrip().startswith(_FENCE):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        m = _HEADING_RE.match(line.rstrip("\n"))
        if m:
            headings.append((i, len(m.group(1)), _clean_title(m.group(2)), offsets[i], offsets[i] + len(line)))

    sections: list[Section] = []
    stack: list[tuple[int, str]] = []
    for idx, (li, level, title, start, h_end) in enumerate(headings):
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, title))
        parts: list[str] = []
        for _, t in stack:
            if not parts or parts[-1] != t:
                parts.append(t)
        end = offsets[headings[idx + 1][0]] if idx + 1 < len(headings) else len(text)
        body = text[start:end].strip()
        if body:
            sections.append(Section(level=level, title=title, path=" > ".join(parts), text=body, start=start, end=end))

    # 第一个标题之前若有正文（不能丢）
    if headings:
        pre = text[: offsets[headings[0][0]]].strip()
        if len(pre) > 40:
            sections.insert(0, Section(0, "(前言)", "(前言)", pre, 0, offsets[headings[0][0]]))
    elif text.strip():
        sections.append(Section(0, "(无标题)", "(无标题)", text.strip(), 0, len(text)))
    return sections


def _windows(text: str, size: int, overlap: int) -> list[str]:
    """滑动窗口。"""
    step = max(1, size - overlap)
    out: list[str] = []
    for i in range(0, len(text), step):
        piece = text[i : i + size]
        if piece.strip():
            out.append(piece)
        if i + size >= len(text):
            break
    return out


def filter_chunks(chunks: list[Chunk], min_len: int = 80) -> list[Chunk]:
    """丢掉过小的块（导航栏、页脚、只有标题的节）。

    实测语料里这类碎片能占 10–17%，含 "Chapters ▾"、"2nd Edition" 这类高频词，
    词面检索容易被它们灌水。会丢信息，优先用 merge_small_chunks。
    """
    return [c for c in chunks if len(c.text.strip()) >= min_len]


def merge_small_chunks(
    chunks: list[Chunk], *, min_len: int = 80, max_len: int = 400
) -> list[Chunk]:
    """同 section 的过小块并入前一块；合不上就保留原样（不丢信息）。

    三种合不上的情况：
    - 前面没有块；
    - 前一块不是同一个 section / 同一个 source（跨节不能拼）；
    - 拼完超过 max_len（超长就不硬塞，保留原块，留给检索/rerank 处理）。
    """
    out: list[Chunk] = []
    for c in chunks:
        if len(c.text.strip()) >= min_len or not out:
            out.append(c)
            continue
        prev = out[-1]
        merged_text = prev.text + "\n\n" + c.text
        same_section = prev.section == c.section and prev.source == c.source
        if same_section and len(merged_text) <= max_len:
            out[-1] = replace(prev, text=merged_text, end=max(prev.end, c.end))
        else:
            out.append(c)
    return out


def fixed_split(text: str, source: str, size: int = 400, overlap: int = 50) -> list[Chunk]:
    """基线：不看结构的固定长度滑窗。"""
    chunks: list[Chunk] = []
    step = max(1, size - overlap)
    for i in range(0, len(text), step):
        piece = text[i : i + size]
        if piece.strip():
            chunks.append(Chunk(f"{source}#f{len(chunks):05d}", source, "", piece, i, min(len(text), i + size)))
        if i + size >= len(text):
            break
    return chunks


def heading_split(text: str, source: str) -> list[Chunk]:
    """一节一块。"""
    out: list[Chunk] = []
    for i, s in enumerate(iter_sections(text)):
        out.append(Chunk(f"{source}#h{i:05d}", source, s.path, s.text, s.start, s.end))
    return out


def _paragraphs(text: str) -> list[str]:
    """按空行切段；代码围栏单独成段（即使跟正文之间没有空行）。"""
    paras: list[str] = []
    cur: list[str] = []
    fence_lines: list[str] = []
    in_fence = False

    def flush_cur() -> None:
        if cur:
            paras.append("".join(cur).strip("\n"))
            cur.clear()

    for line in text.splitlines(keepends=True):
        if in_fence:
            fence_lines.append(line)
            if line.lstrip().startswith(_FENCE):
                in_fence = False
                paras.append("".join(fence_lines).strip("\n"))
                fence_lines.clear()
            continue
        if line.lstrip().startswith(_FENCE):
            flush_cur()
            in_fence = True
            fence_lines = [line]
            continue
        if not line.strip():
            flush_cur()
            continue
        cur.append(line)
    if in_fence and fence_lines:  # 未闭合的围栏：当普通文本收尾
        paras.append("".join(fence_lines).strip("\n"))
    flush_cur()
    return [p for p in paras if p.strip()]


def _split_code_block(block: str, size: int) -> list[str]:
    """把过长的围栏代码块按行重切，每块重新包上 ``` 围栏。"""
    lines = block.splitlines()
    fence = lines[0].strip()
    if len(lines) < 2 or not lines[-1].lstrip().startswith(_FENCE):
        return [block]
    body = lines[1:-1]
    parts: list[str] = []
    cur: list[str] = []
    cur_len = len(fence) + 4  # fence + "\n" + "\n```"
    for ln in body:
        add = len(ln) + 1
        if cur and cur_len + add > size:
            parts.append(fence + "\n" + "\n".join(cur) + "\n```")
            cur, cur_len = [], len(fence) + 4
        cur.append(ln)
        cur_len += add
    if cur:
        parts.append(fence + "\n" + "\n".join(cur) + "\n```")
    return parts or [block]


def _safe_overlap(cur: str, overlap: int) -> str:
    """取上一块末尾的句尾作 overlap；不碰代码围栏、不从句中间开始。

    直接 `cur[-overlap:]` 会把代码块拦腰截断（上一块末尾是 ``` 或代码行中间），
    再拼进下一块就出现不成对的围栏 —— 实测 669 个断裂块就是这么来的。
    """
    if overlap <= 0:
        return ""
    s = cur.rstrip()
    if s.endswith("```") or "```" in s[-overlap:]:
        return ""
    tail = s[-overlap:]
    for sep in ("。", "！", "？", "\n"):
        i = tail.find(sep)
        if i != -1:
            rest = tail[i + 1 :].strip()
            return rest
    return ""


def _child_chunks(section_text: str, size: int, overlap: int) -> list[str]:
    """节 → 段落级小窗（带 overlap），不破坏代码围栏。"""
    out: list[str] = []
    cur = ""
    for p in _paragraphs(section_text):
        if len(p) > size:
            if cur:
                out.append(cur)
                cur = ""
            if p.lstrip().startswith(_FENCE) and p.rstrip().endswith(_FENCE):
                out.extend(_split_code_block(p, size))
            else:
                out.extend(_windows(p, size, overlap))
            continue
        candidate = f"{cur}\n\n{p}" if cur else p
        if len(candidate) <= size:
            cur = candidate
        else:
            out.append(cur)
            tail = _safe_overlap(cur, overlap)
            cur = f"{tail}\n\n{p}" if tail and len(tail) + 2 + len(p) <= size else p
    if cur:
        out.append(cur)
    return out


def parent_child_split(
    text: str, source: str, child_size: int = 400, overlap: int = 50
) -> tuple[list[Chunk], list[Chunk]]:
    """父块=整节，子块=节内段落级小窗。返回 (parents, children)。"""
    parents: list[Chunk] = []
    children: list[Chunk] = []
    for i, s in enumerate(iter_sections(text)):
        pid = f"{source}#p{i:05d}"
        parents.append(Chunk(pid, source, s.path, s.text, s.start, s.end))
        for j, piece in enumerate(_child_chunks(s.text, child_size, overlap)):
            children.append(Chunk(f"{pid}c{j:03d}", source, s.path, piece, s.start, s.end, parent_id=pid))
    return parents, children
