"""D6 切分测试：标题解析跳过代码围栏、三种切分的基本行为。"""

from app.chunking import (
    Chunk,
    _paragraphs,
    fixed_split,
    heading_split,
    iter_sections,
    merge_small_chunks,
    parent_child_split,
    strip_front_matter,
)


SAMPLE = """# 标题

简介段。

```python
# 这不是标题
x = 1
```

## 小节 A

A 的正文。

```
# 也不是标题
```

## 小节 B

B 的正文。
"""


def test_strip_front_matter():
    raw = "---\ntitle: x\n---\n\n# H\n\nbody"
    out = strip_front_matter(raw)
    assert out.startswith("# H")
    assert "title" not in out


def test_fixed_split_windows_and_overlap():
    text = "abcdefghij" * 10  # 100 字符
    chunks = fixed_split(text, "doc", size=40, overlap=10)

    assert len(chunks) == 3
    assert all(len(c.text) <= 40 for c in chunks)
    # 第二块开头 = 第一块尾部 10 个字符（overlap）
    assert chunks[1].text[:10] == chunks[0].text[-10:]
    assert chunks[-1].end == len(text)


def test_heading_split_ignores_hash_inside_code_fence():
    chunks = heading_split(SAMPLE, "doc")

    titles = [c.section for c in chunks]
    assert all("这不是标题" not in t and "也不是标题" not in t for t in titles)
    assert any(t.endswith("小节 A") for t in titles)
    assert any(t.endswith("小节 B") for t in titles)


def test_section_path_is_hierarchy():
    sections = iter_sections(SAMPLE)
    paths = [s.path for s in sections]

    assert "标题 > 小节 A" in paths
    assert "标题 > 小节 B" in paths
    assert sections[0].path == "标题"


def test_parent_child_children_link_to_parent():
    parents, children = parent_child_split(SAMPLE, "doc", child_size=60, overlap=10)

    assert len(parents) == 3
    assert children
    for c in children:
        assert c.parent_id is not None
        assert any(p.id == c.parent_id for p in parents)
    # 每个子块都有 section 路径元数据
    assert all(c.section for c in children)


def test_long_code_block_is_resplit_with_balanced_fences():
    body = "\n".join(f"line_{i} = {i}" for i in range(60))
    doc = f"# Code\n\n```python\n{body}\n```\n"

    parents, children = parent_child_split(doc, "doc", child_size=200, overlap=0)

    code_children = [c for c in children if c.text.startswith("```python")]
    assert len(code_children) > 1
    for c in code_children:
        assert c.text.count("```") % 2 == 0, c.text
    assert "line_0" in code_children[0].text


def test_paragraphs_keeps_code_block_intact():
    paras = _paragraphs(SAMPLE)
    # 第一个代码块（含内部 "# 这不是标题"）作为一个整段，没有被空行切碎
    code_paras = [p for p in paras if "# 这不是标题" in p]
    assert len(code_paras) == 1
    assert "```python" in code_paras[0]


def test_wrong_heading_inside_code_fence_is_not_a_section():
    # 不判断 in_fence 的后果：代码注释 `# 这不是标题` 会被当成一级标题，
    # 节路径被污染成「标题 > 这不是标题」，块也从这里被冤枉劈开
    sections = iter_sections(SAMPLE)
    assert all(s.path != "标题 > 这不是标题" for s in sections)


def test_merge_small_chunks_into_previous_same_section():
    big1 = Chunk("doc#c1", "doc", "Sec > A", "x" * 300, 0, 300)
    small = Chunk("doc#c2", "doc", "Sec > A", "tiny", 300, 304)
    big2 = Chunk("doc#c3", "doc", "Sec > A", "y" * 300, 400, 700)

    out = merge_small_chunks([big1, small, big2], min_len=80, max_len=400)

    assert len(out) == 2
    assert out[0].id == "doc#c1"
    assert "tiny" in out[0].text
    assert len(out[0].text) == 300 + 2 + 4
    assert out[0].end == 304
    assert out[1].id == "doc#c3"


def test_merge_small_chunks_keeps_small_when_oversize():
    big = Chunk("doc#c1", "doc", "Sec", "x" * 398, 0, 398)
    small = Chunk("doc#c2", "doc", "Sec", "tiny", 398, 402)

    out = merge_small_chunks([big, small], min_len=80, max_len=400)

    assert len(out) == 2
    assert out[1].text == "tiny"


def test_merge_small_chunks_does_not_cross_sections():
    big = Chunk("doc#c1", "doc", "Sec > A", "x" * 300, 0, 300)
    small = Chunk("doc#c2", "doc", "Sec > B", "tiny", 300, 304)

    out = merge_small_chunks([big, small], min_len=80, max_len=400)

    assert len(out) == 2
    assert out[1].text == "tiny"
