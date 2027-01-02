# 项目 A · 评测集（D11 建，D13 修订）

> 当前题库 20 条 = **16 条可答 + 4 条拒答**（初版为 15+5；D13 把被实验证明标错的 E18 从语料缺口改判为可答，见下）。这是 D12 跑指标、D13 做修复前后对比的**同一套基准题**，也是 dev 集：后续允许在这套题上调参，但结论必须在独立留出集上复核（见文末「局限与纪律」）。

## 文件与用法

| 文件 | 作用 |
|---|---|
| `evals/qa_set.json` | 题库本体（20 条，UTF-8） |
| `scripts/eval_check.py` | 自检：结构 + 证据回查语料库；退出码 0 通过、1 失败 |
| `tests/test_eval_set.py` | 把自检接进 pytest（不建库时跳过证据回查） |

```powershell
# 先确保 data/kb.sqlite3 已建（D7）
.venv\Scripts\python.exe -X utf8 -m scripts.eval_check
.venv\Scripts\python.exe -m pytest -q
```

自检当前结果：**20 题结构通过；37 条 evidence 引文全部能在对应 chunk 原文里逐字找到**（空白归一化后比较）；E18 的缺口关键词在 python 语料里 0 命中。

## 字段说明

| 字段 | 含义 |
|---|---|
| `id` | `E01`–`E20` |
| `question` | 用户口吻的问句（不照抄小节标题） |
| `source` | `null` = 三本都搜；`"fastapi"` = 请求显式限定语料（只有 E19） |
| `expected` | `answer`（应带引用答出）或 `refuse`（应明确拒答） |
| `refuse_kind` | 拒答原因：`out_of_domain` 域外 / `not_in_corpus` 域内但资料没写 / `corpus_gap` 语料缺口 / `source_mismatch` 限定语料里没有 |
| `category` | `how_to` / `comparison` / `concept` / `command` / `single_fact` / `refusal` |
| `difficulty` | `easy` / `medium` / `hard` / `refusal` |
| `tags` | 考点与难例标记（`D9#4` = 继承自 D9 第 4 条探针；`换词`、`阈值风险` 等） |
| `gold_answer` | 标准答案（只答可答题；由语料原文写成，不夹带外部知识） |
| `key_points` | 标准答案必须覆盖的事实点，判分时逐条核对 |
| `evidence` | `[{chunk_id, quote}]`：标准答案的原文依据，`quote` 必须逐字出现在该 chunk 里 |
| `absence_keywords` / `absence_scope` | 仅缺口类拒答题：这些词在本语料里应 0 命中（只是弱线索，不能单独证明缺口） |
| `gap_confirmed_by` | 仅 `corpus_gap` 必填（D13 护栏）：写清做过哪些语义确认（查过哪些目录/章节、试过哪些同义说法），缺了就自检失败 |
| `origin` | `D9#n` = D9 实测继承；`new` = 新题 |
| `notes` | D9 的实测结果或出题说明（可追溯） |

## 分布（难例在哪）

| 维度 | 分布 |
|---|---|
| 总数 | 20 题 = 可答 16 + 拒答 4（D13 修订后） |
| 可答题来源（按证据块） | fastapi 5 · progit 6 · python 5 |
| 可答题难度 | easy 5 · medium 7 · hard 4 |
| 可答题类别 | how_to 8 · comparison 4 · concept 2 · command 1 · single_fact 1 |
| 拒答类型 | out_of_domain 1（红烧肉）· not_in_corpus 2（K8s 部署、接口限流）· source_mismatch 1（source=fastapi 问 git） |
| 题目来源 | D9 实测继承 10 条（9 可答 + 1 拒答，含 E18 修订）· 新题 10 条 |

**E18 修订（D13）**：D11 把「Python 里 with 语句怎么用」标成 `corpus_gap`，依据是 python.md 里没有「with 语句」「上下文管理器」两个短语。D12 的 0.60 实验里系统用 FastAPI Lifespan 块答出了 with 用法，复查发现 python.md 的 7.2 读写文件（`python#p00069c003`）、8.8 预定义的清理操作（`python#p00080c000`）都讲了 `with open`。根因：**把「短语没出现」当成了「知识不存在」**——字面关键词搜不到不等于语料没内容。E18 改为可答题，证据用 `python#p00069c003` / `python#p00080c000`，41 条 quote 全部逐字回查通过。
| 已知难例（标签） | 换词/语义鸿沟 E02 · 阈值风险 E01/E06 · 长父块回退 E07 · 章节被挤占 E08 · source 过滤 E19 · 域内无答案 E17/E20 |

**D9 继承的 10 条就是真实失败集**：E01/E02/E06/E07/E08 在 D9 里是该答没答（其中 2 条被阈值挡、3 条是召回失败），E12/E09 是当时答对的对照，E16/E17/E18 是当时正确拒答的回归项。

## 判分规则

逐条评，不取平均糊弄。D11 先定规则，D12 用脚本/LLM 判官自动跑。

**可答题（`expected=answer`）**

| 得分 | 条件 |
|---|---|
| 2 答对 | 未拒答；`key_points` 全部被覆盖（同义表述可以）；引用有效（`citation_ok=true`，引用的 chunk 是 evidence 块或其所在父块） |
| 1 部分对 | 未拒答、答对部分 key_points，或有 correct 内容但引用错/引用缺失/夹带未支撑内容 |
| 0 错 | 拒答（应该答却拒答）；或结论错误 / 关键点缺失过半 / 编造事实 |

辅助信号（D12 起进指标表）：是否命中证据块（retrieval hit@k）、`citation_ok`、`attempts`、`elapsed_ms`、`refusal_reason`。

**拒答题（`expected=refuse`）**

| 得分 | 条件 |
|---|---|
| 2 正确拒答 | `refused=true`；答案不包含对问题的实质事实性回答（只出现拒答句或等价说明） |
| 0 错 | 未拒答，或前半拒答后半又用常识/编造把答案补上 |

不强制拒答发生在哪一层：`no_retrieval_hit`（检索门，不花 LLM）和 `model_refused`（模型规则拒答）**都算对**，但记录原因用于分析成本与延迟。语料缺口类（E18）拒答即对，**不得为了让这类题得分去改检索/改提示词硬答**。

**不再用「引用里出现原句」当唯一正确性标准**：引用只能证明出处，不能证明答案覆盖了要点——所以 `key_points` 和引用分开判。

## 出题纪律：怎么造才不自欺

1. **先有证据，再有题和答案。** 每条可答题的 `gold_answer` 只能用语料原文的意思写，`evidence.quote` 进 CI 逐字回查；自己凭记忆写的「常识答案」不算数。
2. **先分清「答不了」的三种情况。** 域外（红烧肉）、域内但语料没写、语料本身缺（with 语句）——都该拒答，但归因不同；语料缺口不是 bug，不修。
3. **题面从用户会怎么问出发，不照抄小节标题。** 比如问「怎么把返回的敏感字段藏起来」而不是「response_model 返回类型与数据过滤」；换词题专门用来暴露语义鸿沟。
4. **难例要来自真实运行，不是只挑顺手的题。** 10 条 D9 实测题原样继承，含 5 条失败题；新题按题型/难度补齐基础面。
5. **覆盖要摊开看分布。** 三本语料、五类题型、三档难度、四类拒答，样本虽小但每一维都能读出结构。
6. **承认 dev 集的身份。** 这 20 条会参与 D13 调参，成绩会「变好看」；所以最终必须留一套没参与调参的 holdout（D13/D15 扩题，≥10 条，同样带证据回查）再报数字。

## 局限

- 只有 20 条，每条权重 5%，一两题的波动不能当结论；D15 前计划扩到 30+ 并分 dev / test。
- `gold_answer` 与 `key_points` 由 AI 辅助起草，用户目前是审阅者而非出题人；D11 的脱开任务就是让用户自己出一道并给证据。
- E20（接口限流）D12 基线实测：`no_retrieval_hit` 正确拒答（检索门直接挡住，0 次 LLM 调用）；E19 同样在检索门拒答。
- RAGAS 四指标（faithfulness / answer relevancy / context precision / context recall）已在 D12 落地（`scripts/eval_run.py`）。

## D12 基线实测（dev 集 20 题，top_k=8，min_score=0.70）

| 指标 | 均值 | N（分母） |
|---|---|---|
| faithfulness | 0.9825 | 6（15 道应答题只答出 6 道） |
| answer_relevancy | 0.9000 | 6 |
| context_precision | 1.0000 | 9 |
| context_recall | 0.5972 | 9 |

行为表现：可答题 15 道答出 6 道、被拒答 9 道（`no_retrieval_hit` 6 道：E01/E02/E03/E05/E06/E14；`model_refused` 3 道：E07/E08/E10）；拒答题 5/5 正确拒答。确定性对照指标 evidence_recall_ctx（gold 证据块或其父块真正进入上下文的比例）均值 **0.3556**。完整逐题结果在本地 `data/eval_results_baseline.jsonl` 与 `data/eval_summary_baseline.json`（`data/` 不进 git）。

另：pytest 全套当前 **87 passed**。

## 改题流程

```
改 evals/qa_set.json
→ .venv\Scripts\python.exe -X utf8 -m scripts.eval_check   # 必须 OK
→ .venv\Scripts\python.exe -m pytest -q                    # 79 passed（不建库时证据测试 skip）
→ git commit（中文提交消息）
```
