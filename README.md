# KB-QA Service

项目 A（知识库问答 RAG）的工程实现：模型调用（重试/限流/SSE）、结构化输出闭环、父子切分、本地 embedding + sqlite-vec 检索。

## 环境

- Python 3.11（本机用 `py -3.11`）
- 依赖见 `requirements.txt`，装在项目内的 `.venv`，不动系统 Python

## 跑起来

```bash
# 1. 建虚拟环境（只需一次）
py -3.11 -m venv .venv

# 2. 装依赖
.venv\Scripts\python -m pip install -r requirements.txt

# 3. 起服务（改代码会自动重载）
.venv\Scripts\python -m uvicorn app.main:app --reload --port 8000

# 4. 另一个窗口验证
curl http://127.0.0.1:8000/health
```

浏览器打开 http://127.0.0.1:8000/docs 能看到自动生成的接口文档。

## 配置模型提供方

把 `.env.example` 复制成 `.env`，按需填写。目前支持两个 OpenAI 兼容协议的提供方：

- `deepseek`：DeepSeek 官方 API（`DEEPSEEK_API_KEY` / `DEEPSEEK_BASE_URL` / `DEEPSEEK_MODEL`）
- `magpie`：Magpie 代理（`MAGPIE_API_KEY` / `MAGPIE_BASE_URL` / `MAGPIE_MODEL`，`base_url` 按代理实际地址填写）

`LLM_PROVIDER` 决定不传 `provider` 时的默认提供方（`deepseek` 或 `magpie`）。
超时、重试、并发数两个提供方共用：`LLM_TIMEOUT` / `LLM_MAX_RETRIES` / `LLM_MAX_CONCURRENCY`。

## 接口

### `GET /health`

健康检查，返回服务状态与版本：

```json
{"status": "ok", "version": "0.1.0"}
```

### `GET /echo/{name}`

原样回显 `name` 并返回其长度，`name` 长度必须在 1–20 之间，超出返回 `422`：

```bash
curl http://127.0.0.1:8000/echo/hello
# {"echo":"hello","length":5}
```

### `POST /chat`

非流式聊天。请求体除了 `messages`，还可以可选传 `provider` 和 `model` 指定用哪个提供方的哪个模型，传 `temperature`（0–2）控制采样温度；不传则使用上游默认值：

```bash
# 用默认提供方（LLM_PROVIDER）的默认模型
curl -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" -d "{\"messages\":[{\"role\":\"user\",\"content\":\"你好\"}]}"

# 显式走 Magpie 代理，并覆盖模型名
curl -X POST http://127.0.0.1:8000/chat -H "Content-Type: application/json" -d "{\"messages\":[{\"role\":\"user\",\"content\":\"你好\"}],\"provider\":\"magpie\",\"model\":\"auto/qwen4-max\"}"
# {"reply":"...","model":"qwen-max"}
```

> Windows cmd 用双引号包 JSON，里面的双引号写成 `\"`；单引号在 cmd 里不是字符串定界符，会被当成 JSON 的一部分导致 `json_invalid`。

`POST /chat/stream` 接受同样的请求体，以 SSE 返回流式增量；未知 `provider` 返回 `400`，缺少对应提供方配置返回 `500`。

### `POST /ask`

RAG 问答：问题 → embedding → 向量检索 → LLM 重排 → 拼上下文 → 带引用回答（或拒答）。

请求体：

| 字段 | 类型 | 必填 | 说明 |
|---|---|---|---|
| `question` | string | 是 | 问题，1–500 字 |
| `top_k` | int | 否 | 向量召回条数（重排前），1–20，默认 8 |
| `source` | string | 否 | 限定语料：`fastapi` / `progit` / `python`；不传 = 全库 |

响应体：`question`、`answer`、`citations[]`（`index` / `source` / `section` / `snippet` / `score` / `chunk_id` / `parent_id`）、`refused`、`refusal_reason`（`no_retrieval_hit` / `no_context_budget` / `model_refused`）、`citation_ok`、`attempts`、`model`、`elapsed_ms`、`stage_ms`（`retrieve` / `rerank` / `context` / `generate`）。

```bash
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" -d "{\"question\":\"FastAPI 的 response_model 有什么作用？\"}"

# 限定只在 FastAPI 文档里检索
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" -d "{\"question\":\"response_model 有什么作用？\",\"source\":\"fastapi\"}"
```

状态码：`422` 入参不合法（空问题、`top_k` 越界）；`503` 向量库文件不存在（先跑 `scripts.build_index`）；上游模型错误透传（`429` 限流 / 其它 `502`）。

## 跑测试

```bash
.venv\Scripts\python -m pytest -v
```

## 文档切分对比

`app/chunking.py` 把 Markdown 文档切成可检索的块，提供三种策略：`fixed_split`（固定长度滑窗，基线）、`heading_split`（一节一块，带 section 路径元数据）、`parent_child_split`（父块=整节上下文，子块=节内段落级小窗）。实现里已处理：扫描标题跳过代码围栏、过长代码块按行重切并补齐围栏、overlap 从句尾取，避免切出不成对的围栏块。

`scripts/chunk_lab.py` 在语料上对比这三种策略，统计块长分布、围栏断裂、section 覆盖率和词面检索命中@3：

```bash
.venv\Scripts\python -m scripts.chunk_lab
```

切分时会先合并同一 section 内的过小块（`merge_small_chunks`），合并不上的碎片再按长度过滤（`filter_chunks`），避免导航栏等碎片灌水检索。

## 向量库与检索（D7）

切分口径与 D6 一致（`parent_child`：子块 400 字检索，父块整节留作上下文）。向量库用 `sqlite-vec`（表 `chunks` / `parents` / 虚拟表 `vec_chunks`），库文件默认 `data/kb.sqlite3`（已 gitignore）。

embedding 后端由 `EMBEDDING_BACKEND` 选择：

- `local`（默认）：fastembed + ONNX Runtime，模型 `BAAI/bge-small-zh-v1.5`（512 维），首次运行经 hf-mirror 下载约 95MB 到 `data/models/`；免费、可离线（`EMBEDDING_LOCAL_ONLY=1`）
- `http`：OpenAI 兼容 `/embeddings`（`EMBEDDING_*` 环境变量）。实测 `chatbox-ai/text-embedding-3-small`（1536 维）跑到 1,088 / 11,539 块时 429 `token_quota_exhausted`，opencode-zen 12 个模型全部 403/401，故默认改为 local；http 客户端与测试仍保留作备用/对照

```bash
# 建库（幂等：内容没变时第二次跑 embedded=0；改了某个块只重嵌那一块；逐批提交可断点续跑）
.venv\Scripts\python -m scripts.build_index

# 检索实验：词面 vs 向量、top-k 扫描、阈值扫描、source 元数据过滤、子块 vs 父块字符数
.venv\Scripts\python -m scripts.retrieval_lab
```

`app/vectorstore.py` 的 `search(conn, query_vec, top_k=8, min_score=None, source=None)`：score = 1 − cosine distance，越大越相似；`source` 在 vec0 的 KNN 内直接过滤（先过滤再选邻居）；`min_score` 在 top-k 之后过滤、不足不回填。D7 实测（11,539 子块）：向量 hit@3 = 5/6，top-1 = 4/6、top-5 = 6/6；应答题 top-1 最低 0.729，无关题 top-1 最高 0.683（React），简单直白无关题只有 0.35–0.48。

`search_diverse(conn, query_vec, top_k=8, min_score=None, source=None, max_per_parent=1)` 按父块去重：先取 `top_k * 4` 个候选，同一父块最多保留 `max_per_parent` 条分数最高的，再去重截到 `top_k`，避免同一节的多个子块占满 top-k。

## 生成、引用与拒答（D8）

`app/rag.py` 把「检索 → 重排 → 拼上下文 → 带引用回答 → 引用校验 / 拒答」串成 `answer_question(...)`：

- **rerank**：`llm_rerank` 让模型给候选打 0–10 分并排序（`structured_call` + 校验，失败降级回原顺序）；之后只取前 `rerank_top_n=5` 条
- **上下文拼装**：`build_context` 给每块编号 `[n]`；父块整节 ≤ `per_block_max=2500` 字就用父块，否则退回命中的子块；同一父块只出现一次；总预算 `max_chars=6000`
- **限定上下文 + 要求引用**：system prompt 规定只用【资料】、每条事实性陈述标 `[n]`、资料不足只输出 `资料中没有找到相关内容`
- **引用校验**：`verify_citations` 检查编号越界 / 漏标引用，不合格把原回答与错误回喂让它重写（默认最多 1 次）；`citations` 只返回回答里真正引用到的块（source / section / snippet / score / chunk_id / parent_id）
- **拒答两层**：检索 0 条命中（默认 `min_score=0.70`）→ 不调用 LLM 直接拒答；过了检索但资料答不了 → 模型按规则拒答。`RAGResult.refusal_reason` 记 `no_retrieval_hit` / `no_context_budget` / `model_refused`
- **限定语料**：`answer_question(..., source="fastapi")` 把 `source` 透传给 `search`，只在指定来源的块里检索（默认 `None` = 全库）

```bash
# 全部：rerank 对比 + 3 题端到端 + 4 道拒答题（5 次 LLM 答题 + 6 次重排，实测约 1–2 分钟）
.venv\Scripts\python -m scripts.ask_lab

# 只跑 rerank 对比（便宜，约 30 秒）
.venv\Scripts\python -m scripts.ask_lab rerank
```

D8 实测（bge-small-zh + magpie，min_score=0.70）：rerank 把「response_model 过滤」那题的真锚点从第 5 名提到第 1，hit@3 4/6 → 5/6（hit@1 仍 4/6，平均多花约 2.5s）；3 道应答题全部带合法引用（引用检查 3/3、snippet 原文核对 3/3）；拒答：天气 / Kubernetes 在检索门被挡（0 次 LLM 调用，<50ms），「rebase 默认合并策略」「rebase 与 merge 谁快」检索过线但资料无答案，模型均拒答（2/2）。

## 项目 A v1：`POST /ask` 与 bad case 归因（D9）

- `POST /ask` 把 D8 的 `answer_question` 接到 HTTP：`app/main.py` 新增 `get_rag_conn`（`KB_DB_PATH` 或 `data/kb.sqlite3`，`check_same_thread=False` 复用连接）与 `get_embedder`（懒加载本地 bge 模型）；`AskIn / CitationOut / AskOut` 在 `app/models.py`。
- 端到端实测（uvicorn 127.0.0.1:8000）：response_model 那题答出 529 字 + 3 条带编号引用、`citation_ok=true`、`attempts=1`、约 7.3 秒（retrieve 46.5 / rerank 3390.7 / generate 3861.1ms）；`source=fastapi` 下问 git 问题被检索门拒答（`no_retrieval_hit`，42.6ms，0 次 LLM 调用）；`红烧肉怎么做？` 同样在检索门拒答（48.2ms）；空问题返回 `422`。
- `scripts/badcase_lab.py` 对运行中的 `/ask` 跑 10 条手工探针，结果落 `data/bad_cases.json`：4 条符合预期（Q3、Q6 答对，Q9、Q10 正确拒答），6 条不符合预期。实际分布：答 2 条（Q3、Q6）、检索门拒答 5 条（Q1、Q4、Q5、Q8、Q10）、模型拒答 3 条（Q2、Q7、Q9）。
- **归因（6 条不符）**：① 阈值过严挡住真块 2 条——Q4 真块「查询参数和字符串校验 > 在 `q` 的 `Annotated` 中添加 `Query`」0.657 分排第 5、Q5「Pro Git 谁写的」真块 0.575 分排第 1，都低于 `min_score=0.70`；② 召回失败（真块 top-50 都没进）3 条——Q1 换词「敏感字段藏起来」top-1 被 git 凭证存储（0.623）抢走，Q2 含三参数示例的 3.6 节没有召回（top-1 是 7.13「替换」节 0.741，父块 5432 字超 `per_block_max=2500` 后退回子块，只讲 `--onto` 一个参数的来历），Q7 的「变基 vs. 合并」节（691 字）没召回（top-8 被 9.1「客户端」节占满，top-1 0.752，`search_diverse` 也救不回）；③ 语料缺口 1 条——Q8「Python 里 with 语句怎么用」在 python.md 里没有对应章节（`with 语句` / `上下文管理器` 0 命中），题目本身应换。Q2、Q7 都过了阈值但上下文没有答案 → **一个全局阈值分不清「分数高但没答案」和「分数低但有答案」**。
- 已知未做（留给 v2 / D13）：`/ask/stream` 流式、阈值扫描 / 关键词+向量混合召回 / 换 embedding 的指标对比（20 条评测集与 RAGAS 基线已在 D11/D12 落地）。

## 评估集（D11）

- `evals/qa_set.json`：**20 条问答对 = 16 可答 + 4 拒答（D13 修订后）**。可答题来源 fastapi 5 / progit 6 / python 5。D11 初版是 15+5，D13 修订了 E18：原标「语料缺口」被阈值实验推翻（python.md 7.2 读写文件、8.8 预定义清理操作都讲了 `with open`），改标可答题；`corpus_gap` 类题目现在必须填 `gap_confirmed_by` 说明语义确认过程，不能只靠关键词 0 命中。
- 每条可答题带 `gold_answer`、`key_points`、`evidence`（`chunk_id` + 原文逐字 `quote`）；拒答题带 `refuse_kind`。设计说明与判分规则见 `evals/README.md`。
- `scripts/eval_check.py`：结构校验 + 证据回查语料库（37 条 quote 全部在对应 chunk 原文里逐字命中；E18 用 `absence_keywords` 在 python 语料里反向确认缺口）。`tests/test_eval_set.py` 接进 pytest → D12 后 **87 passed**（含 `test_eval_metrics.py` 8 例）。
- 判分：可答题看 `key_points` 覆盖 + 引用是否有效；拒答题看 `refused=true` 且没有编造事实，`no_retrieval_hit` / `model_refused` 两层都算对。这套是 dev 集，D13 调参后的结论要在独立留出集上复核。

## RAGAS 四指标基线（D12）

- 实现：`app/eval_metrics.py`（自写 LLM 判官 + precision@k 公式，不依赖 ragas 包）+ `scripts/eval_run.py`（跑题、落 JSONL、汇总均值与分母 N；支持 `--tag`、`--min-score`、`--top-k`、`--no-rerank` 做调参前后对比，可断点续跑）。
- 跑法：

```powershell
# 基线（默认 top_k=8, min_score=0.70, 开 rerank）
.venv\Scripts\python.exe -X utf8 -m scripts.eval_run --tag baseline --concurrency 3
# 调参对比：比如把阈值降到 0.60（结果写进 data/eval_summary_low_threshold.json）
.venv\Scripts\python.exe -X utf8 -m scripts.eval_run --tag low_threshold --min-score 0.60 --concurrency 3
```

- 基线结果（dev 集 20 题，top_k=8，min_score=0.70，LLM=magpie group/never-stuck，judge 同模型）：

| 指标 | 均值 | 计入分母的样本 N | 说明 |
|---|---|---|---|
| faithfulness | 0.9825 | 6 | 只评了「答出答案」的 6 题（15 道应答题里 9 道被拒答，不计入） |
| answer_relevancy | 0.9000 | 6 | 同上，分母只有 6 |
| context_precision | 1.0000 | 9 | 评了有标准答案且上下文非空的 9 题（含 3 道模型拒答题）；E10 相关≠够用 |
| context_recall | 0.5972 | 9 | 标准答案要点只有约 60% 能由上下文推出 |

- **诊断对照**：gold 证据块真实进入上下文的比率 evidence_recall_ctx 只有 **0.3556**（远低于 judge 的 context_recall 0.5972）；可答题 15 道只答出 6 道（6 道 no_retrieval_hit 检索门挡死、3 道 model_refused），拒答题 5/5 正确拒答；行为符合率 11/20。
- **结论**：不能拿「faithfulness 0.98」说系统好——它是幸存者偏差（答不上来的全拒答了）。问题在检索层：阈值 0.70 过严 + 召回不足（context_recall 0.60），D13 用同一脚本做修复前后对比。

### 阈值对照：0.70 → 0.60（同批 20 题）

| 指标 | 0.70 | 0.60 |
|---|---|---|
| 应答题答出数 | 6/15 | **10/15** |
| faithfulness | 0.9825 (N=6) | 1.0000 (N=11) |
| answer_relevancy | 0.9000 (N=6) | 0.9245 (N=11) |
| context_precision | 1.0000 (N=9) | 0.8571 (N=14) |
| context_recall | 0.5972 (N=9) | 0.5967 (N=13) |
| 相关块占比 | 0.822 | 0.593 |
| gold 证据块进上下文 | 0.356 | 0.456 |
| 正确拒答 | 5/5 | **4/5（E18 泄漏）** |

读法：降阈值确实把 E01 / E03 / E05 / E10 的真块捞回来了（E01 的证据块召回 0 → 1.0，答案 4 个指标全 1.0），代价是 context_precision 从 1.0 掉到 0.85、相关块占比掉到 0.56、并且让本该拒答的 E18 泄漏。**faithfulness 从 0.98 升到 1.00 不代表系统变好**——只是分母从 6 换成 10 的另一批题。另外这次跑还暴露一个评测集自身的 bug：E18 标成「语料缺口」其实不成立（python.md 的 7.2 读写文件、8.8 预定义清理操作里都有 `with open(...)` 用法，`absence_keywords` 只做字面短语匹配会误判），D13 要先修评测集再重跑基线。E11 那次因上游连接失败整题丢失（已给评测脚本加整题重试 `--retries`、`error_ids` 单列、`--summarize-only`，重跑后补回：答出数 9 → 10）。

## 归因与回归：混合检索修复（D13）

- 混合检索 `app/lexical.py`：`BM25Index`（中英文混合分词：英文按标识符切，中文用 2 字滑窗 bigram；章节名额外计入词频）+ `rrf_fuse`（Reciprocal Rank Fusion，`score = Σ 1/(k+rank)`，k=60）融合向量路与词面路名次。入口 `search_hybrid`，`answer_question` / `eval_run` 通过 `retrieval="hybrid"` 开启。
- 设计取舍：混合模式**不走 `min_score` 向量分硬门**（向量分阈值是向量路的尺子，词面捞回来的低向量分真块不该被同一把尺子再砍一遍），拒答交给后面的 rerank 与模型拒答。词面独有块用 numpy 从 `vec_chunks` 补算真实向量分，只用于展示。
- 对比工具：`scripts/compare_runs.py`（`python -m scripts.compare_runs v2_base v2_hybrid` 直接输出前后对照表与变好/变差清单）。

跑法：

```powershell
.venv\Scripts\python.exe -X utf8 -m scripts.eval_run --tag v2_base --concurrency 3
.venv\Scripts\python.exe -X utf8 -m scripts.eval_run --tag v2_hybrid --retrieval hybrid --concurrency 3
.venv\Scripts\python.exe -X utf8 -m scripts.compare_runs v2_base v2_hybrid
```

### 修复前后对比（修订后的同一批 20 题：16 可答 + 4 拒答）

| 指标 | 纯向量 v2_base | 混合检索 v2_hybrid |
|---|---|---|
| 应答题答出 | 6/16 | **15/16** |
| 正确拒答 | 4/4 | **4/4（未退化）** |
| faithfulness | 1.000 (N=6) | **1.000 (N=15)** |
| answer_relevancy | 0.842 (N=6) | **0.957 (N=15)** |
| context_precision | 0.889 (N=9) | **0.984 (N=16)** |
| context_recall | 0.611 (N=9) | **0.834 (N=16)** |
| gold 证据块进上下文（确定性，不经 LLM） | 0.333 | **0.646** |
| 平均耗时 | 2763ms | **11334ms** |

变好 9 题（E01/E02/E03/E05/E06/E07/E10/E14/E18），变差 **0 题**。这次 `faithfulness` 在分母从 6 涨到 15 的情况下仍是 1.0，和单纯降阈值的「数字变好看但拒答失守」不同，说明**召回质量真的提升、生成侧没接住幻觉负担**。

### 代价与残留

- **代价是延迟与调用成本**：平均耗时 2.8s → 11.3s。主因是「答出来的题从 6 变 15」（本来 33ms 直接拒答的题现在要走 rerank+生成），以及**检索门让位后拒答变贵了**：红烧肉从 `no_retrieval_hit`（33ms、0 次 LLM）变成 `model_refused`（11004ms、完整走完 LLM）。剥离混杂看同样答出的题：E13 2.1s→2.7s、E15 7.9s→5.3s、E12 5.6s→6.6s，说明耗时上涨大半是结构变化，不是模型本身变慢。下一步优化方向：给混合检索保留一个「明显无关才挡」的低阈值底门（如向量分 < 0.40 直接拒答），找回红烧肉这类域外题的低延迟拒答。
- **残留唯一失败 E08（merge vs rebase）**：召回的 5 块不是「3.6 变基 > 变基 vs. 合并」（`progit#p00125`）那一节，模型拒答。离线验证：把问题改成中文「变基 和 合并 有什么区别」后，混合检索**第 1 名就命中目标节**；而简单把中英文都塞进 query（`git merge 合并 和 git rebase 变基 区别`）反而搜不到（token 被稀释）。归因：**查询中英文术语与语料中文术语不一致**（用户在中间态语言提问），下一步用查询改写（术语归一）解决。

### 消融实验：关掉 rerank（`--no-rerank`，同批 20 题，混合检索）

| 指标 | v2_hybrid（开 rerank） | v2_hybrid_norerank |
|---|---|---|
| 应答题答出 | **15/16** | 12/16 |
| 正确拒答 | 4/4 | 4/4 |
| faithfulness | 1.000 (N=15) | 1.000 (N=12) |
| answer_relevancy | 0.957 (N=15) | 0.943 (N=12) |
| context_precision | 0.984 (N=16) | 0.817 (N=16) |
| context_recall | 0.834 (N=16) | 0.664 (N=16) |
| gold 证据块进上下文（确定性） | 0.646 | 0.521 |
| 平均耗时 | 11334ms | 3593ms |

结论：rerank 不是可有可无的。关掉后 E02 / E03 / E07 三题从答出变成 `model_refused`，precision 0.984→0.817、recall 0.834→0.664。关键细节：两轮的 `evidence_recall_topk`（候选池 top-8 里有没有 gold 证据块）都是 0.646——**rerank 不改「召回池里有没有」，改的是「从 8 个候选里挑哪 5 个进上下文、按什么顺序」**（E07 的证据块在 top-8 候选里，但不在前 5）。代价是 rerank 平均每条约 6.2s，占 11.3s 的大头；值得，但也是后续换更便宜 rerank 模型的优化点。

## 目录

```
kb-qa/
├── evals/
│   ├── qa_set.json         # D11：20 条评测集（15 可答 + 5 拒答，带证据）
│   └── README.md           # 评测集说明、判分规则、出题纪律
├── app/
│   ├── eval_metrics.py     # D12：RAGAS 四指标判官与 precision@k 公式
│   ├── main.py             # 服务入口、路由、访问日志中间件
│   ├── config.py           # 环境变量与提供方配置
│   ├── llm.py              # 模型调用层（重试、限流、流式）
│   ├── embeddings.py       # HTTP embedding 客户端（OpenAI 兼容 /embeddings）
│   ├── local_embeddings.py # 本地 embedding：fastembed + ONNX（bge-small-zh-v1.5）
│   ├── embedding_backend.py# 按 EMBEDDING_BACKEND 选 local / http
│   ├── vectorstore.py      # sqlite-vec：build_index / search / search_diverse / parent_text
│   ├── lexical.py          # D13：BM25 词面检索 + RRF 混合召回
│   ├── rag.py              # D8：rerank / 上下文拼装 / 带引用回答 / 引用校验 / 拒答
│   ├── chunking.py         # 文档切分：fixed / heading / parent_child 三种策略
│   ├── structured.py       # 结构化输出闭环（schema + 校验 + 回喂修复）
│   ├── logging_conf.py     # 日志配置
│   └── models.py           # pydantic 数据契约（D9 新增 AskIn / CitationOut / AskOut）
├── scripts/
│   ├── chunk_lab.py        # 切分策略对比实验
│   ├── build_index.py      # D7：embedding + sqlite-vec 建库（幂等）
│   ├── retrieval_lab.py    # D7：检索对比实验
│   ├── ask_lab.py          # D8：rerank + 引用 + 拒答实验
│   ├── badcase_lab.py      # D9：对运行中的 /ask 跑 10 条手工 bad case 探针
│   ├── demo_ask.py         # D10：一次发 3 个 /ask 请求（正常问答 + 两条拒答）
│   ├── eval_check.py       # D11：评测集自检（结构 + 证据回查语料库）
│   ├── eval_run.py         # D12/D13：跑评测集 + RAGAS 四指标（支持 --retrieval hybrid）
│   └── compare_runs.py     # D13：两次评测的前后对比表
├── tests/
│   ├── test_health.py / test_echo.py / test_chat_api.py / test_config.py
│   ├── test_llm.py / test_structured.py / test_chunking.py
│   ├── test_embeddings.py / test_vectorstore.py
│   ├── test_rag.py
│   ├── test_eval_set.py / test_eval_metrics.py  # D11/D12：评测集自检（2 例）+ 指标公式与判官解析（8 例）
│   └── test_ask_api.py     # D9：POST /ask 接口测试（6 例）
├── data/                  # 本地向量库与模型缓存，不进 git（data/kb.sqlite3、data/models/）
├── requirements.txt
└── .venv/                 # 虚拟环境，不进 git
```
