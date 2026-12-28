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

## 目录

```
kb-qa/
├── app/
│   ├── main.py             # 服务入口、路由、访问日志中间件
│   ├── config.py           # 环境变量与提供方配置
│   ├── llm.py              # 模型调用层（重试、限流、流式）
│   ├── embeddings.py       # HTTP embedding 客户端（OpenAI 兼容 /embeddings）
│   ├── local_embeddings.py # 本地 embedding：fastembed + ONNX（bge-small-zh-v1.5）
│   ├── embedding_backend.py# 按 EMBEDDING_BACKEND 选 local / http
│   ├── vectorstore.py      # sqlite-vec：build_index / search / search_diverse / parent_text
│   ├── rag.py              # D8：rerank / 上下文拼装 / 带引用回答 / 引用校验 / 拒答
│   ├── chunking.py         # 文档切分：fixed / heading / parent_child 三种策略
│   ├── structured.py       # 结构化输出闭环（schema + 校验 + 回喂修复）
│   ├── logging_conf.py     # 日志配置
│   └── models.py           # pydantic 数据契约
├── scripts/
│   ├── chunk_lab.py        # 切分策略对比实验
│   ├── build_index.py      # D7：embedding + sqlite-vec 建库（幂等）
│   ├── retrieval_lab.py    # D7：检索对比实验
│   └── ask_lab.py          # D8：rerank + 引用 + 拒答实验
├── tests/
│   ├── test_health.py / test_echo.py / test_chat_api.py / test_config.py
│   ├── test_llm.py / test_structured.py / test_chunking.py
│   ├── test_embeddings.py / test_vectorstore.py
│   └── test_rag.py
├── data/                  # 本地向量库与模型缓存，不进 git（data/kb.sqlite3、data/models/）
├── requirements.txt
└── .venv/                 # 虚拟环境，不进 git
```
