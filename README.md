# KB-QA Service

项目 A（知识库问答 RAG）的服务骨架。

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

## 目录

```
kb-qa/
├── app/
│   ├── main.py          # 服务入口、路由、访问日志中间件
│   ├── config.py        # 环境变量与提供方配置
│   ├── llm.py           # 模型调用层（重试、限流、流式）
│   ├── chunking.py      # 文档切分：fixed / heading / parent_child 三种策略
│   ├── logging_conf.py  # 日志配置
│   └── models.py        # pydantic 数据契约
├── scripts/
│   └── chunk_lab.py     # 切分策略对比实验
├── tests/
│   ├── test_health.py
│   ├── test_echo.py
│   ├── test_chat_api.py
│   ├── test_config.py
│   ├── test_llm.py
│   └── test_chunking.py
├── requirements.txt
└── .venv/            # 虚拟环境，不进 git
```
