# KB-QA Service

项目 A（知识库问答 RAG）的服务骨架。第 1 课只做工程基线：能起服务、有数据契约、有测试。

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

## 跑测试

```bash
.venv\Scripts\python -m pytest -v
```

## 目录

```
kb-qa/
├── app/
│   ├── main.py       # 服务入口、路由
│   └── models.py     # pydantic 数据契约
├── tests/
│   ├── test_health.py
│   └── test_echo.py
├── requirements.txt
└── .venv/            # 虚拟环境，不进 git
```
