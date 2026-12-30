"""D10 演示：一次发 3 个 /ask 请求（不用在命令行里拼 JSON，避开 shell 引号/续行/编码问题）。

用法（先起服务）:
    .venv\\Scripts\\python.exe -m uvicorn app.main:app --port 8000
    .venv\\Scripts\\python.exe -X utf8 -m scripts.demo_ask
    .venv\\Scripts\\python.exe -X utf8 -m scripts.demo_ask --base-url http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import json
import sys
import time

import httpx

REQUESTS: list[tuple[str, dict[str, str]]] = [
    ("1) 正常问答：response_model 有什么作用", {"question": "FastAPI 的 response_model 有什么作用？"}),
    ("2) 检索门拒答：红烧肉怎么做", {"question": "红烧肉怎么做？"}),
    ("3) source 限定：在 fastapi 语料里问 git", {"question": "git 怎么修改最近一次提交的说明？", "source": "fastapi"}),
]


def main() -> int:
    parser = argparse.ArgumentParser(description="D10 演示：3 个 /ask 请求")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--timeout", type=float, default=120.0)
    args = parser.parse_args()

    ok = True
    with httpx.Client(timeout=args.timeout, trust_env=False) as client:
        for title, body in REQUESTS:
            print("=" * 72)
            print(title)
            print("request:", json.dumps(body, ensure_ascii=False))
            start = time.perf_counter()
            try:
                resp = client.post(f"{args.base_url}/ask", json=body)
            except httpx.HTTPError as exc:
                ok = False
                print(f"ERROR: 请求失败: {exc!r}")
                print("服务起了吗？先运行: .venv\\Scripts\\python.exe -m uvicorn app.main:app --port 8000")
                continue
            wall = (time.perf_counter() - start) * 1000
            print(f"http={resp.status_code} wall_ms={wall:.0f}")
            if resp.status_code != 200:
                ok = False
                print("body:", resp.text[:500])
                continue
            data = resp.json()
            print(
                f"refused={data['refused']} reason={data['refusal_reason']} "
                f"citations={len(data['citations'])} citation_ok={data['citation_ok']} "
                f"attempts={data['attempts']} elapsed_ms={data['elapsed_ms']}"
            )
            print("stage_ms:", data["stage_ms"])
            print("answer:", data["answer"])
            for c in data["citations"]:
                print(f"  [{c['index']}] {c['source']} | {c['section']} | {c['chunk_id']}")
    print("=" * 72)
    print("DONE" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
