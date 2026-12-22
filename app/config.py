"""服务配置。

所有可变项都走环境变量，本地开发放在项目根的 .env（已在 .gitignore 里）。
不引入 python-dotenv：解析 KEY=VALUE 只要十几行，不值得多一个依赖。

模型提供方（provider）可以有多个，目前支持：
- deepseek：DeepSeek 官方 API
- magpie：Magpie 代理（OpenAI 兼容协议）

每个提供方有自己的 key / base_url / model；协议一致，所以共用 LLMClient。
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = ROOT / ".env"


class UnknownProviderError(ValueError):
    """指定了不存在的模型提供方。"""


def load_dotenv(path: Path = ENV_FILE) -> None:
    """极简 .env 读取。已存在的环境变量优先，不覆盖。"""
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


@dataclass(frozen=True)
class ProviderConfig:
    """单个模型提供方的连接配置。"""

    api_key: str
    base_url: str
    model: str


@dataclass(frozen=True)
class Settings:
    provider: str = "deepseek"
    providers: dict[str, ProviderConfig] | None = None
    timeout: float = 30.0
    max_retries: int = 2
    max_concurrency: int = 4

    def get_provider(self, name: str | None = None) -> ProviderConfig:
        """按名字取提供方配置；不传名字用默认提供方。"""
        key = (name or self.provider).strip().lower()
        providers = self.providers or {}
        if key not in providers:
            options = ", ".join(sorted(providers)) or "无"
            raise UnknownProviderError(f"未知的模型提供方: {key}（可选: {options}）")
        return providers[key]

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()
        providers = {
            "deepseek": ProviderConfig(
                api_key=os.getenv("DEEPSEEK_API_KEY", ""),
                # 兼容旧的 LLM_BASE_URL / LLM_MODEL 写法
                base_url=os.getenv("DEEPSEEK_BASE_URL")
                or os.getenv("LLM_BASE_URL", "https://api.deepseek.com"),
                model=os.getenv("DEEPSEEK_MODEL") or os.getenv("LLM_MODEL", "deepseek-chat"),
            ),
            "magpie": ProviderConfig(
                api_key=os.getenv("MAGPIE_API_KEY", ""),
                base_url=os.getenv("MAGPIE_BASE_URL", ""),
                model=os.getenv("MAGPIE_MODEL", ""),
            ),
        }
        return cls(
            provider=os.getenv("LLM_PROVIDER", "deepseek").strip().lower(),
            providers=providers,
            timeout=float(os.getenv("LLM_TIMEOUT", "30")),
            max_retries=int(os.getenv("LLM_MAX_RETRIES", "2")),
            max_concurrency=int(os.getenv("LLM_MAX_CONCURRENCY", "4")),
        )
