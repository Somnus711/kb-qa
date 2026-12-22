"""配置层测试：验证多个模型提供方的读取与选择。"""

import pytest

from app import config
from app.config import Settings, UnknownProviderError


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    """隔离本机 .env 和环境变量，避免测试被开发机配置影响。"""
    monkeypatch.setattr(config, "load_dotenv", lambda: None)
    for name in [
        "LLM_PROVIDER",
        "LLM_BASE_URL",
        "LLM_MODEL",
        "DEEPSEEK_API_KEY",
        "DEEPSEEK_BASE_URL",
        "DEEPSEEK_MODEL",
        "MAGPIE_API_KEY",
        "MAGPIE_BASE_URL",
        "MAGPIE_MODEL",
    ]:
        monkeypatch.delenv(name, raising=False)


def test_reads_deepseek_and_magpie_providers(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "ds-key")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-chat")
    monkeypatch.setenv("MAGPIE_API_KEY", "mg-key")
    monkeypatch.setenv("MAGPIE_BASE_URL", "https://magpie.example.com/v1")
    monkeypatch.setenv("MAGPIE_MODEL", "qwen-max")

    s = Settings.from_env()

    assert s.get_provider().model == "deepseek-chat"
    assert s.get_provider("deepseek").api_key == "ds-key"
    assert s.get_provider("magpie").api_key == "mg-key"
    assert s.get_provider("magpie").base_url == "https://magpie.example.com/v1"
    assert s.get_provider("magpie").model == "qwen-max"


def test_legacy_llm_vars_still_configure_deepseek(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "magpie")
    monkeypatch.setenv("LLM_BASE_URL", "https://proxy.example.com/v1")
    monkeypatch.setenv("LLM_MODEL", "my-model")

    s = Settings.from_env()

    assert s.provider == "magpie"
    assert s.get_provider() is s.get_provider("magpie")
    assert s.get_provider("deepseek").base_url == "https://proxy.example.com/v1"
    assert s.get_provider("deepseek").model == "my-model"


def test_unknown_provider_raises():
    s = Settings(providers={"deepseek": None})  # type: ignore[arg-type]

    with pytest.raises(UnknownProviderError):
        s.get_provider("nope")
