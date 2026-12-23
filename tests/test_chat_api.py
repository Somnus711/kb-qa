"""接口层测试：把真实 LLMClient 换成一个假的上游，验证路由、状态码和 SSE 格式。"""

from fastapi.testclient import TestClient

from app import main


class FakeClient:
    model = "deepseek-chat"

    async def chat(self, messages, **params) -> str:
        self.last_params = params
        return "你好"

    async def stream_chat(self, messages, **params):
        self.last_params = params
        for chunk in ["你", "好"]:
            yield chunk


def _post_chat(client: TestClient, path: str):
    return client.post(
        path,
        json={"messages": [{"role": "user", "content": "hi"}]},
    )


def test_chat_endpoint(monkeypatch):
    monkeypatch.setattr(main, "_client", FakeClient())
    client = TestClient(main.app)
    resp = _post_chat(client, "/chat")
    assert resp.status_code == 200
    assert resp.json() == {"reply": "你好", "model": "deepseek-chat"}


def test_chat_endpoint_rejects_empty_messages(monkeypatch):
    monkeypatch.setattr(main, "_client", FakeClient())
    client = TestClient(main.app)
    resp = client.post("/chat", json={"messages": []})
    assert resp.status_code == 422


def test_chat_stream_endpoint_emits_sse(monkeypatch):
    monkeypatch.setattr(main, "_client", FakeClient())
    client = TestClient(main.app)
    resp = _post_chat(client, "/chat/stream")
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    data_lines = [l for l in resp.text.splitlines() if l.startswith("data:")]
    assert data_lines == [
        'data: {"delta": "你"}',
        'data: {"delta": "好"}',
        "data: [DONE]",
    ]


def test_chat_passes_temperature_when_given(monkeypatch):
    fake = FakeClient()
    monkeypatch.setattr(main, "_client", fake)
    client = TestClient(main.app)
    resp = client.post(
        "/chat",
        json={
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0.7,
        },
    )
    assert resp.status_code == 200
    assert fake.last_params == {"temperature": 0.7}


def test_chat_omits_temperature_when_not_given(monkeypatch):
    fake = FakeClient()
    monkeypatch.setattr(main, "_client", fake)
    client = TestClient(main.app)
    resp = _post_chat(client, "/chat")
    assert resp.status_code == 200
    assert fake.last_params == {}


def test_chat_rejects_out_of_range_temperature(monkeypatch):
    fake = FakeClient()
    monkeypatch.setattr(main, "_client", fake)
    client = TestClient(main.app)
    for value in [-0.1, 2.1]:
        resp = client.post(
            "/chat",
            json={
                "messages": [{"role": "user", "content": "hi"}],
                "temperature": value,
            },
        )
        assert resp.status_code == 422


def test_chat_passes_provider_and_model_to_client(monkeypatch):
    seen = {}

    class MagpieClient:
        model = "qwen-max"

        async def chat(self, messages, **params) -> str:
            return "来自 magpie"

    def fake_get_client(provider=None, model=None):
        seen["provider"] = provider
        seen["model"] = model
        return MagpieClient()

    monkeypatch.setattr(main, "get_client", fake_get_client)
    client = TestClient(main.app)
    resp = client.post(
        "/chat",
        json={
            "messages": [{"role": "user", "content": "hi"}],
            "provider": "magpie",
            "model": "qwen-max",
        },
    )

    assert resp.status_code == 200
    assert seen == {"provider": "magpie", "model": "qwen-max"}
    assert resp.json() == {"reply": "来自 magpie", "model": "qwen-max"}


def test_chat_unknown_provider_returns_400(monkeypatch):
    def fake_get_client(provider=None, model=None):
        raise main.UnknownProviderError("未知的模型提供方: nope")

    monkeypatch.setattr(main, "get_client", fake_get_client)
    client = TestClient(main.app)
    resp = client.post(
        "/chat",
        json={
            "messages": [{"role": "user", "content": "hi"}],
            "provider": "nope",
        },
    )
    assert resp.status_code == 400


def test_chat_upstream_error_with_status_returns_that_status(monkeypatch):
    class FailingClient(FakeClient):
        async def chat(self, messages, **params) -> str:
            raise main.LLMCallError("上游限流了", status=429)

    monkeypatch.setattr(main, "_client", FailingClient())
    client = TestClient(main.app)
    resp = _post_chat(client, "/chat")
    assert resp.status_code == 429
    assert resp.json() == {"detail": "上游限流了"}


def test_chat_upstream_error_without_status_returns_502(monkeypatch):
    class FailingClient(FakeClient):
        async def chat(self, messages, **params) -> str:
            raise main.LLMCallError("连接超时")

    monkeypatch.setattr(main, "_client", FailingClient())
    client = TestClient(main.app)
    resp = _post_chat(client, "/chat")
    assert resp.status_code == 502
    assert resp.json() == {"detail": "连接超时"}


def test_get_client_routes_to_magpie_and_caches_by_provider_model(monkeypatch):
    from app import config

    monkeypatch.setattr(config, "load_dotenv", lambda: None)
    for key in [
        "LLM_PROVIDER",
        "DEEPSEEK_API_KEY",
        "MAGPIE_API_KEY",
        "MAGPIE_BASE_URL",
        "MAGPIE_MODEL",
    ]:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("MAGPIE_API_KEY", "mg-key")
    monkeypatch.setenv("MAGPIE_BASE_URL", "https://magpie.example.com/v1")
    monkeypatch.setenv("MAGPIE_MODEL", "qwen-max")
    monkeypatch.setattr(main, "_client", None)
    monkeypatch.setattr(main, "_clients", {})

    built = []

    def fake_build(settings, provider, cfg, model):
        built.append((provider, cfg.base_url, model))
        fake = FakeClient()
        fake.model = model
        return fake

    monkeypatch.setattr(main, "_build_client", fake_build)

    c1 = main.get_client("magpie")
    c2 = main.get_client("magpie")
    c3 = main.get_client("magpie", "qwen-plus")

    assert c1 is c2
    assert c1 is not c3
    assert built == [
        ("magpie", "https://magpie.example.com/v1", "qwen-max"),
        ("magpie", "https://magpie.example.com/v1", "qwen-plus"),
    ]
