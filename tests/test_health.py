"""对照 JUnit：一个 test_ 开头的函数就是一个用例，assert 就是断言。

TestClient 会直接调 ASGI app，不启真端口，所以测试跑得很快。
"""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_returns_200_and_ok():
    resp = client.get("/health")

    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_health_shape_is_exactly_two_fields():
    """契约测试：响应体字段多一个少一个都算破坏接口。"""
    body = client.get("/health").json()

    assert set(body.keys()) == {"status", "version"}


def test_health_version_matches_app():
    body = client.get("/health").json()

    assert body["version"] == app.version
