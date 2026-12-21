"""GET /echo/{name} 的接口测试。"""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_echo_returns_name_and_length():
    resp = client.get("/echo/hello")

    assert resp.status_code == 200
    assert resp.json() == {"echo": "hello", "length": 5}


def test_echo_shape_is_exactly_two_fields():
    body = client.get("/echo/hello").json()

    assert set(body.keys()) == {"echo", "length"}


def test_echo_accepts_boundary_lengths():
    for name in ("x", "x" * 20):
        resp = client.get("/echo/" + name)

        assert resp.status_code == 200
        assert resp.json() == {"echo": name, "length": len(name)}


def test_echo_too_long_returns_422():
    resp = client.get("/echo/" + "x" * 21)

    assert resp.status_code == 422
