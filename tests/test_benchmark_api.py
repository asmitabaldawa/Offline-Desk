import math

import pytest

import benchmarks
from benchmark_api import create_app


@pytest.fixture
def client(tmp_path):
    app = create_app(tmp_path / "benchmarks.db")
    app.config["TESTING"] = True
    return app.test_client()


def test_post_and_list_benchmarks(client):
    posted = client.post(
        "/api/benchmarks",
        json={
            "model": "intent-cnn",
            "metrics": {"accuracy": 0.91},
            "params": {"seed": 7},
        },
    )

    assert posted.status_code == 201
    assert posted.json["id"] == 1
    assert client.get("/api/benchmarks").json == [posted.json]


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {"model": "", "metrics": {"accuracy": 1}},
        {"model": "model", "metrics": {}},
        {"model": "model", "metrics": {"accuracy": True}},
        {"model": "model", "metrics": {"accuracy": math.inf}},
        {"model": "model", "metrics": {"accuracy": 1}, "params": []},
    ],
)
def test_post_rejects_invalid_benchmarks(client, payload):
    assert client.post("/api/benchmarks", json=payload).status_code == 400


@pytest.mark.parametrize("limit", ["abc", "0", "101"])
def test_list_rejects_invalid_limits(client, limit):
    assert client.get(f"/api/benchmarks?limit={limit}").status_code == 400


def test_health_returns_ok(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.is_json
    assert response.json == {"status": "ok"}


def test_post_requires_json_content_type(client):
    response = client.post(
        "/api/benchmarks",
        data='{"model": "m", "metrics": {"accuracy": 1}}',
        content_type="text/plain",
    )
    assert response.status_code == 400
    assert response.is_json
    assert response.json == {"error": "Content-Type must be application/json."}


def test_errors_return_json(client):
    missing = client.get("/unknown")
    assert missing.status_code == 404 and missing.is_json
    assert "error" in missing.json

    wrong_method = client.delete("/api/benchmarks")
    assert wrong_method.status_code == 405 and wrong_method.is_json
    assert "error" in wrong_method.json

    too_large = client.post(
        "/api/benchmarks", data=b"x" * (64 * 1024 + 1), content_type="application/json"
    )
    assert too_large.status_code == 413 and too_large.is_json
    assert "error" in too_large.json


def test_best_benchmark_selects_highest_metric(client):
    records = [
        {"model": "a", "metrics": {"accuracy": 0.91, "macro_f1": 0.8}, "params": {}},
        {"model": "b", "metrics": {"accuracy": 0.95, "macro_f1": 0.7}, "params": {}},
        {"model": "a", "metrics": {"accuracy": 0.93, "macro_f1": 0.9}, "params": {}},
    ]
    for record in records:
        assert client.post("/api/benchmarks", json=record).status_code == 201

    best = client.get("/api/benchmarks/best")
    assert best.status_code == 200 and best.is_json
    assert best.json["id"] == 2 and best.json["model"] == "b"
    assert best.json["metrics"]["accuracy"] == 0.95

    best_macro = client.get("/api/benchmarks/best?metric=macro_f1&model=a")
    assert best_macro.status_code == 200
    assert best_macro.json["id"] == 3

    assert client.get("/api/benchmarks/best?metric=").status_code == 400
    assert client.get("/api/benchmarks/best?metric=missing").status_code == 404
    assert client.get("/api/benchmarks/best?model=none").status_code == 404


def test_benchmark_sender_posts_results(monkeypatch):
    class Response:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def read(self):
            return b'{"id": 7}'

    def fake_urlopen(request, timeout):
        assert request.full_url == "http://localhost:5001/api/benchmarks"
        assert request.method == "POST"
        assert timeout == 10
        return Response()

    monkeypatch.setattr(benchmarks, "urlopen", fake_urlopen)
    assert benchmarks.send_benchmark(
        "http://localhost:5001/", "intent-cnn", {"accuracy": 0.9}, {}
    ) == 7
