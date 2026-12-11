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
