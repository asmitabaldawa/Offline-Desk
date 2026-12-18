from __future__ import annotations

import json
import math
import os
import sqlite3
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

from flask import Flask, g, jsonify, request

ROOT = Path(__file__).resolve().parent
DEFAULT_DB = ROOT / "data" / "benchmarks.db"
MAX_REQUEST_BYTES = 64 * 1024


def create_app(database: str | Path | None = None) -> Flask:
    app = Flask(__name__)
    app.config["DATABASE"] = Path(
        database or os.environ.get("BENCHMARK_DB", DEFAULT_DB)
    )
    app.config["MAX_CONTENT_LENGTH"] = MAX_REQUEST_BYTES
    app.config["DATABASE"].parent.mkdir(parents=True, exist_ok=True)

    with closing(sqlite3.connect(app.config["DATABASE"])) as connection, connection:
        connection.execute(
            """CREATE TABLE IF NOT EXISTS benchmark_runs (
                id INTEGER PRIMARY KEY,
                model TEXT NOT NULL,
                metrics TEXT NOT NULL,
                params TEXT NOT NULL,
                created_at TEXT NOT NULL
            )"""
        )

    @app.before_request
    def start_timer():
        g.request_started = time.perf_counter()

    @app.after_request
    def log_request(response):
        started = getattr(g, "request_started", None)
        duration_ms = (
            round((time.perf_counter() - started) * 1000, 2)
            if started is not None
            else 0.0
        )
        app.logger.info(
            json.dumps(
                {
                    "timestamp": datetime.now(timezone.utc).isoformat(
                        timespec="milliseconds"
                    ),
                    "method": request.method,
                    "path": request.path,
                    "status": response.status_code,
                    "duration_ms": duration_ms,
                }
            )
        )
        return response

    @app.errorhandler(404)
    def not_found(_error):
        return jsonify(error="Not found."), 404

    @app.errorhandler(405)
    def method_not_allowed(_error):
        return jsonify(error="Method not allowed."), 405

    @app.errorhandler(413)
    def request_too_large(_error):
        return jsonify(error="Request body must not exceed 64 KB."), 413

    @app.get("/health")
    def health():
        return jsonify(status="ok")

    @app.post("/api/benchmarks")
    def submit_benchmark():
        if not request.is_json:
            return jsonify(error="Content-Type must be application/json."), 400
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify(error="Expected a JSON object."), 400

        model = payload.get("model")
        metrics = payload.get("metrics")
        params = payload.get("params", {})
        if not isinstance(model, str) or not model.strip() or len(model) > 100:
            return jsonify(error="model must be 1-100 characters."), 400
        if (
            not isinstance(metrics, dict)
            or not metrics
            or len(metrics) > 50
            or any(
                not isinstance(key, str)
                or not key
                or len(key) > 100
                or isinstance(value, bool)
                or not isinstance(value, (int, float))
                or (isinstance(value, float) and not math.isfinite(value))
                for key, value in metrics.items()
            )
        ):
            return jsonify(error="metrics must contain finite numbers."), 400
        if not isinstance(params, dict):
            return jsonify(error="params must be a JSON object."), 400

        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with closing(
            sqlite3.connect(app.config["DATABASE"], timeout=5)
        ) as connection, connection:
            cursor = connection.execute(
                "INSERT INTO benchmark_runs(model, metrics, params, created_at) "
                "VALUES (?, ?, ?, ?)",
                (model.strip(), json.dumps(metrics), json.dumps(params), created_at),
            )
        return jsonify(
            id=cursor.lastrowid,
            model=model.strip(),
            metrics=metrics,
            params=params,
            created_at=created_at,
        ), 201

    @app.get("/api/benchmarks")
    def list_benchmarks():
        try:
            limit = int(request.args.get("limit", "50"))
        except ValueError:
            limit = 0
        if not 1 <= limit <= 100:
            return jsonify(error="limit must be between 1 and 100."), 400

        with closing(
            sqlite3.connect(app.config["DATABASE"], timeout=5)
        ) as connection, connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                "SELECT id, model, metrics, params, created_at "
                "FROM benchmark_runs ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return jsonify(
            [
                {
                    "id": row["id"],
                    "model": row["model"],
                    "metrics": json.loads(row["metrics"]),
                    "params": json.loads(row["params"]),
                    "created_at": row["created_at"],
                }
                for row in rows
            ]
        )

    @app.get("/api/benchmarks/best")
    def best_benchmark():
        metric = request.args.get("metric", "accuracy")
        if not metric or len(metric) > 100:
            return jsonify(error="metric must be 1-100 characters."), 400
        model_filter = request.args.get("model")
        with closing(
            sqlite3.connect(app.config["DATABASE"], timeout=5)
        ) as connection, connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                "SELECT id, model, metrics, params, created_at "
                "FROM benchmark_runs ORDER BY id DESC"
            ).fetchall()

        best = None
        best_value = None
        for row in rows:
            if model_filter is not None and row["model"] != model_filter:
                continue
            metrics = json.loads(row["metrics"])
            value = metrics.get(metric)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                continue
            if not math.isfinite(value):
                continue
            if (
                best is None
                or value > best_value
                or (value == best_value and row["id"] > best["id"])
            ):
                best = {
                    "id": row["id"],
                    "model": row["model"],
                    "metrics": metrics,
                    "params": json.loads(row["params"]),
                    "created_at": row["created_at"],
                }
                best_value = value
        if best is None:
            return jsonify(error="No benchmark record found."), 404
        return jsonify(best)

    return app


if __name__ == "__main__":
    create_app().run(host=os.environ.get("BENCHMARK_HOST", "127.0.0.1"), port=5001)
