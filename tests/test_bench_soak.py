"""Tests for bench/bench_soak.py (long-run stability harness).

Short rounds (rounds=4, interval=0) run against the same loopback stub
server pattern as test_bench_live.py. One test monkeypatches
``bench_live.run_bench`` to prove the soak harness imports the live
internals instead of duplicating them.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from bench import bench_live, bench_soak


# ---------------- loopback stub API ----------------

class _StubHandler(BaseHTTPRequestHandler):
    """Minimal /search stub: canned results, optional per-query 500s."""

    seen: list = []
    fail_queries: set = set()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length)
        body = json.loads(raw.decode("utf-8")) if raw else {}
        type(self).seen.append(body)
        if body.get("query", "") in type(self).fail_queries:
            data = json.dumps({"error": "boom"}).encode("utf-8")
            self.send_response(500)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        data = json.dumps({"results": [{"path": "src/a.py"}]}).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt, *args):
        pass  # keep the test output clean


@pytest.fixture
def api_server():
    _StubHandler.seen = []
    _StubHandler.fail_queries = set()
    server = ThreadingHTTPServer(("127.0.0.1", 0), _StubHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


@pytest.fixture
def base_url(api_server):
    _, port = api_server.server_address[:2]
    return f"http://127.0.0.1:{port}"


# ---------------- rounds, drift, verdict ----------------

def test_soak_short_run_complete(base_url):
    result = bench_soak.run_soak(base_url, queries=["q1", "q2", "q3"],
                                 rounds=4, interval=0)
    assert result["rounds"] == 4
    assert result["interval_s"] == 0
    assert result["workers"] == 1
    assert len(result["per_round"]) == 4
    for i, entry in enumerate(result["per_round"], 1):
        assert entry["round"] == i
        assert entry["requests"] == 3
        assert entry["errors"] == 0
        assert entry["error_rate"] == 0.0
        assert entry["qps"] > 0
        assert entry["seconds"] >= 0
        assert entry["latencies"]["samples"] == 3
        assert entry["resources"] is None
    agg = result["aggregate"]
    assert agg["requests"] == 12
    assert agg["errors"] == 0
    assert agg["error_rate"] == 0.0
    assert agg["rounds_completed"] == 4
    assert agg["latencies"]["samples"] == 12
    assert result["drift_p95_ratio"] is not None
    assert result["drift_p95_ratio"] > 0
    # verdict logic must be self-consistent (latency noise can flip the
    # drift verdict on a loaded machine; the mapping itself is fixed)
    drift = result["drift_p95_ratio"]
    if drift is not None and drift > bench_soak.DRIFT_DEGRADED_RATIO:
        assert result["verdict"] == "degraded"
    else:
        assert result["verdict"] == "stable"


def test_soak_drift_null_below_four_rounds(base_url):
    result = bench_soak.run_soak(base_url, queries=["q1"], rounds=3, interval=0)
    assert result["drift_p95_ratio"] is None
    assert result["verdict"] in ("stable", "errors")


def test_soak_verdict_errors_on_high_error_rate(base_url):
    _StubHandler.fail_queries = {"bad"}
    result = bench_soak.run_soak(base_url, queries=["ok", "bad"], rounds=4, interval=0)
    assert result["aggregate"]["error_rate"] == 0.5
    assert result["verdict"] == "errors", "errors outrank drift for the verdict"
    # the harness is report-only: a bad verdict never fails the run
    assert result["aggregate"]["requests"] == 8


def test_soak_uses_bench_live_internals(monkeypatch):
    """The soak must delegate rounds to bench_live.run_bench (imported, not
    duplicated): patching the live function must change soak behaviour."""
    calls = []

    def fake_run_bench(base, key="", queries=None, **kwargs):
        calls.append({"base": base, "queries": list(queries or []),
                      "iterations": kwargs.get("iterations")})
        if kwargs.get("sample_sink") is not None:
            kwargs["sample_sink"].extend([1.0, 2.0, 3.0])
        return {
            "requests": 3, "errors": 0, "error_rate": 0.0,
            "seconds": 0.1, "qps": 30.0,
            "latencies": {"samples": 3, "min_ms": 1.0, "p50_ms": 2.0,
                          "p95_ms": 3.0, "p99_ms": 3.0, "mean_ms": 2.0,
                          "max_ms": 3.0},
        }

    monkeypatch.setattr(bench_live, "run_bench", fake_run_bench)
    result = bench_soak.run_soak("http://stub-unused", queries=["a", "b", "c"],
                                 rounds=4, interval=0)
    assert len(calls) == 4, "one live pass per round"
    assert all(c["iterations"] == 1 for c in calls), "one pass of the set per round"
    assert result["aggregate"]["requests"] == 12
    assert result["per_round"][0]["latencies"]["p95_ms"] == 3.0
    # identical fake samples in both halves -> drift exactly 1.0, stable
    assert result["drift_p95_ratio"] == 1.0
    assert result["verdict"] == "stable"


def test_soak_resources_per_round(base_url):
    result = bench_soak.run_soak(base_url, queries=["q"], rounds=2,
                                 interval=0, resources=True)
    for entry in result["per_round"]:
        res = entry["resources"]
        assert res is not None
        assert res["scope"] in ("host", "cgroup")
        assert "aggregate" in res and "disk" in res


# ---------------- CLI level ----------------

def test_soak_main_out_file(base_url, tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_BASE", base_url)
    monkeypatch.delenv("RAG_KEY", raising=False)
    out = tmp_path / "soak.json"
    rc = bench_soak.main(["--queries", "2", "--rounds", "4",
                          "--interval", "0", "--out", str(out)])
    assert rc == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["rounds"] == 4
    assert len(payload["per_round"]) == 4
    assert payload["aggregate"]["requests"] == 8
    assert payload["verdict"] in ("stable", "degraded", "errors")


def test_soak_missing_queries_file_fails(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_BASE", "http://127.0.0.1:1")
    monkeypatch.delenv("RAG_KEY", raising=False)
    rc = bench_soak.main(["--queries-file", str(tmp_path / "nope.json"),
                          "--rounds", "1"])
    assert rc == 2, "an unavailable query set is a harness failure"
