"""Tests for bench/bench_live.py (live API performance harness).

Everything runs offline against a real ``http.server`` on 127.0.0.1
(ephemeral port, daemon thread) -- the same pattern as test_notify.py and
test_verify_integrations.py. No real API, no real secrets; the stub
records every request so the harness output can be verified.
"""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from bench import bench_live
from bench.bench_live import build_queries, run_bench
from bench.common import latency_summary, qps, synthetic_queries


# ---------------- loopback stub API ----------------

class _StubHandler(BaseHTTPRequestHandler):
    """Canned /search + /metrics; records every request for assertions."""

    seen: list = []              # recorded request dicts (POST and GET)
    fail_queries: set = set()    # queries answered with HTTP 500
    garbage_queries: set = set()  # queries answered with a non-JSON body
    slow_queries: set = set()    # queries whose response is delayed
    expected_key = None          # when set, requests must carry it (else 401)
    metrics_cached_hits = 0      # served as search.1h.cached_hits
    count_searches = False       # when True, every /search increments the counter

    def do_POST(self):
        try:
            self._handle_post()
        except (BrokenPipeError, ConnectionResetError):
            pass  # the client may time out and hang up (timeout tests)

    def _handle_post(self):
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length)
        body = json.loads(raw.decode("utf-8")) if raw else {}
        type(self).seen.append({
            "path": self.path,
            "api_key": self.headers.get("X-Api-Key"),
            "user_agent": self.headers.get("User-Agent"),
            "body": body,
        })
        cls = type(self)
        if cls.expected_key is not None and self.headers.get("X-Api-Key") != cls.expected_key:
            self._send_json(401, {"error": "unauthorized"})
            return
        query = body.get("query", "")
        if query in cls.fail_queries:
            self._send_json(500, {"error": "boom"})
            return
        if query in cls.garbage_queries:
            self._send_raw(200, "text/plain", b"not-json")
            return
        if query in cls.slow_queries:
            time.sleep(1.0)
        if cls.count_searches:
            cls.metrics_cached_hits += 1
        self._send_json(200, {"results": [
            {"path": "src/a.py", "source": "git", "score": 0.9},
        ]})

    def do_GET(self):
        try:
            self._handle_get()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _handle_get(self):
        type(self).seen.append({
            "path": self.path,
            "api_key": self.headers.get("X-Api-Key"),
        })
        cls = type(self)
        if self.path == "/metrics":
            if cls.expected_key is not None and self.headers.get("X-Api-Key") != cls.expected_key:
                self._send_json(401, {"error": "unauthorized"})
                return
            self._send_json(200, {"search": {"1h": {"cached_hits": cls.metrics_cached_hits}}})
            return
        self._send_json(404, {"error": "not found"})

    def _send_json(self, status, payload):
        self._send_raw(status, "application/json", json.dumps(payload).encode("utf-8"))

    def _send_raw(self, status, content_type, data):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt, *args):
        pass  # keep the test output clean


@pytest.fixture
def api_server():
    _StubHandler.seen = []
    _StubHandler.fail_queries = set()
    _StubHandler.garbage_queries = set()
    _StubHandler.slow_queries = set()
    _StubHandler.expected_key = None
    _StubHandler.metrics_cached_hits = 0
    _StubHandler.count_searches = False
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


def _search_bodies():
    return [r["body"] for r in _StubHandler.seen if r["path"] == "/search"]


# ---------------- common.py additions ----------------

def test_latency_summary_unit():
    summary = latency_summary([10.0, 20.0, 30.0, 40.0])
    assert summary["samples"] == 4
    assert summary["min_ms"] == 10.0
    assert summary["max_ms"] == 40.0
    # nearest-rank on 4 values: p50 -> index 1 (20), p95/p99 -> index 3 (40)
    assert summary["p50_ms"] == 20.0
    assert summary["p95_ms"] == 40.0
    assert summary["p99_ms"] == 40.0
    assert summary["mean_ms"] == 25.0
    empty = latency_summary([])
    assert empty["samples"] == 0
    assert empty["p99_ms"] == 0.0


def test_qps_unit():
    assert qps(10, 2.0) == 5.0
    assert qps(10, 0) == 0.0
    assert qps(10, -1.0) == 0.0


def test_synthetic_queries_deterministic():
    a = synthetic_queries(10, 42)
    b = synthetic_queries(10, 42)
    c = synthetic_queries(10, 43)
    assert a == b, "same seed must produce the same queries"
    assert a != c, "different seed must change the queries"
    assert len(a) == 10
    assert all(isinstance(q, str) and q for q in a)
    assert synthetic_queries(0, 1) == []


def test_build_queries_from_file(tmp_path):
    path = tmp_path / "cases.json"
    path.write_text(json.dumps({"cases": [
        {"id": "1", "query": "first question"},
        {"id": "2", "query": "second question"},
    ]}), encoding="utf-8")
    assert build_queries(str(path), 20) == ["first question", "second question"]
    with pytest.raises(FileNotFoundError):
        build_queries(str(tmp_path / "nope.json"), 5)


# ---------------- sequential and concurrent runs ----------------

def test_sequential_run(base_url):
    queries = ["alpha", "beta", "gamma"]
    result = run_bench(base_url, queries=queries, iterations=2)
    assert result["mode"] == "sequential"
    assert result["workers"] == 1
    assert result["queries"] == 3
    assert result["iterations"] == 2
    assert result["requests"] == 6
    assert result["errors"] == 0
    assert result["error_rate"] == 0.0
    assert result["qps"] > 0
    lat = result["latencies"]
    assert lat["samples"] == 6
    assert lat["min_ms"] <= lat["p50_ms"] <= lat["p95_ms"] <= lat["p99_ms"] <= lat["max_ms"]
    assert lat["mean_ms"] > 0
    assert result["cache"] == {"checked": False}
    assert result["resources"] is None
    assert result["params"] == {"top_k": 5, "budget": 6000, "hybrid": None, "seed": 0}
    # the stub received exactly the query set, twice, with the contract body
    sent = [b["query"] for b in _search_bodies()]
    assert sent == queries * 2
    assert _search_bodies()[0]["max_tokens"] == 6000
    assert _search_bodies()[0]["top_k"] == 5
    assert "hybrid" not in _search_bodies()[0]


def test_concurrent_run_same_request_count(base_url):
    queries = [f"q{i}" for i in range(6)]
    result = run_bench(base_url, queries=queries, iterations=2, workers=4)
    assert result["mode"] == "concurrent"
    assert result["workers"] == 4
    assert result["requests"] == 12
    assert result["errors"] == 0
    assert result["latencies"]["samples"] == 12
    assert len(_search_bodies()) == 12


def test_hybrid_param_reaches_body(base_url):
    run_bench(base_url, queries=["q"], iterations=1, hybrid=True)
    assert _search_bodies()[-1]["hybrid"] is True
    run_bench(base_url, queries=["q"], iterations=1, hybrid=False)
    assert _search_bodies()[-1]["hybrid"] is False


# ---------------- errors are data, not harness failures ----------------

def test_errors_counted_and_excluded_from_latency(base_url):
    _StubHandler.fail_queries = {"boom-query"}
    _StubHandler.garbage_queries = {"garbage-query"}
    queries = ["ok1", "boom-query", "garbage-query"]
    result = run_bench(base_url, queries=queries, iterations=1)
    assert result["requests"] == 3
    assert result["errors"] == 2, "HTTP 500 and a non-JSON body are both errors"
    assert result["error_rate"] > 0
    assert result["latencies"]["samples"] == 1, "failed requests never enter the sample"


def test_missing_key_401_is_data(base_url):
    _StubHandler.expected_key = "test-key"
    result = run_bench(base_url, key="", queries=["q"], iterations=1)
    assert result["errors"] == 1
    assert result["error_rate"] == 1.0
    assert result["latencies"]["samples"] == 0
    assert _StubHandler.seen[0]["api_key"] is None, "empty key means no header at all"


def test_timeout_counts_as_error(base_url):
    _StubHandler.slow_queries = {"slow"}
    result = run_bench(base_url, queries=["slow", "fast"], iterations=1, timeout=0.3)
    assert result["errors"] == 1
    assert result["latencies"]["samples"] == 1


# ---------------- cache check ----------------

def test_cache_check_first_second_and_server_delta(base_url):
    _StubHandler.count_searches = True
    result = run_bench(base_url, key="test-key", queries=["q1", "q2"],
                       iterations=1, cache_check=True)
    cache = result["cache"]
    assert cache["checked"] is True
    assert cache["first_avg_ms"] > 0
    assert cache["second_avg_ms"] > 0
    assert cache["ratio"] == round(cache["second_avg_ms"] / cache["first_avg_ms"], 3)
    # 2 queries x 2 back-to-back hits, each counted as a cached hit by the stub
    assert cache["server_cached_delta"] == 4
    assert result["requests"] == 4
    assert result["latencies"]["samples"] == 4


def test_cache_check_without_key_delta_is_null(base_url):
    result = run_bench(base_url, key="", queries=["q"], iterations=1, cache_check=True)
    assert result["cache"]["checked"] is True
    assert result["cache"]["server_cached_delta"] is None
    # /metrics is only read when a key is configured
    assert not any(r["path"] == "/metrics" for r in _StubHandler.seen)


# ---------------- CLI level ----------------

def test_main_out_file_and_exit_zero(base_url, tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_BASE", base_url)
    monkeypatch.delenv("RAG_KEY", raising=False)
    out = tmp_path / "live.json"
    rc = bench_live.main(["--queries", "4", "--iterations", "2",
                          "--workers", "2", "--out", str(out)])
    assert rc == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["requests"] == 8
    assert payload["errors"] == 0
    assert payload["latencies"]["samples"] == 8
    assert payload["params"]["seed"] == 0
    assert payload["mode"] == "concurrent"


def test_main_synthetic_queries_deterministic(base_url, tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_BASE", base_url)
    monkeypatch.delenv("RAG_KEY", raising=False)
    out1 = tmp_path / "a.json"
    out2 = tmp_path / "b.json"
    rc1 = bench_live.main(["--queries", "5", "--iterations", "1", "--out", str(out1)])
    first = [b["query"] for b in _search_bodies()]
    _StubHandler.seen = []
    rc2 = bench_live.main(["--queries", "5", "--iterations", "1", "--out", str(out2)])
    second = [b["query"] for b in _search_bodies()]
    assert rc1 == 0 and rc2 == 0
    assert first == second == synthetic_queries(5, bench_live.QUERY_SEED)


def test_main_missing_queries_file_fails(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_BASE", "http://127.0.0.1:1")
    monkeypatch.delenv("RAG_KEY", raising=False)
    rc = bench_live.main(["--queries-file", str(tmp_path / "nope.json"),
                          "--queries", "3"])
    assert rc == 2, "an unavailable query set is a harness failure"


def test_main_resources_section(base_url, tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_BASE", base_url)
    monkeypatch.delenv("RAG_KEY", raising=False)
    out = tmp_path / "live-res.json"
    rc = bench_live.main(["--queries", "2", "--iterations", "1",
                          "--resources", "--out", str(out)])
    assert rc == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    res = payload["resources"]
    assert res is not None
    assert res["scope"] in ("host", "cgroup")
    assert "disk" in res and "aggregate" in res and "samples" in res
