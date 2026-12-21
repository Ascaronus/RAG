"""Grafana Loki connector (rag.indexer.sources.loki).

HTTP-level tests mock the transport the same way test_bitbucket/test_linear
mock theirs: a stubbed _request (no network) for the document model and
monkeypatched urlopen for the HTTP-error mapping and the request headers.
"""
import base64
import json
import time
import urllib.error
import urllib.parse

import pytest

from rag.indexer.sources import loki

# 2026-01-01T00:00:00Z in whole seconds (fixed reference for the tests)
BASE = 1767225600

# ---------------------------------------------------------------- helpers

def _http_error(code: int):
    """A urlopen stub raising HTTPError(code) — for error-mapping tests."""
    def boom(req, *a, **k):
        raise urllib.error.HTTPError(
            getattr(req, "full_url", ""), code, "err", {}, None
        )
    return boom


class _FakeResponse:
    def __init__(self, body: bytes = b"{}"):
        self._body = body

    def read(self) -> bytes:
        return self._body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class _Capture:
    """A urlopen stub capturing the request URLs and headers."""

    def __init__(self, body: bytes = b"{}"):
        self.body = body
        self.urls: list[str] = []
        self.headers: list[dict] = []

    def __call__(self, req, *a, **k):
        self.urls.append(req.full_url)
        self.headers.append(dict(req.headers))
        return _FakeResponse(self.body)


def _stream(labels: dict, lines: list[tuple[str, str]]) -> dict:
    return {"stream": labels,
            "values": [[ts, line] for ts, line in lines]}


def _success(streams: list[dict]) -> dict:
    return {"status": "success",
            "data": {"resultType": "streams", "result": streams}}


def _ts(seconds: int) -> str:
    """A nanosecond timestamp string from whole seconds."""
    return str(seconds * 1_000_000_000)


def _src(env_extra: dict | None = None) -> loki.LokiSource:
    env = {"LOKI_URL": "https://loki.example.com",
           "LOKI_QUERIES": '{app="api"}'}
    if env_extra:
        env.update(env_extra)
    return loki.create(env)


# =================================================================== gate

LOKI_ENV = {"LOKI_URL": "https://loki.example.com",
            "LOKI_QUERIES": '{app="api"}'}


def test_gate_requires_url_and_queries():
    assert loki.create({}) is None
    assert loki.create({"LOKI_URL": "https://loki.example.com"}) is None
    assert loki.create({**LOKI_ENV, "LOKI_QUERIES": " ; "}) is None


def test_gate_attributes_and_defaults():
    src = loki.create(dict(LOKI_ENV))
    assert src is not None
    assert src.name == "loki"
    assert src.slug == "loki"
    assert src.kind == "log"
    assert src.base == "https://loki.example.com"
    assert src.since_seconds == 24 * 3600
    assert src.username == ""
    assert src.password == ""
    assert src.tenant == ""


def test_gate_queries_split_on_semicolon_commas_survive():
    # a comma inside a label matcher makes the comma unsafe as a separator;
    # the queries are split on `;`
    src = loki.create({
        **LOKI_ENV,
        "LOKI_QUERIES": '{app="api", level="error"};{job="web"}',
    })
    assert src.queries == ['{app="api", level="error"}', '{job="web"}']


def test_registered_in_registry():
    from rag.indexer.sources import create_source, source_names
    assert "loki" in source_names()
    assert create_source("loki", {}) is None


# ============================================================== LOKI_SINCE

def test_since_seconds_formats():
    assert loki._since_seconds("3600") == 3600
    assert loki._since_seconds("45s") == 45
    assert loki._since_seconds("30m") == 1800
    assert loki._since_seconds("24h") == 86400
    assert loki._since_seconds("7d") == 604800


def test_since_seconds_invalid_falls_back_to_default(capsys):
    assert loki._since_seconds("garbage") == loki.DEFAULT_SINCE_SECONDS
    assert loki._since_seconds("0") == loki.DEFAULT_SINCE_SECONDS
    assert loki._since_seconds("") == loki.DEFAULT_SINCE_SECONDS
    out = capsys.readouterr().out
    assert "invalid LOKI_SINCE" in out


# ============================================================ headers/URL

def test_no_auth_headers_by_default(monkeypatch):
    capture = _Capture(json.dumps(_success([])).encode())
    monkeypatch.setattr(loki.urllib.request, "urlopen", capture)
    _src().sync()
    assert "Authorization" not in capture.headers[0]
    assert "X-scope-orgid" not in capture.headers[0]


def test_basic_and_tenant_headers(monkeypatch):
    capture = _Capture(json.dumps(_success([])).encode())
    monkeypatch.setattr(loki.urllib.request, "urlopen", capture)
    src = _src({"LOKI_USERNAME": "reader", "LOKI_PASSWORD": "secret-pass",
                "LOKI_TENANT": "acme"})
    src.sync()
    headers = capture.headers[0]
    expected = "Basic " + base64.b64encode(b"reader:secret-pass").decode()
    assert headers["Authorization"] == expected
    # urllib capitalizes the header names; HTTP headers are case-insensitive
    assert headers["X-scope-orgid"] == "acme"


def test_query_url_params(monkeypatch):
    capture = _Capture(json.dumps(_success([])).encode())
    monkeypatch.setattr(loki.urllib.request, "urlopen", capture)
    _src({"LOKI_SINCE": "2h"}).sync()
    parsed = urllib.parse.urlparse(capture.urls[0])
    assert parsed.path == "/loki/api/v1/query_range"
    params = urllib.parse.parse_qs(parsed.query)
    assert params["query"] == ['{app="api"}']
    assert params["limit"] == ["1000"]
    assert params["direction"] == ["forward"]
    start = int(params["start"][0])
    expected = time.time_ns() - 2 * 3600 * 1_000_000_000
    assert abs(start - expected) < 60 * 1_000_000_000   # within a minute


def test_limit_param_follows_the_module_constant(monkeypatch):
    capture = _Capture(json.dumps(_success([])).encode())
    monkeypatch.setattr(loki.urllib.request, "urlopen", capture)
    monkeypatch.setattr(loki, "STREAM_LINE_LIMIT", 500)
    _src().sync()
    params = urllib.parse.parse_qs(
        urllib.parse.urlparse(capture.urls[0]).query)
    assert params["limit"] == ["500"]


# ============================================================ document model

def test_doc_shape_and_text():
    src = _src()
    src._request = lambda logql, start_ns: [
        _stream({"app": "api", "job": "web"},
                [(_ts(BASE), "line one"), (_ts(BASE + 1), "line two")]),
    ]
    src.sync()
    (doc,) = list(src.documents())
    assert doc.id == (f"1:{loki._stream_key({'app': 'api', 'job': 'web'})}"
                      f":{_ts(BASE)}")
    assert doc.kind == "log"
    assert doc.space == ""
    assert doc.url == ""
    assert doc.title.startswith("{app=api, job=web}")
    lines = doc.text.splitlines()
    assert lines[0] == f"{loki._format_ns(_ts(BASE))} line one"
    assert lines[1] == f"{loki._format_ns(_ts(BASE + 1))} line two"


def test_format_ns_and_iso_utc():
    assert loki._format_ns("1767225600000000000") == "2026-01-01 00:00:00.000"
    assert loki._format_ns("1767225600123456789") == "2026-01-01 00:00:00.123"
    assert loki._format_iso("1767225600000000000") == "2026-01-01T00:00:00Z"
    assert loki._format_ns("not-a-number") == ""


def test_stream_key_is_deterministic_and_order_free():
    key1 = loki._stream_key({"app": "api", "job": "web"})
    key2 = loki._stream_key({"job": "web", "app": "api"})
    assert key1 == key2
    assert len(key1) == 12
    assert key1 != loki._stream_key({"app": "other"})


def test_title_labels_and_range():
    src = _src()
    src._request = lambda logql, start_ns: [
        _stream({"app": "api"},
                [(_ts(BASE), "a"), (_ts(BASE + 3600), "b")]),
    ]
    src.sync()
    (doc,) = list(src.documents())
    assert doc.title == ("{app=api} 2026-01-01T00:00:00Z – "
                         "2026-01-01T01:00:00Z")


def test_title_single_timestamp():
    src = _src()
    src._request = lambda logql, start_ns: [
        _stream({"app": "api"}, [(_ts(BASE), "a")]),
    ]
    src.sync()
    (doc,) = list(src.documents())
    assert doc.title == "{app=api} 2026-01-01T00:00:00Z"


def test_chunking_by_max_lines_per_doc(monkeypatch):
    monkeypatch.setattr(loki, "MAX_LINES_PER_DOC", 2)
    lines = [(_ts(BASE + i), f"line {i}") for i in range(5)]
    src = _src()
    src._request = lambda logql, start_ns: [_stream({"app": "api"}, lines)]
    src.sync()
    docs = list(src.documents())
    assert len(docs) == 3          # 5 lines -> 2 + 2 + 1
    assert docs[0].meta["lines"] == 2
    assert docs[2].meta["lines"] == 1
    # the ids differ by the first timestamp of each chunk
    assert docs[0].id.endswith(_ts(BASE))
    assert docs[1].id.endswith(_ts(BASE + 2))
    assert docs[2].id.endswith(_ts(BASE + 4))


def test_stream_line_limit_caps_lines(monkeypatch):
    monkeypatch.setattr(loki, "STREAM_LINE_LIMIT", 3)
    lines = [(_ts(BASE + i), f"line {i}") for i in range(10)]
    src = _src()
    src._request = lambda logql, start_ns: [_stream({"app": "api"}, lines)]
    src.sync()
    (doc,) = list(src.documents())
    assert doc.meta["lines"] == 3
    assert "line 0" in doc.text
    assert "line 3" not in doc.text


def test_max_docs_per_query_cap(monkeypatch):
    monkeypatch.setattr(loki, "MAX_DOCS_PER_QUERY", 2)
    monkeypatch.setattr(loki, "MAX_LINES_PER_DOC", 1)
    lines = [(_ts(BASE + i), f"line {i}") for i in range(10)]
    src = _src()
    src._request = lambda logql, start_ns: [_stream({"app": "api"}, lines)]
    src.sync()
    docs = list(src.documents())
    assert len(docs) == 2   # 10 chunks of 1 line, capped at 2


def test_query_index_in_doc_id():
    src = _src({"LOKI_QUERIES": "q1;q2"})
    seen: list[str] = []

    def fake_request(logql, start_ns):
        seen.append(logql)
        return [_stream({"app": "api"}, [(_ts(BASE), "x")])]

    src._request = fake_request
    src.sync()
    docs = list(src.documents())
    assert seen == ["q1", "q2"]
    assert docs[0].id.startswith("1:")
    assert docs[1].id.startswith("2:")


def test_malformed_values_are_skipped():
    src = _src()
    src._request = lambda logql, start_ns: [{
        "stream": {"app": "api"},
        "values": [[_ts(BASE), "good"], ["not-a-number", "bad"],
                   ["short"], None, [_ts(BASE + 1), "also good"]],
    }]
    src.sync()
    (doc,) = list(src.documents())
    assert doc.meta["lines"] == 2
    assert "good" in doc.text


def test_stream_without_values_is_skipped():
    src = _src()
    src._request = lambda logql, start_ns: [
        {"stream": {"app": "api"}},                # no values key
        {"stream": {"app": "api"}, "values": []},  # empty values
        "not-a-dict",                              # defensive skip
    ]
    src.sync()
    assert list(src.documents()) == []


def test_sync_summary(capsys):
    src = _src({"LOKI_QUERIES": "q1;q2"})
    src._request = lambda logql, start_ns: [
        _stream({"app": "api"}, [(_ts(BASE), "x")]),
    ]
    src.sync()
    out = capsys.readouterr().out
    assert "[loki:loki] queries 2, streams 2, docs 2" in out


# ================================================================= errors

def test_401_maps_to_auth_error(monkeypatch):
    src = _src()
    monkeypatch.setattr(loki.urllib.request, "urlopen", _http_error(401))
    with pytest.raises(loki.LokiAuthError, match="LOKI_USERNAME"):
        src._request('{app="x"}', 0)


def test_403_maps_to_auth_error(monkeypatch):
    src = _src()
    monkeypatch.setattr(loki.urllib.request, "urlopen", _http_error(403))
    with pytest.raises(loki.LokiAuthError, match="LOKI_USERNAME"):
        src._request('{app="x"}', 0)


def test_400_maps_to_bad_request(monkeypatch):
    src = _src()
    monkeypatch.setattr(loki.urllib.request, "urlopen", _http_error(400))
    with pytest.raises(loki.LokiBadRequest):
        src._request("broken{{", 0)


def test_429_maps_to_transient(monkeypatch):
    src = _src()
    monkeypatch.setattr(loki.urllib.request, "urlopen", _http_error(429))
    with pytest.raises(RuntimeError, match="HTTP 429"):
        src._request('{app="x"}', 0)


def test_500_maps_to_transient(monkeypatch):
    src = _src()
    monkeypatch.setattr(loki.urllib.request, "urlopen", _http_error(500))
    with pytest.raises(RuntimeError, match="HTTP 500"):
        src._request('{app="x"}', 0)


def test_status_error_envelope_is_transient(monkeypatch):
    body = json.dumps({"status": "error",
                       "message": "query parsing failed"}).encode()
    monkeypatch.setattr(loki.urllib.request, "urlopen",
                        lambda req, *a, **k: _FakeResponse(body))
    src = _src()
    with pytest.raises(RuntimeError, match="query parsing failed"):
        src._request('{app="x"}', 0)


def test_non_json_response_is_transient(monkeypatch):
    monkeypatch.setattr(loki.urllib.request, "urlopen",
                        lambda req, *a, **k: _FakeResponse(b"<html>oops</html>"))
    src = _src()
    with pytest.raises(RuntimeError, match="not JSON"):
        src._request('{app="x"}', 0)


def test_400_skips_only_that_query():
    src = _src({"LOKI_QUERIES": 'broken;{app="ok"}'})

    def fake_request(logql, start_ns):
        if logql == "broken":
            raise loki.LokiBadRequest(
                "Loki: HTTP 400 — the query was rejected")
        return [_stream({"app": "ok"}, [(_ts(BASE), "hello")])]

    src._request = fake_request
    src.sync()
    assert src._errors == []   # deterministic, not transient
    (doc,) = list(src.documents())
    assert "hello" in doc.text


def test_transient_query_error_blocks_prune():
    src = _src()

    def boom(logql, start_ns):
        raise RuntimeError("Loki: HTTP 503")

    src._request = boom
    src.sync()  # must not raise here
    assert len(src._errors) == 1
    with pytest.raises(RuntimeError, match="failures"):
        list(src.documents())


def test_auth_error_fails_the_cycle():
    src = _src()

    def boom(logql, start_ns):
        raise loki.LokiAuthError(
            "Loki: HTTP 401 — access denied, "
            "check LOKI_USERNAME / LOKI_PASSWORD / LOKI_TENANT")

    src._request = boom
    with pytest.raises(loki.LokiAuthError):
        src.sync()