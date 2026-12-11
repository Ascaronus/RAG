"""Tests for rag.mcp.server: client identity forwarding (TB-59 phase 2).

Covers _api() header construction (X-API-Key and X-RAG-Channel under the
three key-resolution channels) and the run() stdio fail-fast / start policy.
The network is never touched: urllib.request.urlopen is replaced by a
recorder that captures the Request and returns canned JSON bytes.
"""
import pytest

pytest.importorskip("mcp")

import contextlib  # noqa: E402
import json  # noqa: E402
import urllib.request  # noqa: E402

from rag.mcp import auth, server  # noqa: E402


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    """Deterministic env for run(): no leaked REQUIRE_KEY / transport vars."""
    monkeypatch.delenv("RAG_MCP_REQUIRE_KEY", raising=False)
    monkeypatch.delenv("MCP_TRANSPORT", raising=False)


@contextlib.contextmanager
def _client_key(value):
    """Set CLIENT_KEY for the block, then restore the previous value."""
    token = auth.CLIENT_KEY.set(value)
    try:
        yield
    finally:
        auth.CLIENT_KEY.reset(token)


class _FakeResponse:
    """Context-manager stand-in for the urlopen response."""

    def __init__(self, payload=b'{"results": []}'):
        self._payload = payload

    def read(self):
        return self._payload

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False


class _UrlopenRecorder:
    """Stands in for urllib.request.urlopen; records every Request."""

    def __init__(self):
        self.requests = []

    def __call__(self, req, timeout=None):
        self.requests.append(req)
        return _FakeResponse()


def _capture_api_call(monkeypatch):
    """Run _api() against a recorded urlopen; return the captured Request."""
    recorder = _UrlopenRecorder()
    monkeypatch.setattr(urllib.request, "urlopen", recorder)
    result = server._api("/search", {"query": "q"})
    assert result == {"results": []}
    assert len(recorder.requests) == 1
    return recorder.requests[0]


# ---------------- _api header construction -------------------------------------

def test_api_forwards_client_key(monkeypatch):
    with _client_key("client-k"):
        req = _capture_api_call(monkeypatch)
    assert req.get_header("X-api-key") == "client-k"
    assert req.get_header("X-rag-channel") == "mcp"
    assert req.get_method() == "POST"
    assert req.full_url == server.API_URL + "/search"
    assert json.loads(req.data) == {"query": "q"}


def test_api_forwards_stdio_key_when_no_client_key(monkeypatch):
    monkeypatch.setattr(server, "STDIO_KEY", "stdio-k")
    with _client_key(""):
        req = _capture_api_call(monkeypatch)
    assert req.get_header("X-api-key") == "stdio-k"
    assert req.get_header("X-rag-channel") == "mcp"


def test_api_falls_back_to_service_key_when_anonymous(monkeypatch):
    monkeypatch.setattr(server, "STDIO_KEY", "")
    with _client_key(""):
        req = _capture_api_call(monkeypatch)
    assert req.get_header("X-api-key") == server.API_KEY
    assert req.get_header("X-rag-channel") == "mcp-anon"


def test_api_client_key_takes_precedence_over_stdio_key(monkeypatch):
    monkeypatch.setattr(server, "STDIO_KEY", "stdio-k")
    with _client_key("client-k"):
        req = _capture_api_call(monkeypatch)
    assert req.get_header("X-api-key") == "client-k"
    assert req.get_header("X-rag-channel") == "mcp"


# ---------------- run(): stdio transport policy --------------------------------

def test_run_stdio_fail_fast_without_key_when_required(monkeypatch):
    calls = []
    monkeypatch.setattr(server.mcp, "run", lambda **kw: calls.append(kw))
    monkeypatch.setenv("MCP_TRANSPORT", "stdio")
    monkeypatch.setenv("RAG_MCP_REQUIRE_KEY", "1")
    monkeypatch.setattr(server, "STDIO_KEY", "")
    with pytest.raises(SystemExit):
        server.run()
    assert calls == []  # refused before starting anything


def test_run_stdio_starts_with_key_when_required(monkeypatch):
    calls = []
    monkeypatch.setattr(server.mcp, "run", lambda **kw: calls.append(kw))
    monkeypatch.setenv("MCP_TRANSPORT", "stdio")
    monkeypatch.setenv("RAG_MCP_REQUIRE_KEY", "1")
    monkeypatch.setattr(server, "STDIO_KEY", "k")
    server.run()  # must not raise
    assert calls == [{"transport": "stdio"}]


def test_run_stdio_starts_without_key_when_not_required(monkeypatch):
    calls = []
    monkeypatch.setattr(server.mcp, "run", lambda **kw: calls.append(kw))
    monkeypatch.setenv("MCP_TRANSPORT", "stdio")
    # RAG_MCP_REQUIRE_KEY stays unset (autouse fixture)
    monkeypatch.setattr(server, "STDIO_KEY", "")
    server.run()  # must not raise
    assert calls == [{"transport": "stdio"}]