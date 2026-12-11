"""Unit tests for rag.mcp.auth: per-client identity for the MCP server.

Covers the pure logic (extract_key, require_key_enabled, resolve_call) and
the ASGI middleware (ClientKeyMiddleware) with a fake app and a fake send.
SDK-free on purpose: this module must not import mcp, so the file stays
runnable even where the MCP SDK is absent. No network, no services.
"""
import asyncio
import contextlib
import json

import pytest

from rag.mcp import auth


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    """RAG_MCP_REQUIRE_KEY must start unset; tests opt in via monkeypatch."""
    monkeypatch.delenv("RAG_MCP_REQUIRE_KEY", raising=False)


@pytest.fixture(autouse=True)
def _reset_client_key():
    """CLIENT_KEY is a ContextVar: never let one test leak state to another."""
    token = auth.CLIENT_KEY.set("")
    try:
        yield
    finally:
        auth.CLIENT_KEY.reset(token)


@contextlib.contextmanager
def _client_key(value):
    """Set CLIENT_KEY for the block, then restore the previous value."""
    token = auth.CLIENT_KEY.set(value)
    try:
        yield
    finally:
        auth.CLIENT_KEY.reset(token)


# ---------------- extract_key -------------------------------------------------

@pytest.mark.parametrize("headers,expected", [
    pytest.param({"authorization": "Bearer k1"}, "k1", id="bearer-normal"),
    pytest.param({"authorization": "Bearer    k1    "}, "k1", id="bearer-extra-spaces"),
    pytest.param({"authorization": "bearer k2"}, "k2", id="bearer-lowercase-prefix"),
    pytest.param({"authorization": "BEARER k3"}, "k3", id="bearer-uppercase-prefix"),
    pytest.param({"authorization": "Bearer"}, "", id="bearer-no-space"),
    pytest.param({"authorization": "Bearer "}, "", id="bearer-empty-token"),
    pytest.param({"authorization": "Bearer   "}, "", id="bearer-whitespace-token"),
    pytest.param({"authorization": "Basic abc"}, "", id="not-bearer"),
    pytest.param({"x-api-key": "k4"}, "k4", id="x-api-key"),
    pytest.param({"x-api-key": "  k4  "}, "k4", id="x-api-key-trimmed"),
    pytest.param({"authorization": "Bearer a", "x-api-key": "b"}, "a",
                 id="authorization-wins-over-x-api-key"),
    pytest.param({"authorization": "Basic a", "x-api-key": "b"}, "b",
                 id="non-bearer-falls-back-to-x-api-key"),
    pytest.param({}, "", id="no-headers"),
    pytest.param({"authorization": "   ", "x-api-key": "  "}, "",
                 id="whitespace-only-values"),
])
def test_extract_key(headers, expected):
    assert auth.extract_key(headers) == expected


# ---------------- require_key_enabled -----------------------------------------

@pytest.mark.parametrize("value", ["1", "true", "yes", "on", "TRUE", "Yes", " 1 ", "On"])
def test_require_key_truthy_values(monkeypatch, value):
    monkeypatch.setenv("RAG_MCP_REQUIRE_KEY", value)
    assert auth.require_key_enabled() is True


@pytest.mark.parametrize("value", ["0", "false", "", "no", "garbage"])
def test_require_key_falsy_values(monkeypatch, value):
    monkeypatch.setenv("RAG_MCP_REQUIRE_KEY", value)
    assert auth.require_key_enabled() is False


def test_require_key_unset(monkeypatch):
    monkeypatch.delenv("RAG_MCP_REQUIRE_KEY", raising=False)
    assert auth.require_key_enabled() is False


# ---------------- resolve_call -------------------------------------------------

def test_resolve_call_prefers_client_key_over_stdio_key():
    with _client_key("client-k"):
        assert auth.resolve_call("service-k", "stdio-k") == ("client-k", "mcp")


def test_resolve_call_uses_stdio_key_when_no_client_key():
    with _client_key(""):
        assert auth.resolve_call("service-k", "stdio-k") == ("stdio-k", "mcp")


def test_resolve_call_anonymous_fallback_uses_service_key():
    with _client_key(""):
        assert auth.resolve_call("service-k") == ("service-k", "mcp-anon")
        assert auth.resolve_call("service-k", "") == ("service-k", "mcp-anon")


# ---------------- ClientKeyMiddleware ------------------------------------------

class _RecordingApp:
    """Fake ASGI app: records each scope and CLIENT_KEY observed inside it."""

    def __init__(self):
        self.scopes = []
        self.client_keys = []

    async def __call__(self, scope, receive, send):
        self.scopes.append(scope)
        self.client_keys.append(auth.CLIENT_KEY.get())


class _RecordingSend:
    """Fake ASGI send: records every message the middleware emits."""

    def __init__(self):
        self.messages = []

    async def __call__(self, message):
        self.messages.append(message)


async def _noop_receive():
    return {"type": "http.request", "body": b"", "more_body": False}


def _http_scope(header_pairs):
    """Raw ASGI HTTP scope with the given (name, value) byte pairs."""
    return {"type": "http", "headers": list(header_pairs)}


def _run_middleware(middleware, scope):
    """Run the middleware to completion in one task.

    Returns (send, client_key_after). The key is read inside the same task
    context as the middleware call, so the assertion sees the real reset.
    """
    send = _RecordingSend()

    async def main():
        await middleware(scope, _noop_receive, send)
        return auth.CLIENT_KEY.get()

    client_key_after = asyncio.run(main())
    return send, client_key_after


def test_middleware_binds_bearer_key_and_resets_after():
    app = _RecordingApp()
    mw = auth.ClientKeyMiddleware(app)
    scope = _http_scope([(b"authorization", b"Bearer k1")])

    send, client_key_after = _run_middleware(mw, scope)

    assert app.scopes == [scope]          # app called once, with our scope
    assert app.client_keys == ["k1"]      # key visible inside the call
    assert client_key_after == ""         # CLIENT_KEY reset after the call
    assert auth.CLIENT_KEY.get() == ""    # caller context untouched
    assert send.messages == []            # no rejection


def test_middleware_binds_x_api_key_header():
    app = _RecordingApp()
    mw = auth.ClientKeyMiddleware(app)
    scope = _http_scope([(b"x-api-key", b"k2")])

    send, client_key_after = _run_middleware(mw, scope)

    assert app.client_keys == ["k2"]
    assert client_key_after == ""
    assert send.messages == []


def test_middleware_lowercases_header_names():
    app = _RecordingApp()
    mw = auth.ClientKeyMiddleware(app)
    scope = _http_scope([(b"Authorization", b"Bearer k3"),
                         (b"X-API-Key", b"other")])

    send, _ = _run_middleware(mw, scope)

    assert app.client_keys == ["k3"]
    assert send.messages == []


def test_middleware_keyless_request_passes_through_when_not_required():
    app = _RecordingApp()
    mw = auth.ClientKeyMiddleware(app)  # require_key=None, env unset
    scope = _http_scope([])

    send, client_key_after = _run_middleware(mw, scope)

    assert app.scopes == [scope]         # service-key fallback: app runs
    assert app.client_keys == [""]
    assert client_key_after == ""
    assert send.messages == []           # no 401


def test_middleware_rejects_keyless_request_with_constructor_flag():
    app = _RecordingApp()
    mw = auth.ClientKeyMiddleware(app, require_key=True)
    scope = _http_scope([])

    send, client_key_after = _run_middleware(mw, scope)

    assert app.scopes == []              # app NOT called
    assert client_key_after == ""
    assert len(send.messages) == 2
    start = send.messages[0]
    assert start["type"] == "http.response.start"
    assert start["status"] == 401
    assert (b"content-type", b"application/json") in start["headers"]
    body = json.loads(send.messages[1]["body"])
    assert "missing API key" in body["detail"]


def test_middleware_rejects_keyless_request_with_env_flag(monkeypatch):
    monkeypatch.setenv("RAG_MCP_REQUIRE_KEY", "1")
    app = _RecordingApp()
    mw = auth.ClientKeyMiddleware(app)  # require_key=None: reads env
    scope = _http_scope([])

    send, _ = _run_middleware(mw, scope)

    assert app.scopes == []
    assert len(send.messages) == 2
    assert send.messages[0]["type"] == "http.response.start"
    assert send.messages[0]["status"] == 401


def test_middleware_constructor_false_overrides_env_flag(monkeypatch):
    monkeypatch.setenv("RAG_MCP_REQUIRE_KEY", "1")
    app = _RecordingApp()
    mw = auth.ClientKeyMiddleware(app, require_key=False)
    scope = _http_scope([])

    send, client_key_after = _run_middleware(mw, scope)

    assert app.scopes == [scope]         # explicit False wins over env
    assert app.client_keys == [""]
    assert client_key_after == ""
    assert send.messages == []


def test_middleware_non_http_scope_passes_straight_through():
    app = _RecordingApp()
    mw = auth.ClientKeyMiddleware(app, require_key=True)
    scope = {"type": "lifespan"}

    send, client_key_after = _run_middleware(mw, scope)

    assert app.scopes == [scope]         # no header parsing, no rejection
    assert app.client_keys == [""]
    assert client_key_after == ""
    assert send.messages == []