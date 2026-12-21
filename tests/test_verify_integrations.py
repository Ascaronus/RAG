"""Tests for scripts/verify-integrations.py — fully offline.

The script is exercised against a local stub HTTP server (``http.server``
on 127.0.0.1, ephemeral port, daemon thread — the pattern from
test_notify.py) that mimics every endpoint the verifier talks to:
``/health``, ``/search``, the MCP streamable-HTTP endpoint (JSON-RPC
initialize / notifications/initialized / tools/list / tools/call) and the
Ollama ``/api/version`` + ``/api/generate`` pair. The MCP replies can be
served as ``text/event-stream`` (``data: {...}`` lines) per method to
cover the SSE branch of the reply parser.

The connection-refused case uses a closed loopback port; no external
network is ever touched.
"""
import importlib.util
import json
import os
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

# --- import the script by path (scripts/ is not a package) ----------------------

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SCRIPT_PATH = os.path.join(_REPO_ROOT, "scripts", "verify-integrations.py")

_spec = importlib.util.spec_from_file_location("verify_integrations", _SCRIPT_PATH)
assert _spec is not None and _spec.loader is not None
vi = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vi)


# --- stub server -------------------------------------------------------------------

class _StubHandler(BaseHTTPRequestHandler):
    """Serves the verifier endpoints and records every request.

    Per-test configuration lives in class attributes; the ``stub_server``
    fixture resets them before each test.
    """

    search_results: list = [{"id": "r1", "score": 0.9}]
    sse_methods: tuple = ()  # JSON-RPC methods whose reply is SSE-encoded
    tools: list | None = None  # None -> the default tool list
    tool_text: str = "backup.sh: restores the nightly backup"
    session_id: str = "test-session"
    ollama_version: str = "0.40.22"
    generate_response: str = "OK"
    requests: list = []

    @classmethod
    def reset(cls) -> None:
        cls.search_results = [{"id": "r1", "score": 0.9}]
        cls.sse_methods = ()
        cls.tools = None
        cls.tool_text = "backup.sh: restores the nightly backup"
        cls.session_id = "test-session"
        cls.ollama_version = "0.40.22"
        cls.generate_response = "OK"
        cls.requests = []

    def log_message(self, fmt, *args):
        pass  # keep the test output clean

    # --- plumbing ---------------------------------------------------------

    def _send(self, status: int, body: bytes = b"",
              content_type: str = "application/json",
              extra_headers: dict | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        for key, value in (extra_headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if body:
            self.wfile.write(body)

    def _send_json(self, status: int, payload, extra_headers: dict | None = None) -> None:
        self._send(status, json.dumps(payload).encode("utf-8"),
                   extra_headers=extra_headers)

    def _read_body(self) -> bytes:
        length = int(self.headers.get("Content-Length", 0) or 0)
        return self.rfile.read(length) if length else b""

    # --- endpoints ----------------------------------------------------------

    def do_GET(self):
        if self.path == "/health":
            self._send_json(200, {"status": "ok"})
        elif self.path == "/api/version":
            self._send_json(200, {"version": self.ollama_version})
        else:
            self._send_json(404, {"detail": "not found"})

    def do_POST(self):
        raw = self._read_body()
        type(self).requests.append({
            "path": self.path,
            "headers": {k.lower(): v for k, v in self.headers.items()},
            "body": raw,
        })
        if self.path == "/search":
            self._send_json(200, {"results": self.search_results})
        elif self.path == "/mcp":
            self._handle_mcp(raw)
        elif self.path == "/api/generate":
            self._send_json(200, {"model": "stub", "response": self.generate_response,
                                  "done": True})
        else:
            self._send_json(404, {"detail": "not found"})

    def _handle_mcp(self, raw: bytes) -> None:
        try:
            msg = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            msg = {}
        if not isinstance(msg, dict):
            msg = {}
        method = str(msg.get("method", ""))
        record = type(self).requests[-1]
        record["rpc_method"] = method
        record["session"] = record["headers"].get("mcp-session-id", "")

        if method == "initialize":
            self._send_mcp(200, {
                "jsonrpc": "2.0", "id": msg.get("id"),
                "result": {"protocolVersion": "2025-06-18", "capabilities": {},
                           "serverInfo": {"name": "rag", "version": "test"}},
            }, {"mcp-session-id": self.session_id})
        elif method == "notifications/initialized":
            self._send(202)  # Accepted, no body
        elif method == "tools/list":
            tools = self.tools if self.tools is not None else [
                {"name": "search_code", "description": "code search"},
                {"name": "search", "description": "hybrid search"},
                {"name": "list_repos", "description": "list repos"},
            ]
            self._send_mcp(200, {"jsonrpc": "2.0", "id": msg.get("id"),
                                 "result": {"tools": tools}})
        elif method == "tools/call":
            self._send_mcp(200, {
                "jsonrpc": "2.0", "id": msg.get("id"),
                "result": {"content": [{"type": "text", "text": self.tool_text}],
                           "isError": False},
            })
        else:
            self._send_mcp(200, {"jsonrpc": "2.0", "id": msg.get("id"),
                                 "error": {"code": -32601,
                                           "message": f"unknown method: {method}"}})

    def _send_mcp(self, status: int, payload: dict,
                  extra_headers: dict | None = None) -> None:
        """Reply as JSON or as SSE depending on the per-method stub config."""
        method = type(self).requests[-1].get("rpc_method", "")
        if method in self.sse_methods:
            body = b"data: " + json.dumps(payload).encode("utf-8") + b"\n\n"
            self._send(status, body, content_type="text/event-stream",
                       extra_headers=extra_headers)
        else:
            self._send_json(status, payload, extra_headers=extra_headers)


@pytest.fixture
def stub_server():
    _StubHandler.reset()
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
def stub_base(stub_server):
    host, port = stub_server.server_address[:2]
    return f"http://{host}:{port}"


def _config(stub_base: str, **overrides) -> vi.Config:
    """A Config pointing at the stub; small timeouts so failures stay fast."""
    params = dict(api_url=stub_base, mcp_url=stub_base + "/mcp",
                  api_key="stub-key-123", timeout=5.0, generate_timeout=5.0)
    params.update(overrides)
    return vi.Config(**params)


def _closed_port() -> int:
    """A loopback port nothing listens on (bind, read the port, close)."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _request(path: str) -> dict:
    return next(r for r in _StubHandler.requests if r["path"] == path)


# --- success path: every check against the stub ------------------------------------

def test_all_checks_pass_against_stub(stub_base, capsys):
    config = _config(stub_base, ollama_url=stub_base, model="stub-model")
    results = vi.run_checks(config)
    assert [r.status for r in results] == [vi.PASS] * 8
    assert [r.name for r in results] == [
        "rest_health", "rest_search", "mcp_initialize", "mcp_initialized_notify",
        "mcp_tools_list", "mcp_tool_call", "ollama_version", "ollama_generate",
    ]
    # The handshake state is carried between the MCP checks.
    assert config.mcp_session_id == "test-session"
    # One "STATUS  name: detail" line per check.
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 8
    assert lines[0].startswith("PASS  rest_health: ")
    assert lines[-1].startswith("PASS  ollama_generate: ")


def test_rest_search_sends_top_k_and_key(stub_base):
    result = vi.check_rest_search(_config(stub_base))
    assert result.status == vi.PASS
    request = _request("/search")
    # The result-count parameter of /search is top_k, never limit.
    assert json.loads(request["body"]) == {"query": "backup restore", "top_k": 3}
    assert request["headers"]["x-api-key"] == "stub-key-123"
    assert request["headers"]["content-type"] == "application/json"


def test_mcp_tool_call_sends_limit(stub_base):
    result = vi.check_mcp_tool_call(_config(stub_base))
    assert result.status == vi.PASS
    request = _request("/mcp")
    msg = json.loads(request["body"])
    assert msg["method"] == "tools/call"
    # The MCP tool parameter is limit (unlike the REST endpoint).
    assert msg["params"] == {"name": "search_code",
                             "arguments": {"query": "backup restore", "limit": 2}}


# --- SKIP paths ----------------------------------------------------------------------

def test_rest_search_skips_without_key(stub_base):
    result = vi.check_rest_search(_config(stub_base, api_key=""))
    assert result.status == vi.SKIP
    assert not [r for r in _StubHandler.requests if r["path"] == "/search"]


def test_ollama_checks_skip_when_not_configured(stub_base):
    config = _config(stub_base)  # no ollama_url, no model
    assert vi.check_ollama_version(config).status == vi.SKIP
    assert vi.check_ollama_generate(config).status == vi.SKIP


# --- WARN paths -----------------------------------------------------------------------

def test_rest_search_empty_index_warns(stub_base):
    _StubHandler.search_results = []
    result = vi.check_rest_search(_config(stub_base))
    assert result.status == vi.WARN
    assert "index empty" in result.detail


def test_tool_call_empty_content_warns(stub_base):
    _StubHandler.tool_text = ""
    result = vi.check_mcp_tool_call(_config(stub_base))
    assert result.status == vi.WARN


# --- FAIL paths ------------------------------------------------------------------------

def test_connection_refused_fails_without_crashing():
    port = _closed_port()
    config = vi.Config(api_url=f"http://127.0.0.1:{port}",
                       mcp_url=f"http://127.0.0.1:{port}/mcp",
                       api_key="k", timeout=2.0)
    assert vi.check_rest_health(config).status == vi.FAIL
    results = vi.run_checks(config)  # must not raise; every check reports
    assert len(results) == 8
    assert {r.status for r in results} <= {vi.FAIL, vi.SKIP}
    assert any(r.status == vi.FAIL for r in results)


def test_tools_list_missing_expected_tools_fails(stub_base):
    _StubHandler.tools = [{"name": "search_code"}]
    result = vi.check_mcp_tools_list(_config(stub_base))
    assert result.status == vi.FAIL
    assert "search" in result.detail


def test_tools_list_empty_fails(stub_base):
    _StubHandler.tools = []
    assert vi.check_mcp_tools_list(_config(stub_base)).status == vi.FAIL


# --- SSE reply parsing --------------------------------------------------------------------

def test_mcp_replies_as_sse_are_parsed(stub_base):
    _StubHandler.sse_methods = ("initialize", "tools/list", "tools/call")
    config = _config(stub_base)
    results = [vi.check_mcp_initialize(config),
               vi.check_mcp_initialized_notify(config),
               vi.check_mcp_tools_list(config),
               vi.check_mcp_tool_call(config)]
    assert [r.status for r in results] == [vi.PASS] * 4
    assert config.mcp_session_id == "test-session"
    # The session header is sent on every request after initialize.
    sessions = [r["session"] for r in _StubHandler.requests if r.get("rpc_method")]
    assert sessions == ["", "test-session", "test-session", "test-session"]


def test_parse_mcp_reply_handles_sse_and_json():
    sse = ('event: message\n'
           'data: {"jsonrpc": "2.0", "id": 1, "result": {"ok": true}}\n\n')
    assert vi._parse_mcp_reply(sse, "text/event-stream") == {
        "jsonrpc": "2.0", "id": 1, "result": {"ok": True}}
    assert vi._parse_mcp_reply('{"a": 1}', "application/json") == {"a": 1}
    assert vi._parse_mcp_reply("", "text/event-stream") is None
    assert vi._parse_mcp_reply("not json", "application/json") is None


# --- CLI / config resolution ----------------------------------------------------------------

def test_build_config_reads_env(monkeypatch):
    monkeypatch.setenv("RAG_API_URL", "http://env-api:8080")
    monkeypatch.setenv("RAG_MCP_URL", "http://env-mcp:8081/mcp")
    monkeypatch.setenv("OLLAMA_URL", "http://env-ollama:11434")
    monkeypatch.setenv("RAG_API_KEY", "env-key")
    config = vi.build_config(vi._parse_args([]))
    assert config.api_url == "http://env-api:8080"
    assert config.mcp_url == "http://env-mcp:8081/mcp"
    assert config.ollama_url == "http://env-ollama:11434"
    assert config.api_key == "env-key"
    assert config.timeout == vi.DEFAULT_TIMEOUT
    assert config.generate_timeout == vi.GENERATE_TIMEOUT


def test_build_config_flags_override_env(monkeypatch):
    monkeypatch.setenv("RAG_API_URL", "http://env-api:8080")
    args = vi._parse_args(["--api-url", "http://flag-api:1234", "--timeout", "3"])
    config = vi.build_config(args)
    assert config.api_url == "http://flag-api:1234"
    assert config.timeout == 3.0
    assert config.generate_timeout == 3.0


def test_main_exit_code_zero_on_success(stub_base, monkeypatch, capsys):
    monkeypatch.setenv("RAG_API_KEY", "stub-key-123")
    monkeypatch.delenv("OLLAMA_URL", raising=False)
    code = vi.main(["--api-url", stub_base, "--mcp-url", stub_base + "/mcp",
                    "--timeout", "5"])
    assert code == 0
    # The API key must never leak into the output.
    assert "stub-key-123" not in capsys.readouterr().out


def test_main_exit_code_one_on_failure(monkeypatch, capsys):
    port = _closed_port()
    monkeypatch.delenv("RAG_API_KEY", raising=False)
    monkeypatch.delenv("OLLAMA_URL", raising=False)
    code = vi.main(["--api-url", f"http://127.0.0.1:{port}",
                    "--mcp-url", f"http://127.0.0.1:{port}/mcp", "--timeout", "2"])
    assert code == 1
    assert "FAIL" in capsys.readouterr().out