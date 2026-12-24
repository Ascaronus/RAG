"""Tests for scripts/verify-integrations.py - fully offline.

The script is exercised against a local stub HTTP server (``http.server``
on 127.0.0.1, ephemeral port, daemon thread - the pattern from
test_notify.py) that mimics every endpoint the verifier talks to:
``/health``, ``/search``, the MCP streamable-HTTP endpoint (JSON-RPC
initialize / notifications/initialized / tools/list / tools/call /
resources/list / prompts/list, plus the client-key rejection when the stub
is configured to enforce auth) and the Ollama ``/api/version`` +
``/api/generate`` pair. The MCP replies can be served as
``text/event-stream`` (``data: {...}`` lines) per method to cover the SSE
branch of the reply parser.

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

from rag.mcp.toolnames import TOOL_NAMES

# --- import the script by path (scripts/ is not a package) ----------------------

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SCRIPT_PATH = os.path.join(_REPO_ROOT, "scripts", "verify-integrations.py")

_spec = importlib.util.spec_from_file_location("verify_integrations", _SCRIPT_PATH)
assert _spec is not None and _spec.loader is not None
vi = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vi)


# --- stub server -------------------------------------------------------------------

# Default stub payloads: the /search hit carries the full contract shape
# (path/source/url at the top level, as the real API answers), and the MCP
# server lists the two resources and two prompts it always registers.
_DEFAULT_SEARCH_RESULTS = [
    {"id": "r1", "score": 0.9, "path": "scripts/backup.sh",
     "source": "git", "url": "https://example.com/backup.sh"},
]
_DEFAULT_RESOURCES = [
    {"uri": "rag://status", "name": "Index status"},
    {"uri": "rag://sources", "name": "Indexed sources"},
]
_DEFAULT_PROMPTS = [
    {"name": "investigate_issue"},
    {"name": "explore_repo"},
]


def _client_key(headers: dict) -> str:
    """The MCP client key from request headers (mirrors rag.mcp.auth)."""
    auth = headers.get("authorization", "")
    if auth[:7].lower() == "bearer ":
        return auth[7:].strip()
    return headers.get("x-api-key", "").strip()


class _StubHandler(BaseHTTPRequestHandler):
    """Serves the verifier endpoints and records every request.

    Per-test configuration lives in class attributes; the ``stub_server``
    fixture resets them before each test.
    """

    search_results: list = list(_DEFAULT_SEARCH_RESULTS)
    sse_methods: tuple = ()  # JSON-RPC methods whose reply is SSE-encoded
    tools: list | None = None  # None -> the default (all canonical) tool list
    tool_text: str = "backup.sh: restores the nightly backup"
    session_id: str = "test-session"
    ollama_version: str = "0.40.22"
    generate_response: str = "OK"
    resources: list | None = None  # None -> the default 2-resource list
    prompts: list | None = None  # None -> the default 2-prompt list
    require_key: bool = False  # True -> reject a keyless initialize with 401
    rpc_error_methods: tuple = ()  # JSON-RPC methods answered with an error
    requests: list = []

    @classmethod
    def reset(cls) -> None:
        cls.search_results = list(_DEFAULT_SEARCH_RESULTS)
        cls.sse_methods = ()
        cls.tools = None
        cls.tool_text = "backup.sh: restores the nightly backup"
        cls.session_id = "test-session"
        cls.ollama_version = "0.40.22"
        cls.generate_response = "OK"
        cls.resources = None
        cls.prompts = None
        cls.require_key = False
        cls.rpc_error_methods = ()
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

        if method in self.rpc_error_methods:
            self._send_mcp(200, {"jsonrpc": "2.0", "id": msg.get("id"),
                                 "error": {"code": -32000, "message": "stub error"}})
        elif method == "initialize":
            # Mirror rag.mcp.auth.ClientKeyMiddleware: with require_key on,
            # a keyless request is rejected with 401 before any session.
            if self.require_key and not _client_key(record["headers"]):
                self._send_json(401, {"detail": "missing API key"})
            else:
                self._send_mcp(200, {
                    "jsonrpc": "2.0", "id": msg.get("id"),
                    "result": {"protocolVersion": "2025-06-18", "capabilities": {},
                               "serverInfo": {"name": "rag", "version": "test"}},
                }, {"mcp-session-id": self.session_id})
        elif method == "notifications/initialized":
            self._send(202)  # Accepted, no body
        elif method == "tools/list":
            tools = self.tools if self.tools is not None else [
                {"name": name, "description": f"stub {name}"} for name in TOOL_NAMES
            ]
            self._send_mcp(200, {"jsonrpc": "2.0", "id": msg.get("id"),
                                 "result": {"tools": tools}})
        elif method == "resources/list":
            resources = self.resources if self.resources is not None else _DEFAULT_RESOURCES
            self._send_mcp(200, {"jsonrpc": "2.0", "id": msg.get("id"),
                                 "result": {"resources": resources}})
        elif method == "prompts/list":
            prompts = self.prompts if self.prompts is not None else _DEFAULT_PROMPTS
            self._send_mcp(200, {"jsonrpc": "2.0", "id": msg.get("id"),
                                 "result": {"prompts": prompts}})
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
    assert [r.name for r in results] == [
        "rest_health", "rest_search", "rest_search_contract",
        "mcp_initialize", "mcp_initialized_notify", "mcp_tools_list",
        "mcp_tools_complete", "mcp_resources_list", "mcp_prompts_list",
        "mcp_tool_call", "mcp_auth", "ollama_version", "ollama_generate",
    ]
    # mcp_auth is the only opt-in check: SKIP without --require-key.
    assert [r.status for r in results] == [vi.PASS] * 10 + [vi.SKIP] + [vi.PASS] * 2
    # The handshake state is carried between the MCP checks.
    assert config.mcp_session_id == "test-session"
    # One "STATUS  name: detail" line per check.
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 13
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


def test_mcp_requests_carry_bearer_key_when_set(stub_base):
    """With a key configured, every MCP request authenticates the session.

    rag/mcp/auth.py binds the client key at initialize time; servers with
    RAG_MCP_REQUIRE_KEY=on reject keyless requests, so the whole MCP check
    family must send the key once RAG_API_KEY is set.
    """
    config = _config(stub_base)
    assert vi.check_mcp_initialize(config).status == vi.PASS
    vi.check_mcp_tools_list(config)
    mcp_requests = [r for r in _StubHandler.requests if r["path"] == "/mcp"]
    assert mcp_requests
    for request in mcp_requests:
        assert request["headers"].get("authorization") == "Bearer stub-key-123"


def test_mcp_requests_omit_auth_header_without_key(stub_base):
    config = _config(stub_base, api_key="")
    vi.check_mcp_initialize(config)
    request = next(r for r in _StubHandler.requests if r["path"] == "/mcp")
    assert "authorization" not in request["headers"]


# --- rest_search_contract ---------------------------------------------------------

def test_rest_search_contract_passes_on_full_shape(stub_base):
    result = vi.check_rest_search_contract(_config(stub_base))
    assert result.status == vi.PASS
    assert "1 result" in result.detail
    # Same request shape as rest_search: the contract is validated on the
    # very request external services implement.
    request = _request("/search")
    assert json.loads(request["body"]) == {"query": "backup restore", "top_k": 3}


def test_rest_search_contract_skips_without_key(stub_base):
    result = vi.check_rest_search_contract(_config(stub_base, api_key=""))
    assert result.status == vi.SKIP
    assert not [r for r in _StubHandler.requests if r["path"] == "/search"]


def test_rest_search_contract_empty_results_warns(stub_base):
    _StubHandler.search_results = []
    result = vi.check_rest_search_contract(_config(stub_base))
    assert result.status == vi.WARN
    assert "cannot validate contract on empty results" in result.detail


def test_rest_search_contract_missing_field_fails(stub_base):
    _StubHandler.search_results = [
        {"id": "r1", "path": "a.sh", "source": "git"},  # url missing
    ]
    result = vi.check_rest_search_contract(_config(stub_base))
    assert result.status == vi.FAIL
    assert "url" in result.detail


# --- mcp_tools_complete --------------------------------------------------------------

def test_tools_complete_passes_with_canonical_set(stub_base):
    result = vi.check_mcp_tools_complete(_config(stub_base))
    assert result.status == vi.PASS
    assert f"all {len(TOOL_NAMES)}" in result.detail


def test_tools_complete_warns_on_subset(stub_base):
    _StubHandler.tools = [{"name": name} for name in TOOL_NAMES[:5]]
    result = vi.check_mcp_tools_complete(_config(stub_base))
    assert result.status == vi.WARN
    # Every missing canonical name is listed in the detail.
    for name in TOOL_NAMES[5:]:
        assert name in result.detail


# --- mcp_resources_list / mcp_prompts_list ---------------------------------------------

def test_resources_list_passes_with_defaults(stub_base):
    result = vi.check_mcp_resources_list(_config(stub_base))
    assert result.status == vi.PASS
    assert "2 resource" in result.detail


def test_resources_list_empty_warns(stub_base):
    _StubHandler.resources = []
    result = vi.check_mcp_resources_list(_config(stub_base))
    assert result.status == vi.WARN


def test_resources_list_rpc_error_fails(stub_base):
    _StubHandler.rpc_error_methods = ("resources/list",)
    result = vi.check_mcp_resources_list(_config(stub_base))
    assert result.status == vi.FAIL
    assert "JSON-RPC error" in result.detail


def test_prompts_list_passes_with_defaults(stub_base):
    result = vi.check_mcp_prompts_list(_config(stub_base))
    assert result.status == vi.PASS
    assert "2 prompt" in result.detail


def test_prompts_list_empty_warns(stub_base):
    _StubHandler.prompts = []
    result = vi.check_mcp_prompts_list(_config(stub_base))
    assert result.status == vi.WARN


# --- mcp_auth (opt-in via --require-key) ------------------------------------------------

def test_mcp_auth_skips_without_flag(stub_base):
    result = vi.check_mcp_auth(_config(stub_base))
    assert result.status == vi.SKIP
    assert "auth check disabled" in result.detail
    assert not [r for r in _StubHandler.requests if r["path"] == "/mcp"]


def test_mcp_auth_passes_when_enforced(stub_base):
    _StubHandler.require_key = True
    config = _config(stub_base, require_key=True)
    result = vi.check_mcp_auth(config)
    assert result.status == vi.PASS
    # Two probes: keyless (rejected) and with the key (accepted).
    inits = [r for r in _StubHandler.requests if r.get("rpc_method") == "initialize"]
    assert len(inits) == 2
    assert "authorization" not in inits[0]["headers"]
    assert inits[1]["headers"]["authorization"] == "Bearer stub-key-123"
    # The key never leaks into the detail; the session state is untouched.
    assert "stub-key-123" not in result.detail
    assert config.mcp_session_id == ""


def test_mcp_auth_fails_when_not_enforced(stub_base):
    # Default stub: the keyless initialize succeeds -> auth is not enforced.
    result = vi.check_mcp_auth(_config(stub_base, require_key=True))
    assert result.status == vi.FAIL
    assert "auth not enforced" in result.detail


def test_mcp_auth_warns_without_key_to_probe(stub_base):
    _StubHandler.require_key = True
    result = vi.check_mcp_auth(_config(stub_base, require_key=True, api_key=""))
    assert result.status == vi.WARN


# --- drift guard -------------------------------------------------------------------------

def test_expected_tools_mirror_toolnames():
    # The script hardcodes the canonical list (standalone, stdlib only);
    # it must stay identical to rag/mcp/toolnames.py::TOOL_NAMES.
    assert vi._EXPECTED_TOOLS == TOOL_NAMES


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
    assert len(results) == 13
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
    _StubHandler.sse_methods = ("initialize", "tools/list", "tools/call",
                                "resources/list", "prompts/list")
    config = _config(stub_base)
    results = [vi.check_mcp_initialize(config),
               vi.check_mcp_initialized_notify(config),
               vi.check_mcp_tools_list(config),
               vi.check_mcp_tool_call(config),
               vi.check_mcp_resources_list(config),
               vi.check_mcp_prompts_list(config)]
    assert [r.status for r in results] == [vi.PASS] * 6
    assert config.mcp_session_id == "test-session"
    # The session header is sent on every request after initialize.
    sessions = [r["session"] for r in _StubHandler.requests if r.get("rpc_method")]
    assert sessions == ["", "test-session", "test-session", "test-session",
                        "test-session", "test-session"]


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


def test_build_config_require_key_flag():
    # The auth probe is opt-in: off by default, on with --require-key.
    assert vi.build_config(vi._parse_args([])).require_key is False
    assert vi.build_config(vi._parse_args(["--require-key"])).require_key is True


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