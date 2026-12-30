"""Direct tests for the RAG MCP server surface: tools, resources, prompts.

Covers: tool registration and ToolAnnotations over the MCP protocol (in-memory
client session via create_connected_server_and_client_session, no network),
tool calls through the protocol with a stubbed server._api, request payload
construction (nested filters, hybrid flag, limit clamping, max_tokens
passthrough), the RAG_MCP_TOOLS subset/fail-fast policy (module reload with a
controlled env — the variable is read at import), the document tools
(get_document/get_related: payload, rendering, the untrusted wrapper, and
the REST equivalence of the allowed/denied/absent answers with the client
key forwarding), resource reads (rag://status, rag://sources, error
propagation) and prompt rendering. API error handling (HTTPError / URLError
to RuntimeError) included. The network is never touched.
"""
import ast
import asyncio
import importlib
import io
import json
from pathlib import Path
import urllib.error
import urllib.request

import pytest

pytest.importorskip("mcp")

from mcp.shared.exceptions import McpError  # noqa: E402
from mcp.shared.memory import create_connected_server_and_client_session  # noqa: E402
from pydantic import AnyUrl  # noqa: E402

from rag.mcp import auth, server  # noqa: E402

# Canned /status response shaped like the real API payload.
_STATUS = {
    "collection": "rag",
    "points": 1234,
    "embed_model": "bge-m3",
    "embed_dim": 1024,
    "max_context_tokens": 8192,
    "by_source": {"git": 900, "youtrack": 334},
    "by_repo": {"Ascaronus/RAG": 700, "Ascaronus/Tamir-Balkan": 534},
}

# Canned /search response with two hits.
_SEARCH = {
    "results": [
        {
            "repo": "Ascaronus/RAG",
            "path": "rag/mcp/server.py",
            "chunk": 3,
            "score": 0.87,
            "tokens": 120,
            "source": "git",
            "kind": "function",
            "title": "search_code",
            "commit": "abc1234",
            "text": "def search_code(query, repo=''): return _api('/search', {})",
        },
        {
            "repo": "Ascaronus/RAG",
            "path": "docs/AGENTS.md",
            "chunk": 7,
            "score": 0.61,
            "tokens": 88,
            "source": "git",
            "commit": "deadbee",
            "text": "The MCP server proxies the retrieval API.",
        },
    ],
    "tokens": 412,
    "budget": 2048,
    "hybrid": False,
    "dense_hits": 12,
    "lexical_hits": 3,
}


# ---------------- helpers ------------------------------------------------------

def _protocol_server():
    """The object to hand to the in-memory session helper.

    SDK 1.13 takes the low-level Server only (FastMCP keeps it in
    ``_mcp_server``); newer 1.x releases also accept FastMCP directly.
    Passing the low-level server keeps the tests working across the whole
    allowed ``mcp>=1.13,<2`` range.
    """
    return getattr(server.mcp, "_mcp_server", server.mcp)


def _list_tools():
    """tools/list over an in-memory session; returns ListToolsResult."""

    async def main():
        async with create_connected_server_and_client_session(_protocol_server()) as session:
            return await session.list_tools()

    return asyncio.run(main())


def _call_tool(name, arguments):
    """Call one tool over an in-memory session; returns CallToolResult."""

    async def main():
        async with create_connected_server_and_client_session(_protocol_server()) as session:
            return await session.call_tool(name, arguments)

    return asyncio.run(main())


def _result_text(result):
    """Concatenate the text of every content block of a CallToolResult."""
    return "".join(item.text for item in result.content)


def _capture_payload(monkeypatch, response=None):
    """Replace server._api with a recorder; return the list of (path, payload)."""
    calls = []

    def fake_api(path, payload):
        calls.append((path, payload))
        return response if response is not None else {"results": []}

    monkeypatch.setattr(server, "_api", fake_api)
    return calls


# Every tool name the default (unset RAG_MCP_TOOLS) surface must expose.
# Kept in sync with rag.mcp.toolnames.TOOL_NAMES (the canonical list); the
# drift is guarded by tests/test_mcp_tools_control.py.
ALL_TOOL_NAMES = {
    "search_code", "list_repos", "search", "search_issues", "search_test_cases",
    "search_documents", "search_logs", "list_sources", "list_knowledge_bases",
    "get_index_status", "get_source_status", "get_document", "get_related",
    "list_documents",
    # agent memory / lessons learned (ADR-0004)
    "save_lesson", "search_lessons", "update_lesson", "invalidate_lesson",
    "confirm_lesson", "report_lesson_feedback",
}

TOOL_TITLES = {
    "search_code": "Search indexed sources",
    "list_repos": "List indexed repositories",
    "search": "Search indexed sources",
    "search_issues": "Search issues and defects",
    "search_test_cases": "Search test cases",
    "search_documents": "Search documents and pages",
    "search_logs": "Search logs",
    "list_sources": "List indexed sources",
    "list_knowledge_bases": "List knowledge bases",
    "get_index_status": "Get index status",
    "get_source_status": "Get source status",
    "get_document": "Get full document",
    "get_related": "Get related documents",
    "list_documents": "List indexed documents",
    # agent memory / lessons learned (ADR-0004)
    "search_lessons": "Search saved lessons",
    "save_lesson": "Save a lesson",
    "update_lesson": "Update a lesson revision",
    "confirm_lesson": "Confirm a lesson",
    "invalidate_lesson": "Invalidate a lesson",
    "report_lesson_feedback": "Report lesson feedback",
}

# The lesson tools write the memory store (ADR-0004): readOnlyHint False for
# the mutations and the idempotency hints per the contract -- save/update are
# not idempotent (a repeated update creates a new revision), confirm/
# invalidate are (a repeated call leaves the same state),
# report_lesson_feedback is not either (every call appends one audit fact,
# even though the lesson record itself never changes). Every tool carries
# all four hints as explicit booleans.
LESSON_TOOL_HINTS = {
    "search_lessons": {"readOnlyHint": True, "destructiveHint": False,
                       "idempotentHint": True, "openWorldHint": False},
    "save_lesson": {"readOnlyHint": False, "destructiveHint": False,
                    "idempotentHint": False, "openWorldHint": False},
    "update_lesson": {"readOnlyHint": False, "destructiveHint": False,
                      "idempotentHint": False, "openWorldHint": False},
    "confirm_lesson": {"readOnlyHint": False, "destructiveHint": False,
                       "idempotentHint": True, "openWorldHint": False},
    "invalidate_lesson": {"readOnlyHint": False, "destructiveHint": False,
                          "idempotentHint": True, "openWorldHint": False},
    "report_lesson_feedback": {"readOnlyHint": False, "destructiveHint": False,
                               "idempotentHint": False,
                               "openWorldHint": False},
}

# The five search tools added by the universal-interface increment.
NEW_SEARCH_TOOLS = ["search", "search_issues", "search_test_cases",
                    "search_documents", "search_logs"]

# /status payload shaped like the real API response, with every section the
# status tools render (by_kb included per the frozen facet contract).
_STATUS_FULL = {
    "collection": "rag",
    "points": 1234,
    "indexed": True,
    "embed_model": "bge-m3",
    "embed_dim": 1024,
    "embed_model_loaded": True,
    "max_context_tokens": 8192,
    "by_source": {"git": 900, "youtrack": 334},
    "by_kb": {"team-a": 700, "default": 534},
    "by_repo": {"Ascaronus/RAG": 700, "Ascaronus/Tamir-Balkan": 534},
    "sources": {
        "Ascaronus/RAG": {
            "last_attempt_at": "2026-12-21T10:00:00Z",
            "last_attempt_result": "ok",
            "last_attempt_error": None,
            "last_success_at": "2026-12-21T09:55:00Z",
            "documents": 120,
            "chunks": 700,
            "failed": 0,
        },
        "youtrack:tracker": {
            "last_attempt_at": "2026-12-21T10:05:00Z",
            "last_attempt_result": "error",
            "last_attempt_error": "connection refused",
            "last_success_at": None,
            "documents": None,
            "chunks": None,
            "failed": None,
        },
    },
    "history": {"enabled": False, "points": 0},
    "embed_models": {
        "default": "bge-m3",
        "entries": [
            {"name": "bge-m3", "model": "m-bge", "dim": 1024,
             "collection": "rag", "default": True, "points": 1234},
        ],
    },
    "lexical": {"enabled": True, "points": 1200},
}


@pytest.fixture
def reload_server(monkeypatch):
    """Reload rag.mcp.server (RAG_MCP_TOOLS is read at import) and restore.

    RAG_MCP_TOOLS is parsed once at module import, so subset/fail-fast tests
    must reload the module under a controlled env. The teardown always reloads
    with a clean env, so a subset or a failed import can never leak into the
    tests that follow.
    """
    def _reload(env=None):
        monkeypatch.delenv("RAG_MCP_TOOLS", raising=False)
        for key, value in (env or {}).items():
            monkeypatch.setenv(key, value)
        importlib.reload(server)

    yield _reload
    monkeypatch.delenv("RAG_MCP_TOOLS", raising=False)
    importlib.reload(server)


def _list_resources():
    """resources/list over an in-memory session; returns ListResourcesResult."""

    async def main():
        async with create_connected_server_and_client_session(_protocol_server()) as session:
            return await session.list_resources()

    return asyncio.run(main())


def _list_prompts():
    """prompts/list over an in-memory session; returns ListPromptsResult."""

    async def main():
        async with create_connected_server_and_client_session(_protocol_server()) as session:
            return await session.list_prompts()

    return asyncio.run(main())


def _read_resource(uri):
    """resources/read over an in-memory session; returns ReadResourceResult."""

    async def main():
        async with create_connected_server_and_client_session(_protocol_server()) as session:
            return await session.read_resource(AnyUrl(uri))

    return asyncio.run(main())


def _get_prompt(name, arguments):
    """prompts/get over an in-memory session; returns GetPromptResult."""

    async def main():
        async with create_connected_server_and_client_session(_protocol_server()) as session:
            return await session.get_prompt(name, arguments)

    return asyncio.run(main())


def _prompt_text(result):
    """Concatenate the text of every text message of a GetPromptResult."""
    return "\n".join(m.content.text for m in result.messages
                     if getattr(m.content, "type", "") == "text")


# ---------------- a) registration and annotations ------------------------------

def _is_mcp_tool_call(node):
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "tool"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "mcp"
    )


def _assert_direct_tool_annotations(function_node, expected_title,
                                    expected_hints=None):
    """Validate one direct decorator and literal ToolAnnotations fields."""
    assert len(function_node.decorator_list) == 1
    decorator = function_node.decorator_list[0]
    assert _is_mcp_tool_call(decorator)
    assert not decorator.args
    assert len(decorator.keywords) == 1
    annotation_keyword = decorator.keywords[0]
    assert annotation_keyword.arg == "annotations"

    annotations = annotation_keyword.value
    assert isinstance(annotations, ast.Call)
    assert isinstance(annotations.func, ast.Name)
    assert annotations.func.id == "ToolAnnotations"
    assert not annotations.args
    fields = {}
    for keyword in annotations.keywords:
        assert keyword.arg is not None and keyword.arg not in fields
        fields[keyword.arg] = keyword.value
    assert set(fields) == {
        "title", "readOnlyHint", "destructiveHint", "idempotentHint",
        "openWorldHint",
    }

    title = fields["title"]
    assert isinstance(title, ast.Constant)
    assert isinstance(title.value, str) and title.value == expected_title
    if expected_hints is None:
        # the historical default: every retrieval/status/document tool only
        # reads the index
        expected_hints = {
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        }
    for field, expected in expected_hints.items():
        value = fields[field]
        assert isinstance(value, ast.Constant)
        # bool is exact: 0, 1, "false", and SDK defaults are not accepted.
        assert type(value.value) is bool and value.value is expected


def test_all_tools_have_direct_literal_annotation_decorators():
    source = Path(__file__).resolve().parents[1] / "rag" / "mcp" / "server.py"
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    functions = {
        node.name: node for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    assert set(TOOL_TITLES) == ALL_TOOL_NAMES
    decorator_calls = []
    for name, title in TOOL_TITLES.items():
        function_node = functions[name]
        _assert_direct_tool_annotations(function_node, title,
                                        LESSON_TOOL_HINTS.get(name))
        decorator_calls.extend(function_node.decorator_list)

    # No second decorator or out-of-decorator mcp.tool registration is allowed.
    assert len(decorator_calls) == len(ALL_TOOL_NAMES)
    for node in ast.walk(tree):
        if _is_mcp_tool_call(node):
            assert any(node is decorator for decorator in decorator_calls)


def test_tools_list_default_has_every_tool(reload_server):
    # RAG_MCP_TOOLS is read at import: reload under a clean env so the
    # default assertion never depends on the host environment.
    reload_server()
    names = {tool.name for tool in _list_tools().tools}
    assert names == ALL_TOOL_NAMES


def test_reload_replaces_baseline_without_duplicate_tools(reload_server):
    reload_server({"RAG_MCP_TOOLS": "list_repos, search"})
    assert set(server._tool_manager._tools) == {"list_repos", "search"}

    reload_server()
    tools = _list_tools().tools
    names = [tool.name for tool in tools]
    assert len(names) == len(ALL_TOOL_NAMES)
    assert len(set(names)) == len(names)
    assert set(names) == ALL_TOOL_NAMES
    assert set(server._tool_manager._tools) == ALL_TOOL_NAMES


@pytest.mark.parametrize("tool_name", ["search_code", "list_repos"])
def test_tool_annotations_are_declared(tool_name):
    tools = {tool.name: tool for tool in _list_tools().tools}
    ann = tools[tool_name].annotations
    assert ann is not None
    # All four hints must be explicit booleans, not SDK defaults.
    assert isinstance(ann.readOnlyHint, bool) and ann.readOnlyHint is True
    assert isinstance(ann.destructiveHint, bool) and ann.destructiveHint is False
    assert isinstance(ann.idempotentHint, bool) and ann.idempotentHint is True
    assert isinstance(ann.openWorldHint, bool) and ann.openWorldHint is False


def test_search_code_input_schema():
    tools = {tool.name: tool for tool in _list_tools().tools}
    schema = tools["search_code"].inputSchema
    assert schema["type"] == "object"
    assert set(schema["properties"]) == {
        "query", "repo", "source", "kb", "limit", "max_tokens", "hybrid",
        "model", "models"}
    # Only query has no default: everything else is optional.
    assert schema.get("required") == ["query"]


# ---------------- b) calls through the MCP protocol ----------------------------

def test_search_code_via_protocol_formats_hits(monkeypatch):
    monkeypatch.setattr(server, "_api", lambda path, payload: _SEARCH)
    result = _call_tool("search_code", {"query": "annotations"})
    assert result.isError is False
    text = _result_text(result)
    assert text.count("###") == 2
    assert "Ascaronus/RAG" in text
    assert "abc1234" in text and "deadbee" in text
    assert "def search_code(query" in text
    assert "[context: 412 tokens of budget 2048; hybrid=False]" in text


def test_search_code_via_protocol_empty_result(monkeypatch):
    monkeypatch.setattr(server, "_api", lambda path, payload: {
        "results": [], "dense_hits": 5, "lexical_hits": 0})
    result = _call_tool("search_code", {"query": "nothing"})
    assert result.isError is False
    text = _result_text(result)
    assert "Nothing found. Sources scanned: dense=5, lexical=0" in text


def test_list_repos_via_protocol_formats_status(monkeypatch):
    monkeypatch.setattr(server, "_api", lambda path, payload: _STATUS)
    result = _call_tool("list_repos", {})
    assert result.isError is False
    text = _result_text(result)
    assert "Collection: rag, chunks: 1234" in text
    assert "Model: bge-m3" in text
    assert "By sources: git=900, youtrack=334" in text
    assert "Ascaronus/RAG: 700 chunks" in text
    assert "Ascaronus/Tamir-Balkan: 534 chunks" in text


def test_list_repos_via_protocol_empty_index(monkeypatch):
    monkeypatch.setattr(server, "_api", lambda path, payload: {
        "collection": "rag", "points": 0, "embed_model": "bge-m3",
        "embed_dim": 1024, "max_context_tokens": 8192})
    result = _call_tool("list_repos", {})
    assert result.isError is False
    assert _result_text(result) == "Index empty."


def test_list_repos_multi_model_plan_lines(monkeypatch):
    # plan item 34: a multi-entry plan gets extra lines (name -> collection)
    status = dict(_STATUS, embed_models={
        "default": "minilm",
        "entries": [
            {"name": "minilm", "model": "m-mini", "dim": 384,
             "collection": "code_minilm", "default": True, "points": 7},
            {"name": "bge", "model": "m-bge", "dim": 768,
             "collection": "code_bge", "default": False, "points": 3},
        ],
    })
    monkeypatch.setattr(server, "_api", lambda path, payload: status)
    result = _call_tool("list_repos", {})
    assert result.isError is False
    text = _result_text(result)
    assert "Embed models:" in text
    assert "minilm -> code_minilm (default)" in text
    assert "bge -> code_bge" in text
    # the historical lines are still there
    assert "Collection: rag, chunks: 1234" in text
    assert "Model: bge-m3" in text


def test_list_repos_single_entry_plan_keeps_the_historical_output(monkeypatch):
    # one planned entry is the default: the output stays byte-for-byte old
    status = dict(_STATUS, embed_models={
        "default": "default",
        "entries": [{"name": "default", "model": "bge-m3", "dim": 1024,
                     "collection": "rag", "default": True, "points": 1234}],
    })
    monkeypatch.setattr(server, "_api", lambda path, payload: status)
    with_plan = _result_text(_call_tool("list_repos", {}))
    monkeypatch.setattr(server, "_api", lambda path, payload: _STATUS)
    without = _result_text(_call_tool("list_repos", {}))
    assert with_plan == without
    assert "Embed models:" not in with_plan


def test_search_code_via_protocol_api_error_is_flagged(monkeypatch):
    def boom(path, payload):
        raise RuntimeError(
            "API http://api:8080/search unavailable: connection refused. "
            "Check RAG_API_URL (inside the compose network it is http://api:8080).")

    monkeypatch.setattr(server, "_api", boom)
    result = _call_tool("search_code", {"query": "x"})
    assert result.isError is True
    assert "unavailable" in _result_text(result)


# ---------------- c) request payload construction ------------------------------

def test_search_code_builds_nested_filters(monkeypatch):
    calls = _capture_payload(monkeypatch)
    server.search_code(query="q", repo="Ascaronus/RAG", source="git", kb="tamir")
    assert len(calls) == 1
    path, payload = calls[0]
    assert path == "/search"
    # Known API contract: filters must be nested, never top-level.
    assert payload["filters"] == {"repo": "Ascaronus/RAG", "source": "git", "kb": "tamir"}
    for key in ("repo", "source", "kb"):
        assert key not in payload


def test_search_code_hybrid_flag_only_when_true(monkeypatch):
    calls = _capture_payload(monkeypatch)
    server.search_code(query="q", hybrid=True)
    assert calls[0][1]["hybrid"] is True
    server.search_code(query="q")
    assert "hybrid" not in calls[1][1]


@pytest.mark.parametrize("limit,expected_top_k", [(0, 1), (50, 20), (3, 3)])
def test_search_code_clamps_limit(monkeypatch, limit, expected_top_k):
    calls = _capture_payload(monkeypatch)
    server.search_code(query="q", limit=limit)
    assert calls[0][1]["top_k"] == expected_top_k


def test_search_code_passes_query_and_max_tokens(monkeypatch):
    calls = _capture_payload(monkeypatch)
    server.search_code(query="how does auth work", max_tokens=1234)
    assert calls[0][1]["query"] == "how does auth work"
    assert calls[0][1]["max_tokens"] == 1234


def test_search_code_model_keys_only_when_set(monkeypatch):
    # plan item 34: the selection keys ride along only when set, so the
    # payload stays byte-for-byte the historical one otherwise
    calls = _capture_payload(monkeypatch)
    server.search_code(query="q")
    assert "model" not in calls[0][1] and "models" not in calls[0][1]
    server.search_code(query="q", model="bge")
    assert calls[1][1]["model"] == "bge"
    assert "models" not in calls[1][1]
    server.search_code(query="q", model="  ")  # blank: still absent
    assert "model" not in calls[2][1] and "models" not in calls[2][1]


def test_search_code_models_splits_drops_blanks_and_dedups(monkeypatch):
    calls = _capture_payload(monkeypatch)
    server.search_code(query="q", models="minilm, bge ,,minilm")
    assert calls[0][1]["models"] == ["minilm", "bge"]
    assert "model" not in calls[0][1]
    server.search_code(query="q", models=" ,, ")  # all-blank: absent
    assert "models" not in calls[1][1]
    server.search_code(query="q", models="")
    assert "models" not in calls[2][1]


# ---------------- d) API error handling ----------------------------------------

def test_api_http_error_becomes_runtime_error_with_code(monkeypatch):
    def fake_urlopen(req, timeout=None):
        raise urllib.error.HTTPError(
            server.API_URL + "/search", 500, "Internal Server Error", {},
            io.BytesIO(b'{"detail": "boom"}'))

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(RuntimeError) as excinfo:
        server._api("/search", {"query": "q"})
    message = str(excinfo.value)
    assert "HTTP 500" in message
    assert "boom" in message


def test_api_url_error_becomes_runtime_error_with_hint(monkeypatch):
    def fake_urlopen(req, timeout=None):
        raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(RuntimeError) as excinfo:
        server.list_repos()
    message = str(excinfo.value)
    assert "unavailable" in message
    assert "RAG_API_URL" in message


# ---------------- e) the expanded surface: annotations and schemas ---------------

@pytest.mark.parametrize("tool_name,title", [
    ("search", "Search indexed sources"),
    ("search_issues", "Search issues and defects"),
    ("search_test_cases", "Search test cases"),
    ("search_documents", "Search documents and pages"),
    ("search_logs", "Search logs"),
    ("list_sources", "List indexed sources"),
    ("list_knowledge_bases", "List knowledge bases"),
    ("get_index_status", "Get index status"),
    ("get_source_status", "Get source status"),
])
def test_new_tool_annotations_and_titles(tool_name, title):
    tools = {tool.name: tool for tool in _list_tools().tools}
    ann = tools[tool_name].annotations
    assert ann is not None
    assert ann.title == title
    # All four hints must be explicit booleans, not SDK defaults.
    assert isinstance(ann.readOnlyHint, bool) and ann.readOnlyHint is True
    assert isinstance(ann.destructiveHint, bool) and ann.destructiveHint is False
    assert isinstance(ann.idempotentHint, bool) and ann.idempotentHint is True
    assert isinstance(ann.openWorldHint, bool) and ann.openWorldHint is False


@pytest.mark.parametrize("tool_name,expected_props", [
    ("search", {"query", "source", "kind", "repo", "kb", "path_prefix",
                "space", "history", "updated_from", "updated_to",
                "limit", "max_tokens", "hybrid", "model", "models",
                "providers"}),
    ("search_issues", {"query", "source", "limit", "max_tokens", "hybrid"}),
    ("search_test_cases", {"query", "source", "limit", "max_tokens", "hybrid"}),
    ("search_documents", {"query", "source", "limit", "max_tokens", "hybrid"}),
    ("search_logs", {"query", "limit", "max_tokens", "hybrid"}),
    ("list_sources", set()),
    ("list_knowledge_bases", set()),
    ("get_index_status", set()),
    ("get_source_status", {"source"}),
])
def test_new_tool_input_schema(tool_name, expected_props):
    tools = {tool.name: tool for tool in _list_tools().tools}
    schema = tools[tool_name].inputSchema
    assert schema["type"] == "object"
    assert set(schema["properties"]) == expected_props
    # Only query has no default in the search tools; the status tools take none.
    expected_required = ["query"] if "query" in expected_props else []
    assert (schema.get("required") or []) == expected_required


# ---------------- f) payload construction of the new search tools ----------------

def test_search_builds_full_nested_filters(monkeypatch):
    calls = _capture_payload(monkeypatch)
    server.search(query="q", source="git", kind="function", repo="org/repo",
                  kb="team-a", path_prefix="rag/mcp")
    path, payload = calls[0]
    assert path == "/search"
    assert payload["query"] == "q"
    assert payload["top_k"] == 3
    assert payload["max_tokens"] == 2048
    # Known API contract: filters must be nested, never top-level.
    assert payload["filters"] == {"source": "git", "kind": "function",
                                  "repo": "org/repo", "kb": "team-a",
                                  "path_prefix": "rag/mcp"}
    for key in ("source", "kind", "repo", "kb", "path_prefix"):
        assert key not in payload


def test_search_omits_blank_filters_and_unknown_history(monkeypatch):
    calls = _capture_payload(monkeypatch)
    server.search(query="q", source="  ", kind="", repo="", kb="",
                  path_prefix="", history="")
    assert "filters" not in calls[0][1]


def test_search_forwards_space_and_update_window(monkeypatch):
    calls = _capture_payload(monkeypatch)
    server.search(query="q", space="PROJ", updated_from=100, updated_to=200)
    path, payload = calls[0]
    assert path == "/search"
    assert payload["filters"] == {"space": "PROJ", "updated_from": 100,
                                  "updated_to": 200}
    # a blank space and zero bounds keep the keys unset (the API defaults)
    server.search(query="q", space="  ", updated_from=0, updated_to=0)
    assert "filters" not in calls[1][1]
    # Only the two explicit non-default history values are forwarded;
    # anything else (including "current", the API default) is treated as unset.
    server.search(query="q", history="current")
    assert "filters" not in calls[1][1]
    server.search(query="q", history="garbage")
    assert "filters" not in calls[2][1]


def test_search_history_values(monkeypatch):
    calls = _capture_payload(monkeypatch)
    server.search(query="q", history="history")
    assert calls[0][1]["filters"] == {"history": "history"}
    server.search(query="q", history="  all  ")
    assert calls[1][1]["filters"] == {"history": "all"}


def test_search_model_keys_semantics_like_search_code(monkeypatch):
    calls = _capture_payload(monkeypatch)
    server.search(query="q")
    assert "model" not in calls[0][1] and "models" not in calls[0][1]
    server.search(query="q", model="  ")  # blank: still absent
    assert "model" not in calls[1][1]
    server.search(query="q", model="bge", models="minilm, bge ,,minilm")
    assert calls[2][1]["model"] == "bge"
    assert calls[2][1]["models"] == ["minilm", "bge"]


def test_search_provider_keys_semantics(monkeypatch):
    calls = _capture_payload(monkeypatch)
    server.search(query="q")
    assert "providers" not in calls[0][1]
    server.search(query="q", providers="  ")  # blank: still absent
    assert "providers" not in calls[1][1]
    server.search(query="q", providers="txtai, local ,,txtai")
    assert calls[2][1]["providers"] == ["txtai", "local"]


def test_render_search_reports_provider_routing(monkeypatch):
    # a multi-provider answer: the hit header names the provider, merged
    # hits list every origin, the footer reports the routing and partiality
    res = {"results": [{"path": "a.py", "repo": "r", "text": "t", "tokens": 3,
                        "score": 0.5, "provider": "local",
                        "sources": [{"provider": "local", "rank": 1},
                                    {"provider": "txtai", "rank": 2}]}],
           "tokens": 3, "budget": 100, "hybrid": False,
           "providers": {"used": ["local", "txtai"], "partial": True}}
    out = server._render_search(res)
    assert "provider=local" in out
    assert "merged from: local#1, txtai#2" in out
    assert "providers=local,txtai (partial)" in out


def test_render_search_local_only_shape_unchanged():
    # the historical local-only response renders byte-for-byte as before
    res = {"results": [{"path": "a.py", "repo": "r", "text": "t", "tokens": 3,
                        "score": 0.5}],
           "tokens": 3, "budget": 100, "hybrid": False}
    out = server._render_search(res)
    assert "provider" not in out
    assert "merged from" not in out


@pytest.mark.parametrize("tool_name,preset", [
    ("search_issues", {"kind": "issue"}),
    ("search_test_cases", {"kind": "testcase"}),
    ("search_documents", {"kind": ["document", "page"]}),
    ("search_logs", {"source": "logs"}),
])
def test_preset_tools_carry_fixed_filters(monkeypatch, tool_name, preset):
    calls = _capture_payload(monkeypatch)
    fn = getattr(server, tool_name)
    # The preset filter is always there, even without any further argument.
    fn(query="q")
    assert calls[0][1]["filters"] == preset
    # An optional source (logs has none) joins the preset.
    if tool_name != "search_logs":
        fn(query="q", source="git")
        assert calls[1][1]["filters"] == dict(preset, source="git")


def test_preset_tools_payload_shape(monkeypatch):
    calls = _capture_payload(monkeypatch)
    server.search_issues(query="login broken", limit=50, max_tokens=1234, hybrid=True)
    path, payload = calls[0]
    assert path == "/search"
    assert payload["query"] == "login broken"
    assert payload["top_k"] == 20  # clamped
    assert payload["max_tokens"] == 1234
    assert payload["hybrid"] is True
    assert payload["filters"] == {"kind": "issue"}


@pytest.mark.parametrize("tool_name", NEW_SEARCH_TOOLS)
@pytest.mark.parametrize("limit,expected_top_k", [(0, 1), (50, 20), (3, 3)])
def test_new_search_tools_clamp_limit(monkeypatch, tool_name, limit, expected_top_k):
    calls = _capture_payload(monkeypatch)
    getattr(server, tool_name)(query="q", limit=limit)
    assert calls[0][1]["top_k"] == expected_top_k


@pytest.mark.parametrize("tool_name", NEW_SEARCH_TOOLS)
def test_new_search_tools_empty_result_render(monkeypatch, tool_name):
    monkeypatch.setattr(server, "_api", lambda path, payload: {
        "results": [], "dense_hits": 5, "lexical_hits": 0})
    result = _call_tool(tool_name, {"query": "nothing"})
    assert result.isError is False
    text = _result_text(result)
    assert "Nothing found. Sources scanned: dense=5, lexical=0" in text
    assert "Refine the query or remove the filter." in text


def test_search_via_protocol_formats_hits_like_search_code(monkeypatch):
    monkeypatch.setattr(server, "_api", lambda path, payload: _SEARCH)
    result = _call_tool("search", {"query": "annotations"})
    assert result.isError is False
    text = _result_text(result)
    assert text.count("###") == 2
    assert "Ascaronus/RAG" in text
    assert "abc1234" in text and "deadbee" in text
    assert "[context: 412 tokens of budget 2048; hybrid=False]" in text


# ---------------- g) status tools over a stubbed /status --------------------------

def test_get_index_status_renders_every_section(monkeypatch):
    monkeypatch.setattr(server, "_api", lambda path, payload: _STATUS_FULL)
    text = server.get_index_status()
    assert "Collection: rag" in text
    assert "Points: 1234" in text
    assert "Indexed: True" in text
    assert "Embed model: bge-m3 (1024d, loaded=True)" in text
    assert "Context budget: 8192 tokens" in text
    assert "History: enabled=False, points=0" in text
    assert "Embed models: default=bge-m3, entries=1, collections: rag" in text
    assert "Lexical: enabled=True, points=1200" in text


def test_list_sources_renders_counts_and_freshness(monkeypatch):
    monkeypatch.setattr(server, "_api", lambda path, payload: _STATUS_FULL)
    text = server.list_sources()
    assert "By sources: git=900, youtrack=334" in text
    assert "Freshness:" in text
    assert ("Ascaronus/RAG: ok (attempt 2026-12-21T10:00:00Z, "
            "success 2026-12-21T09:55:00Z, documents=120, chunks=700, failed=0)") in text
    assert "youtrack:tracker: error" in text
    assert "error=connection refused" in text
    # missing values render as "?", never as a fake zero
    assert "success ?, documents=?" in text


def test_list_sources_null_sections_are_honest(monkeypatch):
    monkeypatch.setattr(server, "_api", lambda path, payload: {
        "by_source": None, "sources": None})
    text = server.list_sources()
    assert "By sources: unavailable (facet failed)." in text
    assert "Freshness: unavailable (indexer state not readable)." in text


def test_list_sources_missing_sections_same_as_null(monkeypatch):
    # absent keys are the same fact as null: a missing measurement, not zero
    monkeypatch.setattr(server, "_api", lambda path, payload: {})
    text = server.list_sources()
    assert "By sources: unavailable (facet failed)." in text
    assert "Freshness: unavailable (indexer state not readable)." in text


def test_list_knowledge_bases_renders_counts(monkeypatch):
    monkeypatch.setattr(server, "_api", lambda path, payload: _STATUS_FULL)
    text = server.list_knowledge_bases()
    assert "Knowledge bases: 2" in text
    assert "team-a: 700 chunks" in text
    assert "default: 534 chunks" in text
    # most chunks first
    assert text.index("team-a") < text.index("default")


@pytest.mark.parametrize("status", [
    {"by_kb": None},  # facet failed
    {},               # section absent (defensive read)
])
def test_list_knowledge_bases_unavailable(monkeypatch, status):
    monkeypatch.setattr(server, "_api", lambda path, payload: status)
    assert server.list_knowledge_bases() == "Knowledge bases: unavailable (facet failed)."


def test_list_knowledge_bases_empty_map(monkeypatch):
    monkeypatch.setattr(server, "_api", lambda path, payload: {"by_kb": {}})
    assert server.list_knowledge_bases() == (
        "No knowledge bases indexed (RAG_KB_MAP is not configured).")


def test_get_source_status_lists_every_key(monkeypatch):
    monkeypatch.setattr(server, "_api", lambda path, payload: _STATUS_FULL)
    text = server.get_source_status()
    assert "Ascaronus/RAG: ok" in text
    assert "youtrack:tracker: error" in text


def test_get_source_status_substring_is_case_insensitive(monkeypatch):
    monkeypatch.setattr(server, "_api", lambda path, payload: _STATUS_FULL)
    text = server.get_source_status(source="ASCARONUS")
    assert "Ascaronus/RAG: ok" in text
    assert "youtrack:tracker" not in text
    text = server.get_source_status(source="youtrack")
    assert "youtrack:tracker: error" in text
    assert "Ascaronus/RAG" not in text


def test_get_source_status_no_match_lists_available_keys(monkeypatch):
    monkeypatch.setattr(server, "_api", lambda path, payload: _STATUS_FULL)
    text = server.get_source_status(source="zzz")
    assert "No source key matches 'zzz'" in text
    assert "Available keys: Ascaronus/RAG, youtrack:tracker" in text


def test_get_source_status_unavailable_when_state_unreadable(monkeypatch):
    monkeypatch.setattr(server, "_api", lambda path, payload: {"sources": None})
    assert server.get_source_status() == (
        "Source status: unavailable (indexer state not readable).")


# ---------------- h) RAG_MCP_TOOLS: subset, fail-fast, defaults -------------------

def test_parse_tools_env_defaults_and_dedup():
    assert server._parse_tools_env(None) is None
    assert server._parse_tools_env("") is None
    assert server._parse_tools_env("   ") is None
    assert server._parse_tools_env("all") is None
    assert server._parse_tools_env("ALL") is None
    # trim, drop blanks, collapse duplicates keeping the first occurrence
    assert server._parse_tools_env("list_repos, search ,,") == ["list_repos", "search"]
    assert server._parse_tools_env("search_code,search_code,list_repos") == [
        "search_code", "list_repos"]


def test_parse_tools_env_unknown_name_fails_fast():
    with pytest.raises(SystemExit) as excinfo:
        server._parse_tools_env("search_code, bogus")
    message = str(excinfo.value)
    assert "bogus" in message
    # the message lists the valid names so the operator can fix the config
    for name in ("search_code", "list_repos", "get_source_status"):
        assert name in message


def test_tools_subset_from_env(reload_server):
    reload_server({"RAG_MCP_TOOLS": "list_repos, search"})
    names = {tool.name for tool in _list_tools().tools}
    assert names == {"list_repos", "search"}
    # resources and prompts are never filtered by RAG_MCP_TOOLS
    assert {str(res.uri) for res in _list_resources().resources} == {
        "rag://status", "rag://sources"}
    assert {p.name for p in _list_prompts().prompts} == {
        "investigate_issue", "explore_repo"}


def test_tools_env_all_and_empty_register_everything(reload_server):
    reload_server({"RAG_MCP_TOOLS": "all"})
    assert {tool.name for tool in _list_tools().tools} == ALL_TOOL_NAMES
    reload_server({"RAG_MCP_TOOLS": ""})
    assert {tool.name for tool in _list_tools().tools} == ALL_TOOL_NAMES


def test_tools_env_unknown_name_kills_the_import(reload_server):
    with pytest.raises(SystemExit) as excinfo:
        reload_server({"RAG_MCP_TOOLS": "no_such_tool"})
    message = str(excinfo.value)
    assert "no_such_tool" in message
    assert "search_code" in message  # valid names are listed


def test_module_restored_after_failed_reload(reload_server):
    # Runs after the fail-fast test: the fixture teardown must have restored
    # the full surface (a broken module leaking would fail every later test).
    assert {tool.name for tool in _list_tools().tools} == ALL_TOOL_NAMES


# ---------------- i) resources -----------------------------------------------------

def test_resource_status_reads_index_status(monkeypatch):
    monkeypatch.setattr(server, "_api", lambda path, payload: _STATUS_FULL)
    result = _read_resource("rag://status")
    text = result.contents[0].text
    assert "Collection: rag" in text
    assert "Lexical: enabled=True" in text


def test_resource_sources_reads_list_sources(monkeypatch):
    monkeypatch.setattr(server, "_api", lambda path, payload: _STATUS_FULL)
    result = _read_resource("rag://sources")
    text = result.contents[0].text
    assert "By sources: git=900, youtrack=334" in text
    assert "Ascaronus/RAG: ok" in text


def test_resource_api_error_propagates_as_read_error(monkeypatch):
    # The chosen approach: a failing API call propagates — the client sees a
    # resource-read error carrying the API message, never an empty success.
    # The McpError is raised inside the session block: let it escape the
    # context manager and anyio would re-raise it wrapped in an
    # ExceptionGroup, so the test catches it where it lands.
    def boom(path, payload):
        raise RuntimeError(
            "API http://api:8080/status unavailable: connection refused.")

    monkeypatch.setattr(server, "_api", boom)

    async def main():
        async with create_connected_server_and_client_session(_protocol_server()) as session:
            with pytest.raises(McpError) as excinfo:
                await session.read_resource(AnyUrl("rag://status"))
        return str(excinfo.value)

    message = asyncio.run(main())
    assert "Error reading resource rag://status" in message
    assert "unavailable" in message


# ---------------- j) prompts --------------------------------------------------------

def test_investigate_issue_prompt_content():
    result = _get_prompt("investigate_issue", {"issue_ref": "TB-99"})
    text = _prompt_text(result)
    assert "TB-99" in text
    assert "search_issues" in text
    assert "search(query=" in text
    assert "hybrid=True" in text


def test_explore_repo_prompt_content():
    result = _get_prompt("explore_repo", {"repo": "Ascaronus/RAG"})
    text = _prompt_text(result)
    assert "Ascaronus/RAG" in text
    assert "list_repos" in text
    assert "search(query=" in text
    assert "hybrid=True" in text


# ---------------- k) document tools: get_document / get_related -------------------

# Canned /documents response shaped like the real API payload.
_DOCUMENT = {
    "found": True,
    "document": {
        "source": "git", "repo": "Ascaronus/RAG", "path": "rag/mcp/server.py",
        "kind": "code", "title": "server.py", "url": "https://example.com/x",
        "commit": "abc1234", "chunk_count": 12, "tokens": 4210,
        "text": "full document text", "text_chars": 18, "truncated": False,
        "meta": {"kb": "default"},
    },
}

# Canned /documents/related response with both sections filled.
_RELATED = {
    "found": True,
    "graph": [{"path": "rag/mcp/toolnames.py", "direction": "out"},
              {"path": "rag/api/main.py", "direction": "in"}],
    "similar": [{"path": "rag/api/services/search.py", "title": "search.py",
                 "source": "git", "kind": "code", "url": "https://example.com/s",
                 "score": 0.812}],
    "similar_error": None,
}


def test_get_document_builds_payload(monkeypatch):
    calls = _capture_payload(monkeypatch, {"found": False, "document": None})
    server.get_document(source="git", path="rag/mcp/server.py",
                        repo="Ascaronus/RAG")
    path, payload = calls[0]
    assert path == "/documents"
    assert payload == {"source": "git", "path": "rag/mcp/server.py",
                       "repo": "Ascaronus/RAG"}
    # without repo the key is absent: the payload stays minimal
    server.get_document(source="git", path="x")
    assert calls[1][1] == {"source": "git", "path": "x"}


def test_get_document_renders_found(monkeypatch):
    monkeypatch.setattr(server, "UNTRUSTED_MARK", False)
    monkeypatch.setattr(server, "_api", lambda path, payload: _DOCUMENT)
    text = server.get_document(source="git", path="rag/mcp/server.py")
    assert text.startswith(
        "### Ascaronus/RAG  rag/mcp/server.py  (git, code, 12 chunks, 4210 tokens)")
    assert "server.py" in text
    assert "https://example.com/x" in text
    assert "full document text" in text
    assert text.endswith("[context: 4210 tokens]")
    assert "truncated" not in text


def test_get_document_not_found(monkeypatch):
    monkeypatch.setattr(server, "_api", lambda path, payload: {
        "found": False, "document": None})
    assert server.get_document(source="git", path="nope") == "Document not found"


def test_get_document_truncated_footer(monkeypatch):
    doc = dict(_DOCUMENT["document"], truncated=True, text="cut")
    monkeypatch.setattr(server, "_api", lambda path, payload: {
        "found": True, "document": doc})
    text = server.get_document(source="git", path="rag/mcp/server.py")
    assert text.endswith("[context: 4210 tokens] (truncated)")


def test_get_document_api_error_is_text_not_exception(monkeypatch):
    def boom(path, payload):
        raise RuntimeError(
            "API http://api:8080/documents unavailable: connection refused.")

    monkeypatch.setattr(server, "_api", boom)
    text = server.get_document(source="git", path="x")
    assert text.startswith("Document lookup failed:")
    assert "unavailable" in text


def test_get_document_via_protocol(monkeypatch):
    monkeypatch.setattr(server, "UNTRUSTED_MARK", False)
    monkeypatch.setattr(server, "_api", lambda path, payload: _DOCUMENT)
    result = _call_tool("get_document",
                        {"source": "git", "path": "rag/mcp/server.py"})
    assert result.isError is False
    assert "### Ascaronus/RAG" in _result_text(result)


def test_get_document_untrusted_wrap(monkeypatch):
    # the same marking mechanics as the search results: preamble, one
    # delimited block with metadata, sanitized body
    monkeypatch.setattr(server, "UNTRUSTED_MARK", True)
    monkeypatch.setattr(server, "_api", lambda path, payload: _DOCUMENT)
    text = server.get_document(source="git", path="rag/mcp/server.py")
    assert text.startswith(server.UNTRUSTED_PREAMBLE)
    assert ("--- document 1/1 [source=git repo=Ascaronus/RAG "
            "path=rag/mcp/server.py title=server.py] ---") in text
    assert "--- end document 1 ---" in text
    assert "[context: 4210 tokens]" in text
    # the not-found line is server-generated: never wrapped
    monkeypatch.setattr(server, "_api", lambda path, payload: {
        "found": False, "document": None})
    assert server.get_document(source="git", path="nope") == "Document not found"


def test_get_related_builds_payload(monkeypatch):
    calls = _capture_payload(monkeypatch, {"found": False})
    server.get_related(source="git", path="rag/mcp/server.py",
                       repo="Ascaronus/RAG", limit=5)
    path, payload = calls[0]
    assert path == "/documents/related"
    assert payload == {"source": "git", "path": "rag/mcp/server.py",
                       "repo": "Ascaronus/RAG", "limit": 5}
    # the default limit rides along; without repo the key is absent
    server.get_related(source="git", path="x")
    assert calls[1][1] == {"source": "git", "path": "x", "limit": 8}


@pytest.mark.parametrize("limit,expected", [(0, 1), (999, 50), (8, 8)])
def test_get_related_clamps_limit(monkeypatch, limit, expected):
    calls = _capture_payload(monkeypatch, {"found": False})
    server.get_related(source="git", path="x", limit=limit)
    assert calls[0][1]["limit"] == expected


def test_get_related_renders_sections(monkeypatch):
    monkeypatch.setattr(server, "_api", lambda path, payload: _RELATED)
    text = server.get_related(source="git", path="rag/mcp/server.py")
    assert "Linked files:" in text
    assert "rag/mcp/toolnames.py  (out)" in text
    assert "rag/api/main.py  (in)" in text
    assert "Similar documents:" in text
    assert "search.py  [git]  score=0.812  https://example.com/s" in text


def test_get_related_empty_sections_are_omitted(monkeypatch):
    monkeypatch.setattr(server, "_api", lambda path, payload: {
        "found": True, "graph": [], "similar": [], "similar_error": None})
    assert server.get_related(source="git", path="x") == "No related documents."


def test_get_related_not_found(monkeypatch):
    monkeypatch.setattr(server, "_api", lambda path, payload: {
        "found": False, "graph": [], "similar": [], "similar_error": None})
    assert server.get_related(source="git", path="x") == "Document not found"


def test_get_related_similar_error_is_a_note(monkeypatch):
    # the fail-safe of the similar lookup is reported, never hidden
    monkeypatch.setattr(server, "_api", lambda path, payload: {
        "found": True, "graph": [], "similar": [],
        "similar_error": "qdrant 502: boom"})
    text = server.get_related(source="git", path="x")
    assert "Similar lookup failed: qdrant 502: boom" in text


def test_get_related_api_error_is_text_not_exception(monkeypatch):
    def boom(path, payload):
        raise RuntimeError(
            "API http://api:8080/documents/related unavailable: refused.")

    monkeypatch.setattr(server, "_api", boom)
    text = server.get_related(source="git", path="x")
    assert text.startswith("Related lookup failed:")
    assert "refused" in text


# Canned /documents/list response: two documents and a next page.
_DOCUMENT_LIST = {
    "documents": [
        {"source": "git", "repo": "Ascaronus/RAG", "path": "rag/api/main.py",
         "kind": "code", "title": "main.py", "chunks": 12, "tokens": 4210},
        {"source": "youtrack", "repo": "youtrack.tamir.rs", "path": "RAG-1",
         "kind": "issue", "title": "RAG-1", "chunks": 1, "tokens": 120},
    ],
    "total": 5, "limit": 2, "offset": 0, "next_offset": 2,
    "scanned_points": 14,
}


def test_list_documents_builds_payload(monkeypatch):
    calls = _capture_payload(monkeypatch, _DOCUMENT_LIST)
    server.list_documents(source="git", kind="code", limit=2, offset=1)
    path, payload = calls[0]
    assert path == "/documents/list"
    assert payload == {"limit": 2, "offset": 1,
                       "filters": {"source": "git", "kind": "code"}}
    # no filters: the payload carries only the pagination window
    server.list_documents()
    assert calls[1][1] == {"limit": 100, "offset": 0}
    # space and the update window join the nested filters; 0 keeps a bound unset
    server.list_documents(space="PROJ", updated_from=100, updated_to=200)
    assert calls[2][1]["filters"] == {"space": "PROJ", "updated_from": 100,
                                      "updated_to": 200}
    server.list_documents(space="  ", updated_from=0, updated_to=0)
    assert "filters" not in calls[3][1]


@pytest.mark.parametrize("limit,expected", [(0, 1), (99999, 1000), (50, 50)])
def test_list_documents_clamps_limit(monkeypatch, limit, expected):
    calls = _capture_payload(monkeypatch, _DOCUMENT_LIST)
    server.list_documents(limit=limit)
    assert calls[0][1]["limit"] == expected
    # a negative offset is the start of the list
    server.list_documents(offset=-5)
    assert calls[1][1]["offset"] == 0


def test_list_documents_renders_inventory(monkeypatch):
    monkeypatch.setattr(server, "_api", lambda path, payload: _DOCUMENT_LIST)
    text = server.list_documents(limit=2)
    assert text.startswith("2 of 5 documents (offset 0):")
    assert ("git  Ascaronus/RAG  rag/api/main.py  "
            "(code, 12 chunks, 4210 tokens)  main.py") in text
    assert ("youtrack  youtrack.tamir.rs  RAG-1  "
            "(issue, 1 chunks, 120 tokens)  RAG-1") in text
    assert "More documents: offset=2" in text


def test_list_documents_empty_page_is_an_honest_line(monkeypatch):
    monkeypatch.setattr(server, "_api", lambda path, payload: {
        "documents": [], "total": 0, "limit": 100, "offset": 0,
        "next_offset": None, "scanned_points": 0})
    assert server.list_documents() == "No documents matched (total: 0)."


def test_list_documents_api_error_is_text_not_exception(monkeypatch):
    def boom(path, payload):
        raise RuntimeError(
            "API http://api:8080/documents/list unavailable: refused.")

    monkeypatch.setattr(server, "_api", boom)
    text = server.list_documents()
    assert text.startswith("Document list failed:")
    assert "refused" in text


def test_list_documents_via_protocol(monkeypatch):
    monkeypatch.setattr(server, "_api", lambda path, payload: _DOCUMENT_LIST)
    result = _call_tool("list_documents", {"limit": 2})
    assert result.isError is False
    assert "2 of 5 documents" in _result_text(result)


@pytest.mark.parametrize("tool_name,title", [
    ("get_document", "Get full document"),
    ("get_related", "Get related documents"),
    ("list_documents", "List indexed documents"),
])
def test_document_tool_annotations_and_titles(tool_name, title):
    tools = {tool.name: tool for tool in _list_tools().tools}
    ann = tools[tool_name].annotations
    assert ann is not None
    assert ann.title == title
    # All four hints must be explicit booleans, not SDK defaults.
    assert isinstance(ann.readOnlyHint, bool) and ann.readOnlyHint is True
    assert isinstance(ann.destructiveHint, bool) and ann.destructiveHint is False
    assert isinstance(ann.idempotentHint, bool) and ann.idempotentHint is True
    assert isinstance(ann.openWorldHint, bool) and ann.openWorldHint is False


def test_document_tool_input_schemas():
    tools = {tool.name: tool for tool in _list_tools().tools}
    schema = tools["get_document"].inputSchema
    assert schema["type"] == "object"
    assert set(schema["properties"]) == {"source", "path", "repo"}
    assert set(schema.get("required") or []) == {"source", "path"}
    schema = tools["get_related"].inputSchema
    assert schema["type"] == "object"
    assert set(schema["properties"]) == {"source", "path", "repo", "limit"}
    assert set(schema.get("required") or []) == {"source", "path"}
    schema = tools["list_documents"].inputSchema
    assert schema["type"] == "object"
    assert set(schema["properties"]) == {"source", "repo", "kind",
                                         "path_prefix", "space",
                                         "updated_from", "updated_to",
                                         "limit", "offset"}
    assert not (schema.get("required") or [])  # every key is optional


# ---------------- l) document tools: REST equivalence (allowed/denied/absent) -----
#
# The REST document surface answers a scoped key three ways: the document
# itself (allowed), {"found": false, "document": None} for a FOREIGN or a
# MISSING document -- the empty-answer contract makes a policy denial
# indistinguishable from an absent document -- and HTTP 403 for an explicit
# out-of-scope source/repo (a RuntimeError out of _api like every HTTP
# error). The MCP tools are thin proxies: they must render exactly these
# three shapes and nothing else, and they must carry the client's own key
# so the REST-side scope is enforced for the MCP client too.

# The REST empty answers for a foreign/absent document (the /documents and
# /documents/related contracts).
_DOCUMENT_DENIED = {"found": False, "document": None}
_RELATED_DENIED = {"found": False, "graph": [], "similar": [],
                   "similar_error": None}

# The 403 _api raises for an explicit out-of-scope value, shaped exactly
# like the real urllib HTTPError branch (status + detail text).
_DOCUMENT_403 = RuntimeError(
    "API http://api:8080/documents -> HTTP 403: "
    "access denied: filters.repo value 'other/x' is outside the key scope")
_RELATED_403 = RuntimeError(
    "API http://api:8080/documents/related -> HTTP 403: "
    "access denied: filters.source value 'youtrack' is outside the key scope")


def _rest_api(body):
    """A _api stand-in answering every call with one canned REST body."""
    return lambda path, payload: body


def test_get_document_equivalence_allowed_denied_absent(monkeypatch):
    monkeypatch.setattr(server, "UNTRUSTED_MARK", False)
    # allowed: the full document renders with its metadata and footer
    monkeypatch.setattr(server, "_api", _rest_api(_DOCUMENT))
    allowed = server.get_document(source="git", path="rag/mcp/server.py")
    assert allowed.startswith("### Ascaronus/RAG  rag/mcp/server.py")
    assert "full document text" in allowed
    assert allowed.endswith("[context: 4210 tokens]")
    # denied (a foreign kb: the REST empty answer) and absent (no such
    # document): the SAME output -- the client cannot tell them apart and
    # no document content leaks into the empty answer
    monkeypatch.setattr(server, "_api", _rest_api(_DOCUMENT_DENIED))
    denied = server.get_document(source="git", path="rag/mcp/server.py")
    absent = server.get_document(source="git", path="nope")
    assert denied == absent == "Document not found"
    assert "full document text" not in denied


def test_get_document_explicit_403_is_a_failure_not_an_empty(monkeypatch):
    # an explicit out-of-scope value is a REST 403: _api raises like for
    # every HTTP error and the tool reports the failure -- a silent "Document
    # not found" would hide the policy decision behind the empty answer
    def boom(path, payload):
        raise _DOCUMENT_403

    monkeypatch.setattr(server, "_api", boom)
    text = server.get_document(source="git", path="x", repo="other/x")
    assert text.startswith("Document lookup failed:")
    assert "HTTP 403" in text
    assert "Document not found" not in text


def test_get_related_equivalence_denied_absent_and_403(monkeypatch):
    # denied and absent both render as "Document not found" (the REST empty
    # answer), never as the "no related documents" line of a found document
    monkeypatch.setattr(server, "_api", _rest_api(_RELATED_DENIED))
    denied = server.get_related(source="git", path="rag/mcp/server.py")
    absent = server.get_related(source="git", path="nope")
    assert denied == absent == "Document not found"
    # the explicit 403 is a failure text, not the empty line
    def boom(path, payload):
        raise _RELATED_403

    monkeypatch.setattr(server, "_api", boom)
    text = server.get_related(source="git", path="x")
    assert text.startswith("Related lookup failed:")
    assert "HTTP 403" in text
    assert "Document not found" not in text


def test_list_documents_equivalence_empty_and_403(monkeypatch):
    # an empty inventory is a legal 200 (the honest empty line, never an
    # error); an explicit out-of-scope filter is a REST 403: _api raises and
    # the tool reports the failure -- a silent empty list would hide the
    # policy decision behind the inventory
    monkeypatch.setattr(server, "_api", _rest_api({
        "documents": [], "total": 0, "limit": 100, "offset": 0,
        "next_offset": None, "scanned_points": 0}))
    assert server.list_documents() == "No documents matched (total: 0)."

    def boom(path, payload):
        raise RuntimeError(
            "API http://api:8080/documents/list -> HTTP 403: "
            "access denied: filters.source value 'youtrack' is outside "
            "the key scope")

    monkeypatch.setattr(server, "_api", boom)
    text = server.list_documents(source="youtrack")
    assert text.startswith("Document list failed:")
    assert "HTTP 403" in text
    assert "No documents matched" not in text


def test_document_tools_forward_the_client_key(monkeypatch):
    # the document tools go through _api, which carries the client's own key
    # in X-API-Key (the middleware binds it per session): the REST-side key
    # scope is enforced for the MCP client exactly as for a direct REST call
    seen = []

    class _Resp:
        """Context-manager stand-in for the urlopen response."""

        def read(self):
            return json.dumps({"found": False, "document": None}).encode()

        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            return False

    def fake_urlopen(req, timeout=None):
        seen.append(req)
        return _Resp()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    token = auth.CLIENT_KEY.set("client-key-1")
    try:
        server.get_document(source="git", path="x")
        server.get_related(source="git", path="x")
        server.list_documents()
    finally:
        auth.CLIENT_KEY.reset(token)
    assert len(seen) == 3
    for req in seen:
        assert req.get_header("X-api-key") == "client-key-1"
    assert seen[0].full_url == server.API_URL + "/documents"
    assert seen[1].full_url == server.API_URL + "/documents/related"
    assert seen[2].full_url == server.API_URL + "/documents/list"
    assert json.loads(seen[0].data) == {"source": "git", "path": "x"}
    assert json.loads(seen[1].data)["limit"] == 8  # the default rides along
    assert json.loads(seen[2].data) == {"limit": 100, "offset": 0}