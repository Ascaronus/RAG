"""Direct tests for the RAG MCP tools: search_code and list_repos.

Covers: tool registration and ToolAnnotations over the MCP protocol (in-memory
client session via create_connected_server_and_client_session, no network),
tool calls through the protocol with a stubbed server._api, request payload
construction (nested filters, hybrid flag, limit clamping, max_tokens
passthrough) and API error handling (HTTPError / URLError to RuntimeError).
The network is never touched.
"""
import asyncio
import io
import urllib.error
import urllib.request

import pytest

pytest.importorskip("mcp")

from mcp.shared.memory import create_connected_server_and_client_session  # noqa: E402

from rag.mcp import server  # noqa: E402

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


# ---------------- a) registration and annotations ------------------------------

def test_tools_list_contains_search_code_and_list_repos():
    names = {tool.name for tool in _list_tools().tools}
    assert names == {"search_code", "list_repos"}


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