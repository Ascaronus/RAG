"""Control-plane tool-set tests for the RAG MCP server (mcp_tools.json).

The panel (web) manages ``mcp_tools.json`` on the shared control volume; the
MCP server must honour it at RUNTIME without a restart: tools/list hides the
tools outside the effective set, calls to hidden tools come back as isError
results carrying "tool disabled by control configuration", and a missing or
broken file falls back to the env baseline (RAG_MCP_TOOLS) or every tool.
The env baseline itself (import-time parsing, fail-fast on unknown names,
registration filtering) is covered by tests/test_mcp_tools.py; here the
control file restricts what is already registered.

The network is never touched: tools are exercised over an in-memory session
with a stubbed ``server._api``. The control directory is a tmp path; the
reader cache is popped after mid-test rewrites because the container FS can
give two fast writes the same coarse mtime.
"""
import asyncio
import importlib
import io
import contextlib
import json

import pytest

pytest.importorskip("mcp")

from fastapi.testclient import TestClient  # noqa: E402
from mcp.shared.memory import create_connected_server_and_client_session  # noqa: E402

import rag.events as ev  # noqa: E402
from rag import control  # noqa: E402
from rag.mcp import server, toolnames  # noqa: E402
from rag.web import main  # noqa: E402

ALL_TOOL_NAMES = set(toolnames.TOOL_NAMES)
ADMIN_PASS = "admin-test-pass"


# ---------------- helpers ------------------------------------------------------

def _protocol_server():
    """The object to hand to the in-memory session helper (SDK-version safe)."""
    return getattr(server.mcp, "_mcp_server", server.mcp)


def _list_tool_names():
    """tools/list over an in-memory session; returns the list of names."""

    async def main():
        async with create_connected_server_and_client_session(_protocol_server()) as session:
            return [tool.name for tool in (await session.list_tools()).tools]

    return asyncio.run(main())


def _call_tool(name, arguments):
    """Call one tool over an in-memory session; returns CallToolResult."""

    async def main():
        async with create_connected_server_and_client_session(_protocol_server()) as session:
            return await session.call_tool(name, arguments)

    return asyncio.run(main())


def _result_text(result):
    return "".join(item.text for item in result.content)


@pytest.fixture
def control_dir(monkeypatch, tmp_path):
    """Isolated control directory + a writer that defeats the mtime cache."""
    directory = tmp_path / "control"
    monkeypatch.setattr(control, "CONTROL_DIR", directory)
    control._config_cache.clear()

    def write_tools(tools):
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "mcp_tools.json"
        path.write_text(json.dumps({"version": 1, "tools": tools,
                                    "updated_at": "2026-12-21T00:00:00Z",
                                    "updated_by": "admin"}), encoding="utf-8")
        control._config_cache.pop(str(path), None)

    def remove():
        try:
            (directory / "mcp_tools.json").unlink()
        except OSError:
            pass
        control._config_cache.pop(str(directory / "mcp_tools.json"), None)

    return write_tools, remove


@pytest.fixture
def reload_server(monkeypatch):
    """Reload rag.mcp.server (RAG_MCP_TOOLS is read at import) and restore."""

    def _reload(env=None):
        monkeypatch.delenv("RAG_MCP_TOOLS", raising=False)
        for key, value in (env or {}).items():
            monkeypatch.setenv(key, value)
        importlib.reload(server)

    yield _reload
    monkeypatch.delenv("RAG_MCP_TOOLS", raising=False)
    importlib.reload(server)


# ---------------- a) the control file restricts the live set --------------------

def test_control_file_filters_tools_list(control_dir):
    write_tools, _ = control_dir
    write_tools(["search_code", "list_repos"])
    assert set(_list_tool_names()) == {"search_code", "list_repos"}


def test_calling_a_disabled_tool_is_an_error(control_dir, monkeypatch):
    write_tools, _ = control_dir
    monkeypatch.setattr(server, "_api", lambda path, payload: {"results": []})
    write_tools(["list_repos"])
    result = _call_tool("search_code", {"query": "q"})
    assert result.isError is True
    assert "tool disabled by control configuration" in _result_text(result)


def test_disabled_call_does_not_reach_backend(control_dir, monkeypatch):
    write_tools, _ = control_dir
    calls = []

    def fake_api(path, payload):
        calls.append((path, payload))
        return {"results": []}

    monkeypatch.setattr(server, "_api", fake_api)
    write_tools(["list_repos"])
    result = _call_tool("search_code", {"query": "q"})
    assert result.isError is True
    assert calls == []


def test_reenabled_tool_is_listed_once_and_works(control_dir, monkeypatch):
    write_tools, _ = control_dir
    calls = []

    def fake_api(path, payload):
        calls.append((path, payload))
        return {"results": []}

    monkeypatch.setattr(server, "_api", fake_api)
    write_tools(["list_repos"])
    assert _list_tool_names() == ["list_repos"]

    write_tools(["search_code", "list_repos"])
    names = _list_tool_names()
    assert names.count("search_code") == 1
    assert len(names) == len(set(names))
    result = _call_tool("search_code", {"query": "q"})
    assert result.isError is False
    assert len(calls) == 1


def test_direct_python_call_ignores_panel_filter(control_dir, monkeypatch):
    write_tools, _ = control_dir
    monkeypatch.setattr(server, "_api", lambda path, payload: {"results": []})
    write_tools(["list_repos"])
    assert "Nothing found" in server.search_code(query="q")


def test_enabled_tool_still_works(control_dir, monkeypatch):
    write_tools, _ = control_dir
    monkeypatch.setattr(server, "_api", lambda path, payload: {"results": []})
    write_tools(["list_repos"])
    result = _call_tool("list_repos", {})
    assert result.isError is False


def test_control_file_restricts_the_env_baseline(control_dir, reload_server):
    # the env baseline registers only two tools; the control file may narrow
    # the registered set further, never re-register what env excluded
    reload_server({"RAG_MCP_TOOLS": "list_repos, search"})
    write_tools, _ = control_dir
    write_tools(["search_code", "list_repos"])
    assert set(_list_tool_names()) == {"list_repos"}
    # "search" is registered but outside the control set -> guard rejects it
    result = _call_tool("search", {"query": "q"})
    assert result.isError is True
    assert "tool disabled by control configuration" in _result_text(result)


def test_control_file_cannot_expand_the_env_baseline(
        control_dir, reload_server, monkeypatch):
    reload_server({"RAG_MCP_TOOLS": "list_repos, search"})
    write_tools, _ = control_dir
    write_tools(["search_code", "list_repos"])
    calls = []

    def fake_api(path, payload):
        calls.append((path, payload))
        return {"results": []}

    monkeypatch.setattr(server, "_api", fake_api)
    result = _call_tool("search_code", {"query": "q"})
    assert result.isError is True
    assert "tool disabled by control configuration" in _result_text(result)
    assert calls == []


def test_no_file_uses_the_env_baseline(reload_server):
    reload_server({"RAG_MCP_TOOLS": "list_repos"})
    assert set(_list_tool_names()) == {"list_repos"}


def test_no_file_and_no_env_exposes_every_tool(reload_server):
    reload_server()
    assert set(_list_tool_names()) == ALL_TOOL_NAMES


# ---------------- b) fail-safe semantics -----------------------------------------

def test_broken_file_falls_back_to_the_env_base(control_dir, reload_server):
    write_tools, _ = control_dir
    reload_server()
    directory = control.CONTROL_DIR
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "mcp_tools.json").write_text("{not json", encoding="utf-8")
    control._config_cache.pop(str(directory / "mcp_tools.json"), None)
    # fail-safe: every tool (the env baseline is unset here)
    assert set(_list_tool_names()) == ALL_TOOL_NAMES


def test_empty_tools_list_falls_back(control_dir):
    write_tools, _ = control_dir
    write_tools([])
    # an empty set through a malformed file must not disable everything
    assert set(_list_tool_names()) == ALL_TOOL_NAMES


def test_deletion_restores_the_env_base(control_dir):
    write_tools, remove = control_dir
    write_tools(["list_repos"])
    assert set(_list_tool_names()) == {"list_repos"}
    remove()
    assert set(_list_tool_names()) == ALL_TOOL_NAMES


def test_unknown_names_are_ignored_with_one_warning(control_dir, monkeypatch):
    write_tools, _ = control_dir
    write_tools(["search_code", "no_such_tool"])
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        first = server._effective_tools()
        second = server._effective_tools()
    assert first == second == {"search_code"}
    assert set(_list_tool_names()) == {"search_code"}
    message = buf.getvalue()
    assert message.count("unknown tool name(s) ignored") == 1
    assert "no_such_tool" in message


# ---------------- c) resources and prompts are never filtered --------------------

def test_resources_and_prompts_survive_the_filter(control_dir):
    write_tools, _ = control_dir
    write_tools(["search_code"])

    async def main():
        async with create_connected_server_and_client_session(_protocol_server()) as session:
            resources = await session.list_resources()
            prompts = await session.list_prompts()
            return resources, prompts

    resources, prompts = asyncio.run(main())
    assert {str(res.uri) for res in resources.resources} == {
        "rag://status", "rag://sources"}
    assert {p.name for p in prompts.prompts} == {"investigate_issue", "explore_repo"}


# ---------------- d) the canonical list stays in sync -----------------------------

def test_toolnames_module_matches_the_server_surface(reload_server):
    # drift guard: the stdlib-only module the web panel imports must list
    # exactly the tools the server registers (default surface)
    reload_server()
    assert set(server.TOOL_NAMES) == ALL_TOOL_NAMES
    assert set(_list_tool_names()) == ALL_TOOL_NAMES


# ---------------- e) the panel endpoints (/control/mcp-tools) ---------------------------

@pytest.fixture(autouse=True)
def clean_throttle():
    main._FAILS.clear()
    yield
    main._FAILS.clear()


@pytest.fixture
def client(control_dir, tmp_path, monkeypatch):
    # control_dir isolates CONTROL_DIR; the events dir stays out of the way
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path / "events")
    return TestClient(main.app)


def _login(client, username="admin", password=ADMIN_PASS):
    return client.post("/auth/login", json={"username": username,
                                            "password": password})


def _audit_records(operation):
    return [r for r in control.read_audit() if r["operation"] == operation]


def test_mcp_tools_get_requires_session(client):
    assert client.get("/control/mcp-tools").status_code == 401


def test_mcp_tools_get_for_viewer(client):
    _login(client, "viewer", "viewer-test-pass")
    body = client.get("/control/mcp-tools").json()
    assert body["source"] == "all"
    assert body["tools"] == body["known"] == list(toolnames.TOOL_NAMES)


def test_mcp_tools_put_requires_manage(client):
    _login(client, "viewer", "viewer-test-pass")
    resp = client.put("/control/mcp-tools", json={"tools": ["list_repos"]})
    assert resp.status_code == 403


def test_mcp_tools_put_subset_writes_the_file(client):
    _login(client)
    resp = client.put("/control/mcp-tools",
                      json={"tools": ["search_code", "list_repos"]})
    assert resp.status_code == 200
    assert resp.json()["source"] == "control"
    assert resp.json()["tools"] == ["search_code", "list_repos"]
    # the file on disk: version 1, the acting user, a parseable tools list
    data = json.loads((control.CONTROL_DIR / "mcp_tools.json")
                      .read_text(encoding="utf-8"))
    assert data["version"] == 1
    assert data["tools"] == ["search_code", "list_repos"]
    assert data["updated_by"] == "admin"
    assert data["updated_at"]
    # a subsequent GET reflects the change immediately (cache invalidated)
    assert client.get("/control/mcp-tools").json()["tools"] == [
        "search_code", "list_repos"]
    assert _audit_records("mcp_tools_update")[-1]["params"] == {
        "tools": ["search_code", "list_repos"]}


def test_mcp_tools_put_cleans_duplicates_and_blanks(client):
    _login(client)
    resp = client.put("/control/mcp-tools",
                      json={"tools": [" list_repos ", "list_repos", "",
                                      "search"]})
    assert resp.status_code == 200
    assert resp.json()["tools"] == ["list_repos", "search"]


def test_mcp_tools_put_unknown_name_is_400(client):
    _login(client)
    resp = client.put("/control/mcp-tools", json={"tools": ["no_such_tool"]})
    assert resp.status_code == 400
    assert "search_code" in resp.json()["detail"]  # the valid names are listed
    assert not (control.CONTROL_DIR / "mcp_tools.json").exists()
    assert _audit_records("mcp_tools_update")[-1]["result"] == "error"


@pytest.mark.parametrize("body", [{"tools": []}, {"tools": [""]}, {}])
def test_mcp_tools_put_invalid_bodies_are_400(client, body):
    _login(client)
    assert client.put("/control/mcp-tools", json=body).status_code == 400


def test_mcp_tools_put_wrong_type_is_422(client):
    # a type error is the framework's job (pydantic), the view's 400 is for
    # well-typed but invalid content
    _login(client)
    assert client.put("/control/mcp-tools",
                      json={"tools": "all"}).status_code == 422


def test_mcp_tools_put_all_deletes_the_file(client):
    _login(client)
    client.put("/control/mcp-tools", json={"tools": ["list_repos"]})
    assert (control.CONTROL_DIR / "mcp_tools.json").exists()
    resp = client.put("/control/mcp-tools", json={"all": True})
    assert resp.status_code == 200
    assert resp.json()["source"] == "all"
    assert resp.json()["tools"] == list(toolnames.TOOL_NAMES)
    assert not (control.CONTROL_DIR / "mcp_tools.json").exists()
    assert _audit_records("mcp_tools_update")[-1]["params"] == {"all": True}


def test_mcp_tools_all_without_a_file_is_idempotent(client):
    _login(client)
    resp = client.put("/control/mcp-tools", json={"all": True})
    assert resp.status_code == 200
    assert resp.json()["source"] == "all"


def test_mcp_tools_env_baseline_shown_as_env(client, monkeypatch):
    _login(client)
    monkeypatch.setenv("RAG_MCP_TOOLS", "list_repos, search")
    body = client.get("/control/mcp-tools").json()
    assert body["source"] == "env"
    assert body["tools"] == ["list_repos", "search"]
