"""Panel-side view and writer for the MCP tool set (mcp_tools.json).

The panel manages which MCP tools the server exposes at runtime: the file
lives on the shared control volume (version 1), the MCP server re-reads it by
stat TTL and restricts tools/list plus call guard accordingly. Priority:
control file > env baseline (``RAG_MCP_TOOLS``) > every tool.

This module is stdlib-only plus fastapi/rag.control/rag.mcp.toolnames — the
web image cannot import the mcp SDK, so the canonical tool names come from
``rag.mcp.toolnames`` (the same module the server imports).

The env parse here is the LENIENT mirror of the server's import-time one
(which fail-fasts on unknown names — the panel must never crash): unknown
names are dropped from the display baseline. Secrets never appear in any of
this (the tool set carries no secrets at all).
"""
import os

from fastapi import HTTPException

from rag import control
from rag.mcp.toolnames import TOOL_NAMES


def _env_subset() -> list[str] | None:
    """The RAG_MCP_TOOLS baseline as a known-name list, or None (= all tools).

    Unset, empty or "all" selects every tool (None). Otherwise items are
    trimmed, blanks dropped, duplicates collapsed and names unknown to the
    server dropped (the server would never have started with them anyway).
    """
    text = (os.environ.get("RAG_MCP_TOOLS") or "").strip()
    if not text or text.lower() == "all":
        return None
    names: list[str] = []
    for part in text.split(","):
        name = part.strip()
        if name and name in TOOL_NAMES and name not in names:
            names.append(name)
    return names or None


def mcp_tools_state() -> dict:
    """The effective tool set and where it comes from (the GET response).

    ``source``: "control" when mcp_tools.json is valid, otherwise "env" when
    RAG_MCP_TOOLS carries a subset, otherwise "all". The tools list follows
    TOOL_NAMES order (unknown names in the file never show up — the server
    ignores them too); ``known`` is the full menu for the panel UI.
    """
    controlled = control.get_mcp_tools()
    if controlled is not None:
        source = "control"
    else:
        controlled = _env_subset()
        source = "env" if controlled is not None else "all"
    if controlled is None:
        return {"tools": list(TOOL_NAMES), "source": source,
                "known": list(TOOL_NAMES)}
    allowed = set(controlled)
    return {"tools": [name for name in TOOL_NAMES if name in allowed],
            "source": source, "known": list(TOOL_NAMES)}


def _clean_tools(values) -> list[str] | None:
    """Validate a client tools list: a non-empty subset of TOOL_NAMES.

    Values are trimmed, blanks dropped and duplicates collapsed (order kept);
    None means "invalid" and the caller turns it into a 400.
    """
    if not isinstance(values, list):
        return None
    out: list[str] = []
    for v in values:
        if not isinstance(v, str):
            return None
        v = v.strip()
        if not v:
            continue
        if v not in TOOL_NAMES:
            return None
        if v not in out:
            out.append(v)
    return out or None


def apply_mcp_tools(tools, all_tools: bool, by: str) -> dict:
    """Write (or clear) mcp_tools.json; return the new GET state.

    ``{"all": true}`` deletes the file — the env baseline applies again.
    ``{"tools": [...]}`` writes a non-empty subset of the known names
    (anything else is 400). The write is atomic (``control._write_json``)
    and invalidates the reader cache so the panel's own next read reflects
    the change immediately. ``by`` is the acting user for the caller's audit
    entry (the file carries it as ``updated_by``).
    """
    path = control.CONTROL_DIR / "mcp_tools.json"
    if all_tools:
        try:
            path.unlink()
        except OSError:
            pass  # already absent: the env base is in force either way
        control.invalidate_config("mcp_tools.json")
        return mcp_tools_state()
    if tools is None:
        raise HTTPException(
            status_code=400, detail="body must carry tools (list) or all: true")
    cleaned = _clean_tools(tools)
    if cleaned is None:
        raise HTTPException(
            status_code=400,
            detail=f"tools must be a non-empty subset of: {', '.join(TOOL_NAMES)}")
    control._write_json("mcp_tools.json", {
        "version": 1, "tools": cleaned,
        "updated_at": control.utc_now(), "updated_by": by})
    control.invalidate_config("mcp_tools.json")
    return mcp_tools_state()
