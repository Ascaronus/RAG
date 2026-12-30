"""Canonical MCP tool names (stdlib-only, shared with the web panel image).

The web container image carries only fastapi/uvicorn/httpx — it cannot import
``rag.mcp.server`` (the mcp SDK is not installed there) — so the canonical
tool-name list lives here, importable by both the MCP server and the panel
(the panel shows the known tool set and validates ``mcp_tools.json`` edits
against it). Keep in sync with the direct ``@mcp.tool`` registrations in
``rag/mcp/server.py``; the drift is guarded by tests/test_mcp_tools_control.py.
"""

TOOL_NAMES = (
    "search_code", "list_repos", "search", "search_issues", "search_test_cases",
    "search_documents", "search_logs", "list_sources", "list_knowledge_bases",
    "get_index_status", "get_source_status", "get_document", "get_related",
    "list_documents",
    # Agent memory (lessons learned): thin proxies over the /lessons* REST
    # surface. Registered always -- with the feature off on the api side the
    # paths do not exist and every call degrades with the API error.
    "save_lesson", "search_lessons", "update_lesson",
    "invalidate_lesson", "confirm_lesson", "report_lesson_feedback",
)
