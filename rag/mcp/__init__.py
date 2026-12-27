"""The MCP server: a thin proxy exposing the retrieval index over MCP.

Tool surface: 18 tools — 13 read-only (search_code/list_repos plus the
universal search, the specialized search presets, the document tools
(get_document/get_related) and the status tools) and 5 agent-memory tools
(save_lesson/search_lessons/update_lesson/confirm_lesson/invalidate_lesson;
they proxy the /lessons* REST surface and work only when the API has
RAG_LESSONS_ENABLED on) — RAG_MCP_TOOLS selects a subset — two
resources (rag://status, rag://sources) and two prompts (investigate_issue,
explore_repo). Resources and prompts always register regardless of
RAG_MCP_TOOLS.

Started with ``python -m rag.mcp`` (streamable-http on MCP_PORT, or stdio with
MCP_TRANSPORT=stdio). Clients present their own RAG API key (TB-59 phase 2):
the key is forwarded to the API, which resolves it to a principal and enforces
its scopes; the service key remains a server-side fallback for keyless clients
and such calls are journaled as channel mcp-anon. See rag.mcp.auth.
"""