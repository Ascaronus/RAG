"""The MCP server: a thin proxy exposing the retrieval index over MCP.

Tool surface: 13 read-only tools — search_code/list_repos plus the universal
search, the specialized search presets, the document tools (get_document/
get_related) and the status tools (RAG_MCP_TOOLS selects a subset) — two
resources (rag://status, rag://sources) and two prompts (investigate_issue,
explore_repo). Resources and prompts always register regardless of
RAG_MCP_TOOLS.

Started with ``python -m rag.mcp`` (streamable-http on MCP_PORT, or stdio with
MCP_TRANSPORT=stdio). Clients present their own RAG API key (TB-59 phase 2):
the key is forwarded to the API, which resolves it to a principal and enforces
its scopes; the service key remains a server-side fallback for keyless clients
and such calls are journaled as channel mcp-anon. See rag.mcp.auth.
"""