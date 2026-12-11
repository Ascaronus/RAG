"""The MCP server: a thin proxy exposing search_code / list_repos over MCP.

Started with ``python -m rag.mcp`` (streamable-http on MCP_PORT, or stdio with
MCP_TRANSPORT=stdio). Clients present their own RAG API key (TB-59 phase 2):
the key is forwarded to the API, which resolves it to a principal and enforces
its scopes; the service key remains a server-side fallback for keyless clients
and such calls are journaled as channel mcp-anon. See rag.mcp.auth.
"""