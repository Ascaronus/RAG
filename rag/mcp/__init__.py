"""The MCP server: a thin proxy exposing search_code / list_repos over MCP.

Started with ``python -m rag.mcp`` (streamable-http on MCP_PORT, or stdio with
MCP_TRANSPORT=stdio). The service API key stays here, server-side; clients
never see it.
"""
