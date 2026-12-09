"""``python -m rag.mcp`` — run the MCP server."""
from rag.mcp.server import mcp
import os

if __name__ == "__main__":
    mcp.run(transport=os.environ.get("MCP_TRANSPORT", "streamable-http"))
