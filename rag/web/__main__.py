"""``python -m rag.web`` — run the panel backend locally (dev convenience)."""
import os

import uvicorn

from rag.web import settings

if __name__ == "__main__":
    uvicorn.run("rag.web.main:app",
                host=os.environ.get("RAG_WEB_HOST", "127.0.0.1"),
                port=int(os.environ.get("RAG_WEB_PORT", "8080")))