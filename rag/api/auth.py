"""The x-api-key check.

The service key lives server-side only: the future web panel and the MCP layer
both hold it in their environment and never forward it to a browser/agent.
``GET /health`` is the one endpoint without the key.
"""
from fastapi import HTTPException, Request

from rag.api import settings


def check_key(request: Request):
    key = request.headers.get("x-api-key", "")
    if key not in settings.API_KEYS:
        raise HTTPException(status_code=401, detail="invalid or missing x-api-key")