"""POST /search — the retrieval endpoint (dense + optional lexical + rerank).

The request channel (``X-RAG-Channel``: mcp | mcp-anon | web | api) is journaled with
every search event so the panel can tell where a query came from. The header
is an untrusted label: it is sanitized to a short token before it reaches
the journal. ``mcp-anon`` marks MCP calls that arrived without a client key
and were served by the service key (TB-59 phase 2).
"""
from fastapi import APIRouter, Request

from rag.api.auth import check_key
from rag.api.schemas import SearchRequest
from rag.api.services import search as search_svc

router = APIRouter()


@router.post("/search")
def search(request: Request, req: SearchRequest):
    principal = check_key(request)
    channel = (request.headers.get("x-rag-channel") or "api").strip().lower()[:16] or "api"
    return search_svc.run_search(req, channel=channel, principal=principal)
