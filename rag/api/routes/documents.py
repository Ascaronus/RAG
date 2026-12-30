"""POST /documents, POST /documents/list and POST /documents/related: the
document surface.

Style mirrors routes/search.py: the key check, the request channel from the
``X-RAG-Channel`` header (an untrusted label, sanitized before it reaches any
journal) and the services doing the work. The request models are declared
here, not in schemas.py: that module is the shared search contract, and the
document surface keeps its own additive models next to its router.
"""
from fastapi import APIRouter, Request
from pydantic import BaseModel

from rag.api.auth import check_key
from rag.api.services import documents as documents_svc

router = APIRouter()


class DocumentRequest(BaseModel):
    """POST /documents body: one document identified by source + path."""

    source: str
    path: str
    repo: str | None = None
    max_chars: int | None = None


class DocumentsListRequest(BaseModel):
    """POST /documents/list body: the filter dict + the pagination window.

    ``filters`` carries the /search filter keys (source, repo, kind,
    path_prefix, kb, history, ...); ``limit``/``offset`` page the
    deterministically sorted inventory (the service clamps both).
    """

    filters: dict | None = None
    limit: int = 100
    offset: int = 0


class RelatedRequest(BaseModel):
    """POST /documents/related body: the same identifier + a section limit."""

    source: str
    path: str
    repo: str | None = None
    limit: int = 8


def _channel(request: Request) -> str:
    """The request channel label (same normalization as routes/search.py)."""
    return (request.headers.get("x-rag-channel") or "api").strip().lower()[:16] or "api"


@router.post("/documents")
def get_document(request: Request, req: DocumentRequest):
    principal = check_key(request)
    return documents_svc.run_document(req.source, req.path, repo=req.repo,
                                      max_chars=req.max_chars,
                                      principal=principal)


@router.post("/documents/list")
def list_documents(request: Request, req: DocumentsListRequest):
    principal = check_key(request)
    return documents_svc.run_list_documents(filters=req.filters,
                                            limit=req.limit,
                                            offset=req.offset,
                                            principal=principal)


@router.post("/documents/related")
def get_related(request: Request, req: RelatedRequest):
    principal = check_key(request)
    return documents_svc.run_related(req.source, req.path, repo=req.repo,
                                     limit=req.limit, channel=_channel(request),
                                     principal=principal)
