"""POST /search — the retrieval endpoint (dense + optional lexical + rerank)."""
from fastapi import APIRouter, Request

from rag.api.auth import check_key
from rag.api.schemas import SearchRequest
from rag.api.services import search as search_svc

router = APIRouter()


@router.post("/search")
def search(request: Request, req: SearchRequest):
    check_key(request)
    return search_svc.run_search(req)
