"""GET /retrieval/providers — the retrieval-provider registry and diagnostics.

Read-only view of the universal retrieval interface (rag/retrieval/): the
configured providers, their capabilities, contract revisions, breaker state
and process-local routing statistics. ``?check=1`` adds an availability
probe per provider (a broken probe is data, never a failure of the endpoint).

Keyed like every other surface: the response exposes the provider fleet
(kinds, weights, ACL policy), which is operational information. The query
text never appears here; the routing audit trail lives in the event journal
(``retrieval_route`` events).
"""
from fastapi import APIRouter, Request

from rag.api.auth import check_key
from rag.retrieval import orchestrator as retrieval_orchestrator

router = APIRouter()


@router.get("/retrieval/providers")
def retrieval_providers(request: Request, check: int = 0):
    check_key(request)
    return retrieval_orchestrator.get_orchestrator().diagnostics(check=bool(check))
