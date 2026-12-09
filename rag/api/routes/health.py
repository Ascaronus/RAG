"""GET /health — the one endpoint without the x-api-key (readiness probes)."""
from fastapi import APIRouter, HTTPException

from rag import config
from rag.api import deps
from rag.api.services import lexical_channel

router = APIRouter()


@router.get("/health")
def health():
    try:
        deps.CLIENT.request(f"/collections/{config.COLLECTION}")
        return {"status": "ok", "qdrant": "ok", "lexical": lexical_channel.lex_available()}
    except Exception as e:
        raise HTTPException(status_code=503, detail=deps.redact(f"qdrant: {e}"))
