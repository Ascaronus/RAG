"""GET /health — the one endpoint without the x-api-key (readiness probes)."""
from fastapi import APIRouter, HTTPException

from rag import config, tenant
from rag.api import deps
from rag.api.services import lexical_channel

router = APIRouter()


@router.get("/health")
def health():
    # TB-64 tenant isolation: with the flag on the readiness probe checks the
    # default tenant's collection -- a deterministic single target, because
    # health carries no key to derive a principal from. Off: the historical
    # shared collection, byte-for-byte.
    collection = (tenant.tenant_collection(config.KB_DEFAULT)
                  if config.TENANT_ISOLATION else config.COLLECTION)
    try:
        deps.STORE.collection_info(collection)
        return {"status": "ok", "qdrant": "ok", "lexical": lexical_channel.lex_available()}
    except Exception as e:
        raise HTTPException(status_code=503, detail=deps.redact(f"qdrant: {e}"))
