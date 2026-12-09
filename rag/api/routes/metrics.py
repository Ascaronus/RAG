"""GET /metrics — request metrics and indexer liveness (key-protected)."""
from fastapi import APIRouter, Request

from rag.api.auth import check_key
from rag.api.services import metrics as metrics_svc

router = APIRouter()


@router.get("/metrics")
def metrics(request: Request):
    check_key(request)
    return metrics_svc.build_metrics()
