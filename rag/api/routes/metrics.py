"""GET /metrics — request metrics and indexer liveness (key-protected)."""
from fastapi import APIRouter, Request

from rag.api.auth import check_key
from rag.api.services import metrics as metrics_svc

router = APIRouter()


@router.get("/metrics")
def metrics(request: Request):
    check_key(request)
    return metrics_svc.build_metrics()


@router.get("/metrics/prometheus")
def metrics_prometheus(request: Request):
    """Same numbers as /metrics in Prometheus text exposition format."""
    check_key(request)
    from fastapi.responses import PlainTextResponse
    return PlainTextResponse(metrics_svc.to_prometheus(),
                             media_type="text/plain; version=0.0.4; charset=utf-8")
