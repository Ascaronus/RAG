"""POST /status — collection stats, facets, lexical channel, search config."""
from fastapi import APIRouter, HTTPException, Request

from rag import events
from rag.api.auth import check_key
from rag.api.services import status as status_svc

router = APIRouter()


@router.post("/status")
def status(request: Request):
    principal = check_key(request)
    try:
        return status_svc.build_status(principal)
    except HTTPException as e:
        if e.status_code == 502:
            # journal the outage (component/operation for the error filters);
            # the detail is already redacted by the status service
            events.append_event("api", {
                "type": "error",
                "component": "api",
                "operation": "status",
                "source": None,
                "message": str(e.detail)[:300],
                "request_id": None,
            })
        raise
