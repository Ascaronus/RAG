"""POST /status — collection stats, facets, lexical channel, search config."""
from fastapi import APIRouter, Request

from rag.api.auth import check_key
from rag.api.services import status as status_svc

router = APIRouter()


@router.post("/status")
def status(request: Request):
    check_key(request)
    return status_svc.build_status()
