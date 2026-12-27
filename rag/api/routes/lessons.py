"""POST /lessons* -- the Agent Memory REST surface (ADR-0004).

Five additive, POST-only endpoints behind the ``x-api-key`` header: save
(``/lessons``), search (``/lessons/search``), a new revision
(``/lessons/update``), the explicit confirmation (``/lessons/confirm``) and
the withdrawal (``/lessons/invalidate``). The request channel rides on
``X-RAG-Channel`` with the same normalization as the search route.

The request models carry the ADR-0004 field contract; the CONTENT limits
(lengths, list sizes, confidence range, TTL) are validated by the core
(``rag.lessons``) so every bad payload maps to the same 400 -- the models
here only fix the types. An unknown or invisible record id is a 200
``{"ok": false, "found": false}`` from the service, never a 404.

With ``RAG_LESSONS_ENABLED`` off this router is NOT registered by
``rag.api.main``: the paths do not exist and the behaviour is byte-for-byte
the historical one.
"""
from fastapi import APIRouter, Request
from pydantic import BaseModel

from rag.api.auth import check_key
from rag.api.services import lessons as lessons_svc

router = APIRouter()


class SaveLessonRequest(BaseModel):
    """``POST /lessons`` -- the record content (limits: the core validates)."""

    title: str
    context: str
    solution: str
    result: str = ""
    mistakes: str = ""
    tags: list[str] | None = None
    source: str = ""
    evidence: list[str] | None = None
    author: str = ""
    kb: str | None = None
    repo: str | None = None
    confidence: float | None = None
    ttl_seconds: int = 0
    event_id: str | None = None


class SearchLessonsRequest(BaseModel):
    """``POST /lessons/search`` -- hybrid search over the lesson corpus."""

    query: str
    top_k: int = 3
    max_tokens: int | None = None
    hybrid: bool | None = None  # None = hybrid on; False = dense only
    status: str | list[str] | None = None  # None = confirmed only
    tags: list[str] | None = None
    kb: str | list[str] | None = None
    repo: str | list[str] | None = None
    min_confidence: float | None = None


class UpdateLessonRequest(BaseModel):
    """``POST /lessons/update`` -- the fields that are SET are replaced."""

    id: str
    title: str | None = None
    context: str | None = None
    solution: str | None = None
    result: str | None = None
    mistakes: str | None = None
    tags: list[str] | None = None
    source: str | None = None
    evidence: list[str] | None = None
    author: str | None = None
    confidence: float | None = None
    ttl_seconds: int | None = None


class ConfirmLessonRequest(BaseModel):
    """``POST /lessons/confirm`` -- the explicit confirmation step."""

    id: str


class InvalidateLessonRequest(BaseModel):
    """``POST /lessons/invalidate`` -- revoked (default) or stale."""

    id: str
    status: str = "revoked"
    reason: str = ""


def _channel(request: Request) -> str:
    """The request channel label (the search route's normalization)."""
    return (request.headers.get("x-rag-channel") or "api").strip().lower()[:16] or "api"


@router.post("/lessons")
def save_lesson(request: Request, req: SaveLessonRequest):
    principal = check_key(request)
    return lessons_svc.save_lesson(req, channel=_channel(request),
                                   principal=principal)


@router.post("/lessons/search")
def search_lessons(request: Request, req: SearchLessonsRequest):
    principal = check_key(request)
    return lessons_svc.search_lessons(req, channel=_channel(request),
                                      principal=principal)


@router.post("/lessons/update")
def update_lesson(request: Request, req: UpdateLessonRequest):
    principal = check_key(request)
    return lessons_svc.update_lesson(req, channel=_channel(request),
                                     principal=principal)


@router.post("/lessons/confirm")
def confirm_lesson(request: Request, req: ConfirmLessonRequest):
    principal = check_key(request)
    return lessons_svc.confirm_lesson(req, channel=_channel(request),
                                      principal=principal)


@router.post("/lessons/invalidate")
def invalidate_lesson(request: Request, req: InvalidateLessonRequest):
    principal = check_key(request)
    return lessons_svc.invalidate_lesson(req, channel=_channel(request),
                                         principal=principal)
