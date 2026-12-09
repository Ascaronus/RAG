"""Read-only proxy to the RAG API (TB-55).

The ``x-api-key`` is read server-side from .env and attached here — a browser
never sees it and the panel's session cookie is never forwarded. Every
proxied call is marked ``X-RAG-Channel: web`` so the API journal can tell
where the query came from.
"""
import httpx
from fastapi import HTTPException

from rag.web import settings

_CLIENT: httpx.Client | None = None


def client() -> httpx.Client:
    global _CLIENT
    if _CLIENT is None:
        _CLIENT = httpx.Client(base_url=settings.API_URL, timeout=30.0)
    return _CLIENT


def api_post(path: str, body: dict | None = None) -> dict:
    """POST to the RAG API with the server-side key; map errors to 502."""
    try:
        resp = client().post(path, json=body or {},
                             headers={"X-API-Key": settings.API_KEY,
                                      "X-RAG-Channel": "web"})
    except httpx.HTTPError as e:
        raise HTTPException(status_code=502, detail=f"RAG API unreachable: {e}")
    if resp.status_code >= 400:
        # the API redacts its own errors (Qdrant keys never leak); pass the
        # status through, the body is already safe to show
        raise HTTPException(status_code=resp.status_code,
                            detail=_safe_detail(resp))
    return resp.json()


def api_get(path: str) -> dict:
    """GET from the RAG API with the server-side key; map errors to 502."""
    try:
        resp = client().get(path, headers={"X-API-Key": settings.API_KEY,
                                           "X-RAG-Channel": "web"})
    except httpx.HTTPError as e:
        raise HTTPException(status_code=502, detail=f"RAG API unreachable: {e}")
    if resp.status_code >= 400:
        raise HTTPException(status_code=resp.status_code,
                            detail=_safe_detail(resp))
    return resp.json()


def _safe_detail(resp: httpx.Response) -> str:
    try:
        data = resp.json()
        detail = data.get("detail") if isinstance(data, dict) else None
        return str(detail)[:300] if detail else f"RAG API error {resp.status_code}"
    except ValueError:
        return f"RAG API error {resp.status_code}"