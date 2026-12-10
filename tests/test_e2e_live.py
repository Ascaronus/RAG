"""Live end-to-end tests against a deployed RAG instance (opt-in).

These tests talk to a real, running stack (API + Qdrant + index) and are
therefore skipped by default: they run only when ``RAG_LIVE_BASE_URL`` is
set in the environment. ``RAG_LIVE_API_KEY`` is optional (the x-api-key
header is sent only when set); ``RAG_LIVE_QUERY`` overrides the search query
(default "config").

Safety: read-only traffic only - one GET /health, one POST /search and one
POST /status. Nothing mutates the index, no collections are touched.
"""
import os

import httpx
import pytest

BASE_URL = os.environ.get("RAG_LIVE_BASE_URL", "").strip().rstrip("/")
API_KEY = os.environ.get("RAG_LIVE_API_KEY", "").strip()
QUERY = os.environ.get("RAG_LIVE_QUERY", "").strip() or "config"
TIMEOUT = 30.0

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not BASE_URL,
                       reason="RAG_LIVE_BASE_URL is not set; live tests are opt-in"),
]


def _headers() -> dict:
    return {"x-api-key": API_KEY} if API_KEY else {}


def test_live_health_reports_ok():
    r = httpx.get(f"{BASE_URL}/health", timeout=TIMEOUT)
    assert r.status_code == 200
    body = r.json()
    assert body.get("status") == "ok"
    assert body.get("qdrant") == "ok"


def test_live_search_answers_200():
    # soft check: a 200 is enough; the index may legitimately be empty, so
    # the result list is only required to be a list
    r = httpx.post(f"{BASE_URL}/search",
                   json={"query": QUERY, "top_k": 3},
                   headers=_headers(), timeout=TIMEOUT)
    assert r.status_code == 200
    body = r.json()
    assert isinstance(body.get("results"), list)
    assert body.get("query") == QUERY


def test_live_status_answers_200():
    # the status route is POST (read-only assembly of stats/facets)
    r = httpx.post(f"{BASE_URL}/status", headers=_headers(), timeout=TIMEOUT)
    assert r.status_code == 200
    body = r.json()
    assert body.get("collection")