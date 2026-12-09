"""HTTP layer: key check and validation, without Qdrant or the embedding model.

The endpoints that need Qdrant/the model are covered by the integration tests;
here we verify the contract that holds regardless: /health is the only
keyless endpoint, /status and /search require the x-api-key, an empty query
is a 400 before any I/O.
"""
import pytest
from fastapi.testclient import TestClient

from rag.api.main import app

client = TestClient(app)


def test_health_needs_no_key_and_reports_qdrant_down():
    # no Qdrant in the test environment: the handler must answer 503, not crash
    r = client.get("/health")
    assert r.status_code == 503
    assert "qdrant" in r.json()["detail"].lower()


def test_status_requires_key():
    assert client.post("/status", json={}).status_code == 401
    assert client.post("/status", json={}, headers={"x-api-key": "wrong"}).status_code == 401


def test_search_requires_key():
    assert client.post("/search", json={"query": "x"}).status_code == 401


def test_search_empty_query_is_400_before_io():
    r = client.post("/search", json={"query": "   "},
                    headers={"x-api-key": "test-key-do-not-use-123456"})
    assert r.status_code == 400
    assert r.json()["detail"] == "query is empty"


def test_metrics_requires_key():
    assert client.get("/metrics").status_code == 401


def test_openapi_documents_the_contract():
    schema = client.get("/openapi.json").json()
    assert set(schema["paths"]) >= {"/health", "/status", "/search", "/metrics"}
