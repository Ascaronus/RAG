"""HTTP layer: key check and validation, without Qdrant or the embedding model.

The endpoints that need Qdrant/the model are covered by the integration tests;
here we verify the contract that holds regardless: /health is the only
keyless endpoint, /status and /search require the x-api-key, an empty query
is a 400 before any I/O.

TB-59 phase 1 additions: check_key resolves the request key to a Principal
(env keys are unscoped legacy principals, ACL-file keys carry their scopes),
an unknown key stays a 401, and the startup hook journals an acl_warning
event only when unscoped (full-access) keys exist.
"""
import json
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from rag import acl, events
from rag.api import deps, main
from rag.api.auth import check_key
from rag.api.main import app

client = TestClient(app)

# conftest.py sets RAG_API_KEYS to this value before any rag.* import
KEY = "test-key-do-not-use-123456"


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


# ---------------- TB-59: check_key resolves to a Principal --------------------------

def _fake_request(key: str | None):
    """A minimal Request stand-in: check_key only reads the x-api-key header."""
    headers = {} if key is None else {"x-api-key": key}
    return SimpleNamespace(headers=headers)


def test_check_key_env_key_returns_unscoped_principal():
    p = check_key(_fake_request(KEY))
    assert isinstance(p, acl.Principal)
    assert p.unscoped is True
    assert p.name == acl.env_principal_name(KEY)
    # the secret itself never leaves the store
    assert KEY not in repr(p)


def test_check_key_scoped_key_returns_scoped_principal(tmp_path, monkeypatch):
    path = tmp_path / "acl.json"
    path.write_text(json.dumps({"version": 1, "keys": [
        {"name": "team-a", "key": "secret-a", "kb": ["team-a"], "repo": ["org/app"]},
        {"name": "reader", "key": "secret-b", "source": ["youtrack"]},
    ]}), encoding="utf-8")
    monkeypatch.setattr(deps, "ACL_STORE", acl.build_store(set(), str(path)))
    p = check_key(_fake_request("secret-a"))
    assert p.name == "team-a"
    assert p.kb == ("team-a",)
    assert p.repo == ("org/app",)
    assert p.source is None
    assert p.unscoped is False
    reader = check_key(_fake_request("secret-b"))
    assert reader.name == "reader"
    assert reader.source == ("youtrack",)
    # the secrets stay in the store, never in the principal
    assert "secret-a" not in repr(p)


def test_check_key_unknown_key_is_401(tmp_path, monkeypatch):
    path = tmp_path / "acl.json"
    path.write_text(json.dumps({"version": 1, "keys": [
        {"name": "team-a", "key": "secret-a", "kb": ["team-a"]},
    ]}), encoding="utf-8")
    monkeypatch.setattr(deps, "ACL_STORE", acl.build_store({KEY}, str(path)))
    with pytest.raises(HTTPException) as excinfo:
        check_key(_fake_request("wrong-key"))
    assert excinfo.value.status_code == 401
    # a missing header is the same 401 (unchanged behaviour)
    with pytest.raises(HTTPException) as excinfo:
        check_key(_fake_request(None))
    assert excinfo.value.status_code == 401


# ---------------- TB-59: startup hook journals unscoped keys -------------------------

def test_startup_hook_journals_acl_warning_when_unscoped_keys_exist(tmp_path, monkeypatch):
    monkeypatch.setattr(events, "EVENTS_DIR", tmp_path / "events")
    monkeypatch.setattr(deps, "ACL_STORE", acl.build_store({"key-a", "key-b"}))
    main._warn_unscoped_keys()
    recorded = [e for e in events.read_events("api") if e.get("type") == "acl_warning"]
    assert len(recorded) == 1
    event = recorded[0]
    assert event["component"] == "api"
    assert event["operation"] == "startup"
    assert event["source"] is None
    assert event["request_id"] is None
    message = event["message"]
    # the warning lists the irreversible fingerprints, never the secrets
    assert acl.env_principal_name("key-a") in message
    assert acl.env_principal_name("key-b") in message
    assert "key-a" not in message
    assert "key-b" not in message


def test_startup_hook_is_silent_without_unscoped_keys(tmp_path, monkeypatch):
    monkeypatch.setattr(events, "EVENTS_DIR", tmp_path / "events")
    path = tmp_path / "acl.json"
    path.write_text(json.dumps({"version": 1, "keys": [
        {"name": "team-a", "key": "secret-a", "kb": ["team-a"]},
        {"name": "reader", "key": "secret-b", "source": ["youtrack"]},
    ]}), encoding="utf-8")
    # every principal has a scope: nothing to warn about
    monkeypatch.setattr(deps, "ACL_STORE", acl.build_store(set(), str(path)))
    main._warn_unscoped_keys()
    assert events.read_events("api") == []
