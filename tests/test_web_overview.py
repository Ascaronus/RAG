"""The /overview aggregation endpoint (TB-55 item 9)."""
import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import rag.events as ev
from rag.web import dockerctl, main, proxy


def login(client, username="admin", password="admin-test-pass"):
    return client.post("/auth/login", json={"username": username, "password": password})


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path)
    monkeypatch.setattr(dockerctl, "all_status",
                        lambda: [{"service": "api", "container": "rag-api", "status": "running"}])
    monkeypatch.setattr(dockerctl, "all_stats",
                        lambda: {"rag-api": {"cpu_percent": "0.10%",
                                             "mem_usage": "100MiB / 3.5GiB",
                                             "mem_percent": "2.8%"}})
    monkeypatch.setattr(dockerctl, "disk_usage",
                        lambda: [{"type": "Images", "total": "10", "active": "5",
                                  "size": "1.2GB", "reclaimable": "0B"}])
    return TestClient(main.app)


def test_overview_requires_auth(client):
    assert client.get("/overview").status_code == 401


def test_overview_sections(client, monkeypatch):
    monkeypatch.setattr(proxy, "api_post", lambda path, body=None: {
        "embed_model": "m", "embed_model_loaded": True,
        "search": {"rerank_requested": None, "rerank_effective": "none",
                   "rerank_model_available": True, "rerank_model_loaded": False,
                   "rerank_last_error": None}})
    login(client, "viewer", "viewer-test-pass")
    resp = client.get("/overview")
    assert resp.status_code == 200
    data = resp.json()
    assert data["services"][0]["status"] == "running"
    assert "rag-api" in data["stats"]
    assert data["disk"][0]["type"] == "Images"
    assert data["indexer"]["paused"] is False
    assert data["indexer"]["heartbeat"] is None  # no heartbeat file yet
    assert data["model"]["embed_model"] == "m"
    assert data["model"]["rerank_model_available"] is True


def test_overview_model_null_when_api_down(client, monkeypatch):
    def boom(path, body=None):
        raise HTTPException(status_code=502, detail="RAG API unreachable")
    monkeypatch.setattr(proxy, "api_post", boom)
    login(client)
    data = client.get("/overview").json()
    assert data["model"] is None  # missing measurement, not a failure
    assert data["services"]  # the rest still works
