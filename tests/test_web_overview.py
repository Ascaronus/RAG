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
    # additive plan keys (plan item 34): empty when the API reports no plan
    assert data["model"]["embed_models"] == []
    assert data["model"]["embed_models_default"] is None


def test_overview_model_block_shows_planned_models(client, monkeypatch):
    # plan item 34: the planned model->collection entries mirror from /status
    monkeypatch.setattr(proxy, "api_post", lambda path, body=None: {
        "embed_model": "m", "embed_model_loaded": True,
        "embed_models": {"default": "minilm", "entries": [
            {"name": "minilm", "model": "m-mini", "dim": 384,
             "collection": "code_minilm", "default": True, "points": 7},
            {"name": "bge", "model": "m-bge", "dim": 768,
             "collection": "code_bge", "default": False, "points": None},
        ]},
        "search": {"rerank_requested": None, "rerank_effective": "none",
                   "rerank_model_available": True, "rerank_model_loaded": False,
                   "rerank_last_error": None}})
    login(client, "viewer", "viewer-test-pass")
    data = client.get("/overview").json()
    model = data["model"]
    assert model["embed_models_default"] == "minilm"
    assert [e["name"] for e in model["embed_models"]] == ["minilm", "bge"]
    assert [e["collection"] for e in model["embed_models"]] == [
        "code_minilm", "code_bge"]


def test_overview_model_null_when_api_down(client, monkeypatch):
    def boom(path, body=None):
        raise HTTPException(status_code=502, detail="RAG API unreachable")
    monkeypatch.setattr(proxy, "api_post", boom)
    login(client)
    data = client.get("/overview").json()
    assert data["model"] is None  # missing measurement, not a failure
    assert data["services"]  # the rest still works
