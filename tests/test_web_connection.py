"""GET /connection: endpoint aggregation, key masking, config snippets."""
import pytest
from fastapi.testclient import TestClient

import rag.events as ev
from rag.web import main


def login(client, username="admin", password="admin-test-pass"):
    return client.post("/auth/login", json={"username": username, "password": password})


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path)
    # deterministic network env for the connection view
    monkeypatch.setenv("RAG_API_KEYS", "alpha-key-0001, beta-key-0002")
    monkeypatch.setenv("RAG_BIND_IP", "10.0.0.5")
    monkeypatch.delenv("RAG_PUBLIC_URL", raising=False)
    monkeypatch.delenv("MCP_PORT", raising=False)
    return TestClient(main.app)


# --- access -------------------------------------------------------------------------------

def test_connection_requires_auth(client):
    assert client.get("/connection").status_code == 401


# --- shape --------------------------------------------------------------------------------

def test_connection_endpoints_shape(client):
    login(client, "viewer", "viewer-test-pass")
    data = client.get("/connection").json()
    endpoints = data["endpoints"]
    assert endpoints["api"] == {"url": "http://10.0.0.5:8080",
                                "auth": "x-api-key header",
                                "scope": "loopback-only"}
    assert endpoints["mcp"] == {"url": "http://10.0.0.5:8081/mcp",
                                "transport": "streamable-http"}
    assert endpoints["web"] == {"url": "http://10.0.0.5:8082"}
    # qdrant is informational only: no url, internal flag
    assert endpoints["qdrant"] == {"internal": True,
                                   "scope": "docker network only"}
    assert "url" not in endpoints["qdrant"]
    assert data["network"] == {"bind_ip": "10.0.0.5", "api_port": 8080,
                               "mcp_port": 8081, "web_port": 8082}


def test_connection_default_bind_ip(client, monkeypatch):
    monkeypatch.delenv("RAG_BIND_IP", raising=False)
    login(client, "viewer", "viewer-test-pass")
    data = client.get("/connection").json()
    assert data["network"]["bind_ip"] == "127.0.0.1"
    assert data["endpoints"]["api"]["url"] == "http://127.0.0.1:8080"


def test_connection_mcp_port_env(client, monkeypatch):
    monkeypatch.setenv("MCP_PORT", "9001")
    login(client, "viewer", "viewer-test-pass")
    data = client.get("/connection").json()
    assert data["network"]["mcp_port"] == 9001
    assert data["endpoints"]["mcp"]["url"] == "http://10.0.0.5:9001/mcp"


def test_public_url_overrides_bind_ip(client, monkeypatch):
    monkeypatch.setenv("RAG_PUBLIC_URL", "https://rag.example.com/")
    login(client, "viewer", "viewer-test-pass")
    data = client.get("/connection").json()
    # trailing slash stripped; ports appended to the public base
    assert data["endpoints"]["api"]["url"] == "https://rag.example.com:8080"
    assert data["endpoints"]["mcp"]["url"] == "https://rag.example.com:8081/mcp"
    assert data["endpoints"]["web"]["url"] == "https://rag.example.com:8082"
    # the bind ip block still reports the actual binding
    assert data["network"]["bind_ip"] == "10.0.0.5"


# --- api keys and masking -------------------------------------------------------------------

def test_keys_masked_without_sensitive(client):
    login(client, "viewer", "viewer-test-pass")
    data = client.get("/connection").json()
    assert data["api_keys"] == [
        {"index": 0, "preview": "alph...0001", "value": None},
        {"index": 1, "preview": "beta...0002", "value": None},
    ]
    # curl snippets carry the placeholder, never the real key
    snippets = data["snippets"]
    assert "<KEY>" in snippets["curl_search"]
    assert "<KEY>" in snippets["curl_status"]
    assert "alpha-key-0001" not in str(data)


def test_keys_full_with_sensitive(client):
    login(client)  # admin has sensitive=true
    data = client.get("/connection").json()
    assert [k["value"] for k in data["api_keys"]] == ["alpha-key-0001",
                                                      "beta-key-0002"]
    # the first key is wired into the curl snippets
    assert "x-api-key: alpha-key-0001" in data["snippets"]["curl_search"]
    assert "x-api-key: alpha-key-0001" in data["snippets"]["curl_status"]


def test_short_key_preview_is_stars(client, monkeypatch):
    monkeypatch.setenv("RAG_API_KEYS", "abc")
    login(client, "viewer", "viewer-test-pass")
    data = client.get("/connection").json()
    assert data["api_keys"] == [{"index": 0, "preview": "****", "value": None}]


def test_empty_keys(client, monkeypatch):
    monkeypatch.setenv("RAG_API_KEYS", " , ")
    login(client)
    data = client.get("/connection").json()
    assert data["api_keys"] == []
    # no key configured: even a sensitive user gets the placeholder
    assert "<KEY>" in data["snippets"]["curl_search"]


def test_snippets_structure(client):
    login(client, "viewer", "viewer-test-pass")
    snippets = client.get("/connection").json()["snippets"]
    assert snippets["opencode"] == {
        "mcp": {"rag": {"type": "remote",
                        "url": "http://10.0.0.5:8081/mcp",
                        "enabled": True}}}
    assert snippets["mcp_generic"] == {
        "mcpServers": {"rag": {"type": "streamable-http",
                               "url": "http://10.0.0.5:8081/mcp"}}}
    assert snippets["curl_search"].startswith("curl -sS -X POST")
    assert snippets["curl_search"].endswith("http://10.0.0.5:8080/search")
    assert '"top_k": 3' in snippets["curl_search"]
    assert snippets["curl_status"].endswith("http://10.0.0.5:8080/status")
