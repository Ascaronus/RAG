"""Web panel backend (TB-55): auth, roles, journal redaction, control, proxy."""
import pytest
from fastapi.testclient import TestClient

import rag.events as ev
from rag.web import auth, dockerctl, main, proxy, settings


@pytest.fixture(autouse=True)
def clean_throttle():
    main._FAILS.clear()
    yield
    main._FAILS.clear()


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path)
    return TestClient(main.app)


def login(client, username="admin", password="admin-test-pass"):
    return client.post("/auth/login", json={"username": username, "password": password})


# --- password hashing --------------------------------------------------------------

def test_hash_verify_roundtrip():
    stored = auth.hash_password("s3cret", iterations=1000)
    assert auth.verify_password("s3cret", stored)
    assert not auth.verify_password("wrong", stored)
    # malformed stored values never verify
    assert not auth.verify_password("s3cret", "garbage")
    assert not auth.verify_password("s3cret", "bcrypt$1$2$3")


def test_token_tamper_and_expiry():
    token = auth.make_token("admin", "manage", True)
    assert auth.read_token(token)["u"] == "admin"
    # tampered payload: signature must not match
    payload_b64, sig = token.split(".", 1)
    forged = auth.make_token("viewer", "view", False)
    assert auth.read_token(f"{forged.split('.', 1)[0]}.{sig}") is None
    # expired token is rejected (negative TTL: the expiry is in the past)
    expired = auth.make_token("admin", "manage", True, ttl_hours=-1)
    assert auth.read_token(expired) is None


# --- login / sessions -----------------------------------------------------------------

def test_login_success_sets_cookie(client):
    resp = login(client)
    assert resp.status_code == 200
    assert resp.json() == {"user": "admin", "role": "manage", "sensitive": True}
    assert settings.COOKIE_NAME in resp.cookies


def test_login_wrong_password_and_unknown_user(client):
    assert login(client, password="wrong").status_code == 401
    # unknown user: same 401, and the response must not reveal the difference
    assert login(client, username="ghost").status_code == 401


def test_login_throttle(client):
    for _ in range(10):
        assert login(client, password="wrong").status_code == 401
    # the 11th attempt is throttled even with the correct password
    assert login(client).status_code == 429


def test_throttle_cleared_on_success(client):
    for _ in range(5):
        login(client, password="wrong")
    assert login(client).status_code == 200  # success resets the window


def test_logout_clears_cookie(client):
    login(client)
    resp = client.post("/auth/logout")
    assert resp.status_code == 200
    # the cookie is deleted: /auth/me is 401 again
    assert client.get("/auth/me").status_code == 401


def test_me_requires_auth(client):
    assert client.get("/auth/me").status_code == 401
    login(client, "viewer", "viewer-test-pass")
    me = client.get("/auth/me").json()
    assert me == {"user": "viewer", "role": "view", "sensitive": False}


def test_removed_user_session_dies(client):
    login(client)
    # simulate removing the user from the config: the old cookie must not work
    original = dict(settings.USERS)
    settings.USERS.pop("admin")
    try:
        assert client.get("/auth/me").status_code == 401
    finally:
        settings.USERS.update(original)


# --- role enforcement -------------------------------------------------------------------

def test_view_cannot_control(client):
    login(client, "viewer", "viewer-test-pass")
    assert client.post("/control/pause", json={"paused": True}).status_code == 403
    assert client.post("/control/sync", json={"scope": "all"}).status_code == 403
    assert client.post("/control/rerank", json={"mode": "ce"}).status_code == 403
    assert client.post("/control/docker", json={"op": "restart", "service": "api"}).status_code == 403
    assert client.get("/control/audit").status_code == 403


def test_anonymous_cannot_read(client):
    assert client.get("/api/status").status_code == 401
    assert client.get("/events/search").status_code == 401
    assert client.get("/control/state").status_code == 401


# --- proxy (mocked API) --------------------------------------------------------------------

def test_panel_status_proxies(client, monkeypatch):
    monkeypatch.setattr(proxy, "api_post", lambda path: {"collection": "code", "sources": None})
    login(client)
    resp = client.get("/api/status")
    assert resp.status_code == 200
    assert resp.json()["collection"] == "code"


def test_panel_metrics_proxies(client, monkeypatch):
    monkeypatch.setattr(proxy, "api_get", lambda path: {"search": {"1h": {"count": 0}}})
    login(client)
    assert client.get("/api/metrics").status_code == 200


# --- journal views and the sensitive right ----------------------------------------------------

def _seed_journal(tmp_path):
    ev.append_event("api", {"type": "search", "request_id": "r1", "channel": "web",
                            "query_preview": "how to fix login", "duration_ms": 12.0,
                            "results": 2, "ok": True, "error": None})
    ev.append_event("api", {"type": "error", "component": "api", "operation": "search",
                            "message": "qdrant 502: boom", "request_id": "r2"})
    ev.append_event("indexing", {"type": "doc_upsert", "op": "added", "source": "git",
                                 "path": "a.py", "chunks": 3,
                                 "title": "a.py", "url": "https://x/a"})


def test_search_view_without_sensitive_is_redacted(client, tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path)
    _seed_journal(tmp_path)
    login(client, "viewer", "viewer-test-pass")
    events = client.get("/events/search").json()
    assert len(events) == 1
    assert events[0]["query_preview"] == "[redacted]"
    # the error view redacts the message too
    errors = client.get("/events/errors").json()
    assert errors[0]["message"] == "[redacted]"
    assert errors[0]["request_id"] == "r2"  # ids stay visible for cross-referencing


def test_search_view_with_sensitive_is_full(client, tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path)
    _seed_journal(tmp_path)
    login(client)  # admin has sensitive=true
    events = client.get("/events/search").json()
    assert events[0]["query_preview"] == "how to fix login"
    errors = client.get("/events/errors").json()
    assert errors[0]["message"] == "qdrant 502: boom"


def test_recent_additions_view(client, tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path)
    _seed_journal(tmp_path)
    login(client, "viewer", "viewer-test-pass")
    recent = client.get("/events/recent").json()
    assert recent[0]["op"] == "added" and recent[0]["path"] == "a.py"
    # the display heading and the link pass through even without the
    # sensitive right: they identify the document, they are not content
    assert recent[0]["title"] == "a.py"
    assert recent[0]["url"] == "https://x/a"


# --- control plane (mocked docker) --------------------------------------------------------------

def test_control_pause_and_state(client, tmp_path, monkeypatch):
    from rag import control
    monkeypatch.setattr(control, "CONTROL_DIR", tmp_path)
    monkeypatch.setattr(dockerctl, "all_status", lambda: [{"service": "api", "status": "running"}])
    login(client)
    resp = client.post("/control/pause", json={"paused": True})
    assert resp.status_code == 200
    assert control.is_paused() is True
    state = client.get("/control/state").json()
    assert state["paused"] is True
    # the action is audited
    audit = client.get("/control/audit").json()
    assert any(r["operation"] == "pause" and r["initiator"] == "admin" for r in audit)


def test_control_sync_trigger(client, tmp_path, monkeypatch):
    from rag import control
    monkeypatch.setattr(control, "CONTROL_DIR", tmp_path)
    login(client)
    resp = client.post("/control/sync", json={"scope": "source", "source": "owner/repo", "full": True})
    assert resp.status_code == 200
    trigger = control.read_trigger()
    assert trigger["scope"] == "source" and trigger["full"] is True
    # invalid scope: 400 and an audit error record
    bad = client.post("/control/sync", json={"scope": "nope"})
    assert bad.status_code == 400


def test_control_rerank(client, tmp_path, monkeypatch):
    from rag import control
    monkeypatch.setattr(control, "CONTROL_DIR", tmp_path)
    monkeypatch.setattr(proxy, "api_post",
                        lambda path, body=None: {"search": {"rerank_model_available": True}})
    login(client)
    assert client.post("/control/rerank", json={"mode": "blend"}).status_code == 200
    assert control.read_rerank_override() == "blend"
    assert client.post("/control/rerank", json={"mode": "turbo"}).status_code == 400


def test_control_rerank_rejected_without_model(client, tmp_path, monkeypatch):
    from rag import control
    monkeypatch.setattr(control, "CONTROL_DIR", tmp_path)
    monkeypatch.setattr(proxy, "api_post",
                        lambda path, body=None: {"search": {"rerank_model_available": False}})
    login(client)
    resp = client.post("/control/rerank", json={"mode": "ce"})
    assert resp.status_code == 409
    assert control.read_rerank_override() is None  # nothing was written
    # disabling never needs the model: no API call at all
    calls = []
    monkeypatch.setattr(proxy, "api_post", lambda path, body=None: calls.append(path))
    assert client.post("/control/rerank", json={"mode": "none"}).status_code == 200
    assert calls == []


def test_docker_allowlist_enforced(client, monkeypatch):
    calls = []
    monkeypatch.setattr(dockerctl, "docker", lambda args: (calls.append(args), (True, "ok"))[1])
    login(client)
    # allowed: restart of an allowed service
    resp = client.post("/control/docker", json={"op": "restart", "service": "indexer"})
    assert resp.status_code == 200
    assert calls and calls[-1][0] == "restart"
    # forbidden operation: rm — rejected before docker is called
    before = len(calls)
    resp = client.post("/control/docker", json={"op": "rm", "service": "indexer"})
    assert resp.status_code == 400
    assert len(calls) == before  # docker was NOT invoked
    # forbidden service: postgres
    resp = client.post("/control/docker", json={"op": "restart", "service": "postgres"})
    assert resp.status_code == 400
    assert len(calls) == before


def test_docker_status_service(client, monkeypatch):
    monkeypatch.setattr(dockerctl, "docker", lambda args: (True, "running"))
    login(client)
    resp = client.post("/control/docker", json={"op": "status", "service": "api"})
    assert resp.status_code == 200
    assert resp.json()["status"] == "running"


def test_disk_usage_parses_cli_rows(monkeypatch):
    # the CLI template fields of `docker system df` (TotalCount, not Total);
    # a template error yields no rows, never an exception
    monkeypatch.setattr(dockerctl, "docker", lambda args: (True,
        "Images|26|21|17.73GB|766MB (4%)\n"
        "Local Volumes|14|14|1.387GB|0B (0%)"))
    rows = dockerctl.disk_usage()
    assert rows[0] == {"type": "Images", "total": "26", "active": "21",
                       "size": "17.73GB", "reclaimable": "766MB (4%)"}
    assert len(rows) == 2
    monkeypatch.setattr(dockerctl, "docker", lambda args: (False, "template parsing error"))
    assert dockerctl.disk_usage() == []


# --- misc ---------------------------------------------------------------------------------------

def test_health_open(client):
    assert client.get("/health").status_code == 200


def test_openapi_documents_panel_contract(client):
    schema = client.get("/openapi.json").json()
    assert set(schema["paths"]) >= {"/auth/login", "/api/status", "/events/search",
                                    "/control/pause", "/control/docker"}