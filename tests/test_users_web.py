"""E2E tests for the panel user management endpoints (/control/users*).

The real web app (``rag.web.main``) over a real ``users.json`` in ``tmp_path``
(the pattern of ``test_acl_rotate_web.py``): login through ``/auth/login``,
manage-role checks via the session cookie, the real ``rag.web.users`` store
with its hot-reload cache and the real atomic write of ``rag.control``.

Contract under test:

- the merged store: RAG_WEB_USERS (env) + users.json (file); on a name
  collision the env user wins, among file duplicates the first occurrence
  wins;
- CRUD over HTTP: create hashes the password (pbkdf2_sha256, the
  RAG_WEB_USERS format) and never returns it; the listing carries
  name/roles/enabled/source/updated_at only, sorted by name;
- 400 (short password, empty or unknown roles), 404 (unknown user), 409
  (duplicate name, env user, lockout guard for the last active manage);
- a disabled user cannot log in and an open session dies;
- a broken users.json at hot reload keeps the previous store and journals a
  system ``users_reload_error`` record; a broken file at startup stops the
  panel with RuntimeError;
- no password or hash ever reaches the responses or the audit journal.
"""
import hashlib
import importlib
import json

import pytest
from fastapi.testclient import TestClient

import rag.events as ev
from rag import control
from rag.web import main, users
from rag.web import settings as web_settings

ADMIN_PASS = "admin-test-pass"


@pytest.fixture(autouse=True)
def clean_throttle():
    main._FAILS.clear()
    yield
    main._FAILS.clear()


def _reset_cache():
    users._users_cache.update(data=None, mtime=None, at=0.0)


@pytest.fixture(autouse=True)
def isolated_dirs(tmp_path, monkeypatch):
    """Side-effect directories into tmp_path + a fresh users read cache."""
    monkeypatch.setattr(control, "CONTROL_DIR", tmp_path / "control")
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path / "events")
    _reset_cache()
    yield
    _reset_cache()


@pytest.fixture
def client():
    return TestClient(main.app)


def login(client, username="admin", password=ADMIN_PASS):
    return client.post("/auth/login", json={"username": username,
                                            "password": password})


def users_path():
    return control.CONTROL_DIR / "users.json"


def seed_users(entries):
    """Write users.json directly (the manual-edit/bootstrap path)."""
    control.CONTROL_DIR.mkdir(parents=True, exist_ok=True)
    users_path().write_text(json.dumps({"version": 1, "users": entries}),
                            encoding="utf-8")


def read_users_file():
    return json.loads(users_path().read_text(encoding="utf-8"))["users"]


def audit_records(operation):
    return [r for r in control.read_audit() if r["operation"] == operation]


def audit_text():
    p = control.CONTROL_DIR / "audit.jsonl"
    return p.read_text(encoding="utf-8") if p.is_file() else ""


def env_hash(password: str) -> str:
    """A deterministic pbkdf2 hash for the test fixtures (1000 iterations)."""
    salt = bytes(range(16))
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 1000)
    return f"pbkdf2_sha256$1000${salt.hex()}${digest.hex()}"


# --- role checks -----------------------------------------------------------------------------

def test_list_requires_session(client):
    assert client.get("/control/users").status_code == 401


def test_list_requires_manage(client):
    login(client, "viewer", "viewer-test-pass")
    assert client.get("/control/users").status_code == 403


# --- CRUD over HTTP ----------------------------------------------------------------------------

def test_create_lists_and_file_format(client):
    login(client)
    resp = client.post("/control/users", json={
        "name": "alice", "password": "alice-pass-012345", "roles": ["view"]})
    assert resp.status_code == 200
    assert resp.json() == {"ok": True, "name": "alice", "roles": ["view"],
                           "enabled": True}
    # the file carries the hash, never the password
    entries = read_users_file()
    assert len(entries) == 1
    entry = entries[0]
    assert entry["name"] == "alice"
    assert entry["password_hash"].startswith("pbkdf2_sha256$")
    assert entry["roles"] == ["view"]
    assert entry["enabled"] is True
    assert entry["updated_at"].endswith("Z")
    # the listing: merged, sorted by name, no hashes
    listing = client.get("/control/users").json()["users"]
    assert [u["name"] for u in listing] == ["admin", "alice", "viewer"]
    alice = listing[1]
    assert alice == {"name": "alice", "roles": ["view"], "enabled": True,
                     "source": "file", "updated_at": entry["updated_at"]}
    body_text = client.get("/control/users").text
    assert "pbkdf2" not in body_text
    assert "alice-pass-012345" not in body_text


def test_created_user_can_login(client):
    login(client)
    client.post("/control/users", json={"name": "alice",
                                        "password": "alice-pass-012345",
                                        "roles": ["view", "sensitive"]})
    # a fresh client: the file user authenticates through the merged store
    other = TestClient(main.app)
    resp = login(other, "alice", "alice-pass-012345")
    assert resp.status_code == 200
    assert resp.json() == {"user": "alice", "role": "view", "sensitive": True}
    me = other.get("/auth/me").json()
    assert me == {"user": "alice", "role": "view", "sensitive": True}
    # the wrong password stays 401 (unknown and wrong are indistinguishable)
    assert login(TestClient(main.app), "alice",
                 "wrong-password-01").status_code == 401


def test_update_roles_and_enabled(client):
    login(client)
    client.post("/control/users", json={"name": "alice",
                                        "password": "alice-pass-012345",
                                        "roles": ["view"]})
    # role change: view -> manage (the env admin stays an active manage,
    # so the lockout guard does not fire)
    resp = client.put("/control/users/alice", json={"roles": ["manage"]})
    assert resp.status_code == 200
    assert resp.json()["roles"] == ["manage"]
    assert read_users_file()[0]["roles"] == ["manage"]
    # the new role takes effect on the next lookup: alice can manage now
    other = TestClient(main.app)
    resp = login(other, "alice", "alice-pass-012345")
    assert resp.status_code == 200 and resp.json()["role"] == "manage"
    assert other.get("/control/users").status_code == 200
    # disabling: the open session dies and the login stops working
    resp = client.put("/control/users/alice", json={"enabled": False})
    assert resp.status_code == 200
    assert read_users_file()[0]["enabled"] is False
    assert other.get("/auth/me").status_code == 401
    assert login(TestClient(main.app), "alice",
                 "alice-pass-012345").status_code == 401
    # the password change: the old one dies, the new one works
    client.put("/control/users/alice", json={"enabled": True,
                                             "password": "new-alice-pass-01"})
    fresh = TestClient(main.app)
    assert login(fresh, "alice", "alice-pass-012345").status_code == 401
    assert login(fresh, "alice", "new-alice-pass-01").status_code == 200


def test_delete_user(client):
    login(client)
    client.post("/control/users", json={"name": "alice",
                                        "password": "alice-pass-012345",
                                        "roles": ["view"]})
    resp = client.delete("/control/users/alice")
    assert resp.status_code == 200
    assert resp.json() == {"ok": True, "name": "alice"}
    assert read_users_file() == []
    listing = client.get("/control/users").json()["users"]
    assert [u["name"] for u in listing] == ["admin", "viewer"]
    # the deleted user cannot log in
    assert login(TestClient(main.app), "alice",
                 "alice-pass-012345").status_code == 401


# --- error contract ------------------------------------------------------------------------------

def test_create_short_password_400(client):
    login(client)
    resp = client.post("/control/users", json={"name": "alice",
                                               "password": "short",
                                               "roles": ["view"]})
    assert resp.status_code == 400
    # nothing was written
    assert not users_path().exists()


def test_create_roles_validation_400(client):
    login(client)
    base = {"name": "alice", "password": "alice-pass-012345"}
    assert client.post("/control/users",
                       json={**base, "roles": []}).status_code == 400
    assert client.post("/control/users",
                       json={**base, "roles": ["superuser"]}).status_code == 400
    assert client.post("/control/users",
                       json={**base, "roles": ["view", "admin"]}).status_code == 400
    # an empty name is 400 as well
    assert client.post("/control/users", json={"name": "  ",
                                               "password": "alice-pass-012345",
                                               "roles": ["view"]}).status_code == 400
    assert not users_path().exists()
    # the 400s are audited as errors and never carry the password
    assert len(audit_records("user_create")) == 4
    assert all(r["result"] == "error" for r in audit_records("user_create"))
    assert "alice-pass-012345" not in audit_text()


def test_create_duplicate_409(client):
    login(client)
    # the env name is taken
    resp = client.post("/control/users", json={"name": "admin",
                                               "password": "admin-pass-012345",
                                               "roles": ["manage"]})
    assert resp.status_code == 409
    # a file name is taken too
    client.post("/control/users", json={"name": "alice",
                                        "password": "alice-pass-012345",
                                        "roles": ["view"]})
    resp = client.post("/control/users", json={"name": "alice",
                                               "password": "alice-pass-678901",
                                               "roles": ["manage"]})
    assert resp.status_code == 409
    assert [e["name"] for e in read_users_file()] == ["alice"]


def test_update_delete_env_user_409(client):
    login(client)
    resp = client.put("/control/users/admin", json={"roles": ["view"]})
    assert resp.status_code == 409
    # the hint points at .env + restart
    assert "RAG_WEB_USERS" in resp.json()["detail"]
    assert ".env" in resp.json()["detail"]
    resp = client.delete("/control/users/admin")
    assert resp.status_code == 409


def test_update_delete_unknown_user_404(client):
    login(client)
    assert client.put("/control/users/ghost",
                      json={"roles": ["view"]}).status_code == 404
    assert client.delete("/control/users/ghost").status_code == 404


def test_update_password_and_roles_validation_400(client):
    login(client)
    client.post("/control/users", json={"name": "alice",
                                        "password": "alice-pass-012345",
                                        "roles": ["view"]})
    assert client.put("/control/users/alice",
                      json={"password": "short"}).status_code == 400
    assert client.put("/control/users/alice",
                      json={"roles": []}).status_code == 400
    # the user survived the rejected updates
    entry = read_users_file()[0]
    assert entry["roles"] == ["view"] and entry["enabled"] is True


# --- the lockout guard ------------------------------------------------------------------------------

def test_lockout_guard_last_active_manage(client, monkeypatch):
    # a controlled world: the env store is empty and the only user is a file
    # manage user — the panel's last active manage is the target itself
    monkeypatch.setattr(web_settings, "USERS", {})
    seed_users([{"name": "boss", "password_hash": env_hash("boss-test-pass"),
                 "roles": ["manage"], "enabled": True,
                 "updated_at": "2026-01-01T00:00:00Z"}])
    assert login(client, "boss", "boss-test-pass").status_code == 200
    # self-demotion, self-disable and self-delete are all 409
    assert client.put("/control/users/boss",
                      json={"roles": ["view"]}).status_code == 409
    assert client.put("/control/users/boss",
                      json={"enabled": False}).status_code == 409
    assert client.delete("/control/users/boss").status_code == 409
    # once another active manage exists, the guard lets go
    resp = client.post("/control/users", json={"name": "second",
                                               "password": "second-pass-0123",
                                               "roles": ["manage"]})
    assert resp.status_code == 200
    assert client.put("/control/users/boss",
                      json={"enabled": False}).status_code == 200
    assert login(TestClient(main.app), "boss",
                 "boss-test-pass").status_code == 401


# --- the merge priorities ------------------------------------------------------------------------------

def test_env_wins_over_file(client):
    login(client)
    # a file entry shadowed by the env name "admin"
    seed_users([{"name": "admin", "password_hash": env_hash("file-admin-pass"),
                 "roles": ["view"], "enabled": True,
                 "updated_at": "2026-01-01T00:00:00Z"}])
    listing = client.get("/control/users").json()["users"]
    admins = [u for u in listing if u["name"] == "admin"]
    assert len(admins) == 1
    assert admins[0]["source"] == "env"  # the env entry is the effective one
    assert admins[0]["roles"] == ["manage", "sensitive"]  # from RAG_WEB_USERS
    # the env password works, the file password does not
    assert login(TestClient(main.app), "admin",
                 ADMIN_PASS).status_code == 200
    assert login(TestClient(main.app), "admin",
                 "file-admin-pass").status_code == 401


def test_file_duplicate_first_occurrence_wins(client):
    login(client)
    seed_users([
        {"name": "twice", "password_hash": env_hash("first-pass-012345"),
         "roles": ["view"], "enabled": True,
         "updated_at": "2026-01-01T00:00:00Z"},
        {"name": "twice", "password_hash": env_hash("second-pass-0123"),
         "roles": ["manage"], "enabled": True,
         "updated_at": "2026-01-01T00:00:00Z"},
    ])
    # the first occurrence is the effective record (view role, first password)
    resp = login(TestClient(main.app), "twice", "first-pass-012345")
    assert resp.status_code == 200
    assert resp.json()["role"] == "view"
    assert login(TestClient(main.app), "twice",
                 "second-pass-0123").status_code == 401
    # the listing shows the merged (deduplicated) view
    listing = client.get("/control/users").json()["users"]
    twices = [u for u in listing if u["name"] == "twice"]
    assert len(twices) == 1 and twices[0]["roles"] == ["view"]


# --- disabled users ------------------------------------------------------------------------------------

def test_disabled_user_login_401_and_session_dies(client):
    login(client)
    client.post("/control/users", json={"name": "alice",
                                        "password": "alice-pass-012345",
                                        "roles": ["view"]})
    other = TestClient(main.app)
    assert login(other, "alice", "alice-pass-012345").status_code == 200
    client.put("/control/users/alice", json={"enabled": False})
    # the open session dies with the disabled user
    assert other.get("/auth/me").status_code == 401
    assert other.get("/control/state").status_code == 401
    # a fresh login is 401 as well
    assert login(TestClient(main.app), "alice",
                 "alice-pass-012345").status_code == 401


# --- hot reload of a broken file ------------------------------------------------------------------------

def test_broken_file_on_reload_keeps_previous_store(client):
    login(client)
    client.post("/control/users", json={"name": "alice",
                                        "password": "alice-pass-012345",
                                        "roles": ["view"]})
    # prime the cache with the good file
    before = client.get("/control/users").json()["users"]
    assert [u["name"] for u in before] == ["admin", "alice", "viewer"]
    # an operator (or a bad deploy) corrupts the file
    users_path().write_text("{not json", encoding="utf-8")
    # force the TTL window to expire so the next read re-stats the file
    users._users_cache.update(at=0.0, mtime=None)
    # fail-safe: the previous store keeps serving
    after = client.get("/control/users").json()["users"]
    assert after == before
    assert login(TestClient(main.app), "alice",
                 "alice-pass-012345").status_code == 200
    # the failure is journaled as a system record with the validation detail
    records = audit_records("users_reload_error")
    assert len(records) == 1
    record = records[0]
    assert record["component"] == "web"
    assert record["initiator"] == "system"
    assert record["result"] == "error"
    assert "users.json" in record["params"]["detail"]
    # and the journal never carries the hash of the kept store
    assert "pbkdf2" not in audit_text()
    assert "alice-pass-012345" not in audit_text()


# --- startup fail-fast -------------------------------------------------------------------------------------

def test_startup_fail_fast_on_broken_file(tmp_path, monkeypatch):
    # a broken users.json must stop the panel at import (RuntimeError),
    # exactly like a broken ACL file stops the api
    broken = tmp_path / "control"
    broken.mkdir()
    (broken / "users.json").write_text("{oops", encoding="utf-8")
    monkeypatch.setattr(control, "CONTROL_DIR", broken)
    with pytest.raises(RuntimeError, match="users.json"):
        importlib.reload(users)
    # a valid file imports without error
    good = tmp_path / "control-good"
    good.mkdir()
    (good / "users.json").write_text(json.dumps(
        {"version": 1, "users": [{"name": "alice",
                                  "password_hash": "pbkdf2_sha256$1000$a$bb",
                                  "roles": ["view"], "enabled": True,
                                  "updated_at": "2026-01-01T00:00:00Z"}]}),
        encoding="utf-8")
    monkeypatch.setattr(control, "CONTROL_DIR", good)
    importlib.reload(users)
    # and the module surface is intact for the tests that follow
    assert users.lookup("nobody") is None


# --- audit ---------------------------------------------------------------------------------

def test_mutations_audited_without_secrets(client):
    login(client)
    client.post("/control/users", json={"name": "alice",
                                        "password": "alice-pass-012345",
                                        "roles": ["view"]})
    client.put("/control/users/alice", json={"roles": ["manage"],
                                             "password": "new-alice-pass-01"})
    client.delete("/control/users/alice")
    creates = audit_records("user_create")
    updates = audit_records("user_update")
    deletes = audit_records("user_delete")
    assert len(creates) == 1 and creates[0]["result"] == "ok"
    assert creates[0]["component"] == "web"
    assert creates[0]["initiator"] == "admin"
    assert creates[0]["params"] == {"name": "alice", "roles": ["view"]}
    assert len(updates) == 1
    assert updates[0]["params"] == {"name": "alice", "roles": ["manage"]}
    assert len(deletes) == 1
    assert deletes[0]["params"] == {"name": "alice"}
    # the journal carries no secret: no password, no hash
    text = audit_text()
    assert "alice-pass-012345" not in text
    assert "new-alice-pass-01" not in text
    assert "pbkdf2" not in text


def test_failed_mutations_audited_as_error(client):
    login(client)
    # duplicate: audited as an error
    client.post("/control/users", json={"name": "admin",
                                        "password": "admin-pass-012345",
                                        "roles": ["manage"]})
    records = audit_records("user_create")
    assert len(records) == 1
    assert records[0]["result"] == "error"
    assert records[0]["params"] == {"name": "admin", "roles": ["manage"]}
    # unknown user: 404 audited as an error
    client.delete("/control/users/ghost")
    records = audit_records("user_delete")
    assert len(records) == 1
    assert records[0]["result"] == "error"
    assert records[0]["params"] == {"name": "ghost"}
