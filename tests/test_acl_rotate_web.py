"""E2E tests for the ACL key rotation endpoint (POST /control/acl/keys/{name}/rotate).

The real web app (``rag.web.main``) over a real ``acl.json`` in ``tmp_path``
(the CRUD-style of ``test_acl_keys_web.py``): login through ``/auth/login``,
manage-role checks via the session cookie, the real ``rag.web.acl_keys``
rotation and the real ``rag.acl.save_acl_file`` write.

Contract under test:

- the name and the scopes of the key stay, the secret is regenerated
  (``secrets.token_urlsafe(32)``) and returned exactly once;
- the response carries ``{"name", "key", "rotated_at"}`` (UTC ISO);
- the old secret stops working after the api's next hot reload (checked at
  the ``acl.build_store`` level: the rebuilt store authenticates the new
  secret and rejects the old one);
- 404 for an unknown name, 503 without ``RAG_ACL_FILE``;
- the audit carries the operation ``acl_key_rotate`` with the name only —
  neither the old nor the new secret ever reaches it.
"""
import hashlib
import json
from datetime import datetime

import pytest
from fastapi.testclient import TestClient

import rag.events as ev
from rag import acl, control
from rag.web import main
from rag.web import settings as web_settings

SECRET = "panel-test-secret-value-0123456789abcd"
OTHER_SECRET = "another-panel-secret-value-654321dcba"


@pytest.fixture(autouse=True)
def clean_throttle():
    main._FAILS.clear()
    yield
    main._FAILS.clear()


@pytest.fixture(autouse=True)
def isolated_dirs(tmp_path, monkeypatch):
    """Side-effect directories into tmp_path; no RAG_ACL_FILE by default."""
    monkeypatch.setattr(control, "CONTROL_DIR", tmp_path / "control")
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path / "events")
    monkeypatch.delenv("RAG_ACL_FILE", raising=False)


@pytest.fixture
def acl_path(isolated_dirs, tmp_path, monkeypatch):
    """The feature on: RAG_ACL_FILE points into tmp_path."""
    path = tmp_path / "acl.json"
    monkeypatch.setenv("RAG_ACL_FILE", str(path))
    return path


@pytest.fixture
def client():
    return TestClient(main.app)


@pytest.fixture
def ops_user(monkeypatch):
    """A manage-role user WITHOUT the sensitive right (the masked viewer)."""
    password = "ops-test-pass"
    salt = bytes(range(16))  # same deterministic salt as the conftest dummies
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 1000)
    monkeypatch.setitem(web_settings.USERS, "ops", {
        "password_hash": f"pbkdf2_sha256$1000${salt.hex()}${digest.hex()}",
        "role": "manage",
        "sensitive": False,
    })
    return "ops", password


def login(client, username="admin", password="admin-test-pass"):
    return client.post("/auth/login", json={"username": username,
                                            "password": password})


def seed_acl(path, entries):
    path.write_text(json.dumps({"version": 1, "keys": entries}),
                    encoding="utf-8")


def read_acl(path):
    return json.loads(path.read_text(encoding="utf-8"))


def audit_text():
    p = control.CONTROL_DIR / "audit.jsonl"
    return p.read_text(encoding="utf-8") if p.is_file() else ""


# --- role checks -------------------------------------------------------------------

def test_rotate_requires_session(client, acl_path):
    assert client.post("/control/acl/keys/team-a/rotate").status_code == 401


def test_rotate_view_role_forbidden(client, acl_path):
    login(client, "viewer", "viewer-test-pass")
    assert client.post("/control/acl/keys/team-a/rotate").status_code == 403


# --- the rotation itself -------------------------------------------------------------

def test_rotate_regenerates_secret_and_keeps_name_and_scopes(client, acl_path):
    seed_acl(acl_path, [
        {"name": "team-a", "key": SECRET, "kb": ["team-a"],
         "source": ["git"], "repo": ["org/app"]},
    ])
    login(client)
    resp = client.post("/control/acl/keys/team-a/rotate")
    assert resp.status_code == 200
    body = resp.json()
    # the contract response: exactly name + the new secret + the UTC timestamp
    assert set(body) == {"name", "key", "rotated_at"}
    assert body["name"] == "team-a"
    new_secret = body["key"]
    assert new_secret and new_secret != SECRET
    assert len(new_secret) >= 16  # token_urlsafe(32), a realistic length
    rotated_at = datetime.fromisoformat(body["rotated_at"])
    assert rotated_at.tzinfo is not None  # UTC ISO
    # the secret is carried exactly once in the response
    assert [v for v in body.values() if v == new_secret] == [new_secret]
    # the file: the new secret is in place, the scopes and the name untouched
    entry = read_acl(acl_path)["keys"][0]
    assert entry["name"] == "team-a"
    assert entry["key"] == new_secret
    assert entry["kb"] == ["team-a"]
    assert entry["source"] == ["git"]
    assert entry["repo"] == ["org/app"]
    # the previous state survives as the .bak backup of the atomic write
    backup = acl_path.with_suffix(".json.bak")
    assert backup.is_file()
    assert SECRET in backup.read_text(encoding="utf-8")


def test_rotate_old_secret_stops_working_after_reload(client, acl_path):
    seed_acl(acl_path, [{"name": "team-a", "key": SECRET, "kb": ["team-a"]}])
    login(client)
    new_secret = client.post("/control/acl/keys/team-a/rotate").json()["key"]
    # the store the api rebuilds on its next hot reload (the rotation is an
    # ordinary file edit from its point of view)
    store = acl.build_store(set(), str(acl_path))
    assert store.authenticate(SECRET) is None      # the old secret is dead
    principal = store.authenticate(new_secret)     # the new one works
    assert principal is not None
    assert principal.name == "team-a"
    assert principal.kb == ("team-a",)


def test_rotate_leaves_other_entries_untouched(client, acl_path):
    seed_acl(acl_path, [
        {"name": "team-a", "key": SECRET, "kb": ["team-a"]},
        {"name": "team-b", "key": OTHER_SECRET, "kb": ["team-b"]},
    ])
    login(client)
    resp = client.post("/control/acl/keys/team-a/rotate")
    assert resp.status_code == 200
    entries = read_acl(acl_path)["keys"]
    assert [e["name"] for e in entries] == ["team-a", "team-b"]  # order kept
    assert entries[0]["key"] == resp.json()["key"]
    assert entries[1]["key"] == OTHER_SECRET  # the other key is untouched
    assert entries[1]["kb"] == ["team-b"]


# --- error contract -------------------------------------------------------------------

def test_rotate_unknown_name_is_404(client, acl_path):
    seed_acl(acl_path, [{"name": "team-a", "key": SECRET, "kb": ["team-a"]}])
    login(client)
    resp = client.post("/control/acl/keys/ghost/rotate")
    assert resp.status_code == 404
    # the 404 is audited as an error
    records = [r for r in control.read_audit()
               if r["operation"] == "acl_key_rotate"]
    assert len(records) == 1
    assert records[0]["result"] == "error"
    # nothing was written: the file keeps its single entry
    assert [e["name"] for e in read_acl(acl_path)["keys"]] == ["team-a"]


def test_rotate_503_without_acl_file(client):
    # the autouse fixture leaves RAG_ACL_FILE unset: the feature is off
    login(client)
    assert client.post("/control/acl/keys/team-a/rotate").status_code == 503


# --- audit: the secret never reaches the journal ----------------------------------------

def test_rotate_audited_without_secrets(client, acl_path):
    seed_acl(acl_path, [{"name": "team-a", "key": SECRET, "kb": ["team-a"]}])
    login(client)
    new_secret = client.post("/control/acl/keys/team-a/rotate").json()["key"]
    records = [r for r in control.read_audit()
               if r["operation"] == "acl_key_rotate"]
    assert len(records) == 1
    record = records[0]
    assert record["component"] == "web"
    assert record["result"] == "ok"
    assert record["initiator"] == "admin"
    # params carry the name only — never a secret
    assert record["params"] == {"name": "team-a"}
    assert SECRET not in audit_text()
    assert new_secret not in audit_text()


def test_rotate_audits_error_for_unknown_name_without_secrets(client, acl_path):
    seed_acl(acl_path, [{"name": "team-a", "key": SECRET, "kb": ["team-a"]}])
    login(client)
    client.post("/control/acl/keys/ghost/rotate")
    assert SECRET not in audit_text()
    records = [r for r in control.read_audit()
               if r["operation"] == "acl_key_rotate"]
    assert len(records) == 1
    assert records[0]["result"] == "error"
    assert records[0]["params"] == {"name": "ghost"}