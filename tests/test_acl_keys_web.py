"""E2E tests for the ACL key management endpoints (TB-62 phase 3).

The real web app (``rag.web.main``) over a real ``acl.json`` in ``tmp_path``:
login through ``/auth/login`` (the conftest dummies), manage-role checks via
the session cookie, the real ``rag.web.acl_keys`` CRUD and the real
``rag.acl.save_acl_file`` write. Only the side-effect directories are
redirected (control dir for the audit, events dir) and ``RAG_ACL_FILE`` points
into ``tmp_path``.

Secret handling is the contract under test: the panel generates the secret
(``secrets.token_urlsafe(32)``), returns it exactly once in the creation
response, masks it everywhere else unless the user has the ``sensitive``
right, and never writes it to the audit journal.

Masking note: the exactly-eight-characters boundary of ``acl.mask_secret``
is finalized separately; these tests use realistic lengths (>= 16) and
short/empty values only.
"""
import hashlib
import json

import pytest
from fastapi.testclient import TestClient

import rag.events as ev
from rag import acl, control
from rag.web import main
from rag.web import settings as web_settings

# a realistic secret length (>= 16); the 8-char mask boundary is owned elsewhere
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


# --- mask_secret unit contract (no 8-char boundary here) ----------------------

def test_mask_secret_realistic_short_and_empty_values():
    # realistic length: first4...last4
    assert acl.mask_secret(SECRET) == SECRET[:4] + "..." + SECRET[-4:]
    # short and empty values never expose any fragment
    assert acl.mask_secret("abc") == "****"
    assert acl.mask_secret("") == "****"
    assert acl.mask_secret("   ") == "****"


# --- GET /control/acl/keys ------------------------------------------------------

def test_list_keys_requires_session(client, acl_path):
    assert client.get("/control/acl/keys").status_code == 401


def test_list_keys_view_role_forbidden(client, acl_path):
    login(client, "viewer", "viewer-test-pass")
    assert client.get("/control/acl/keys").status_code == 403


def test_list_keys_masks_for_manage_without_sensitive(client, acl_path, ops_user):
    seed_acl(acl_path, [
        {"name": "team-a", "key": SECRET, "kb": ["team-a"]},
        {"name": "tiny", "key": "abc"},  # short value: fully masked
    ])
    username, password = ops_user
    login(client, username, password)
    keys = client.get("/control/acl/keys").json()["keys"]
    assert [k["name"] for k in keys] == ["team-a", "tiny"]
    assert keys[0]["key"] == acl.mask_secret(SECRET)
    assert keys[0]["kb"] == ["team-a"]
    assert keys[1]["key"] == "****"
    # the full secret never leaks to a non-sensitive response
    assert SECRET not in client.get("/control/acl/keys").text


def test_list_keys_full_value_for_sensitive_manage(client, acl_path):
    seed_acl(acl_path, [{"name": "team-a", "key": SECRET, "kb": ["team-a"]}])
    login(client)  # admin: manage role + sensitive right
    keys = client.get("/control/acl/keys").json()["keys"]
    assert keys[0]["key"] == SECRET


def test_list_keys_missing_file_is_empty_list(client, acl_path):
    login(client)
    assert client.get("/control/acl/keys").json() == {"keys": []}


def test_list_keys_broken_file_is_500(client, acl_path):
    acl_path.write_text("{not json", encoding="utf-8")
    login(client)
    assert client.get("/control/acl/keys").status_code == 500


# --- POST /control/acl/keys -----------------------------------------------------

def test_create_key_scoped_success(client, acl_path):
    login(client)
    resp = client.post("/control/acl/keys",
                       json={"name": "team-a", "kb": ["team-a"],
                             "source": ["git"]})
    assert resp.status_code == 200
    body = resp.json()
    secret = body["key"]
    assert len(secret) >= 16  # generated, realistic length
    assert body["name"] == "team-a"
    assert body["kb"] == ["team-a"]
    assert body["source"] == ["git"]
    assert body["repo"] == []
    # the one-time distribution note travels with the secret
    assert "note" in body
    # the key shows up in the listing...
    listed = client.get("/control/acl/keys").json()["keys"]
    assert [k["name"] for k in listed] == ["team-a"]
    # ...and the file carries the version-1 document with the same secret
    data = read_acl(acl_path)
    assert data["version"] == 1
    entry = data["keys"][0]
    assert entry["name"] == "team-a"
    assert entry["key"] == secret
    assert entry["kb"] == ["team-a"]
    assert entry["source"] == ["git"]
    assert "repo" not in entry  # an empty dimension is omitted


def test_create_key_without_scopes_is_400(client, acl_path):
    login(client)
    resp = client.post("/control/acl/keys", json={"name": "scopeless"})
    assert resp.status_code == 400
    # nothing was written: a new key can never be unscoped
    assert not acl_path.exists()
    # the rejected attempt is audited as an error
    records = [r for r in control.read_audit()
               if r["operation"] == "acl_key_create"]
    assert len(records) == 1
    assert records[0]["result"] == "error"


def test_create_key_empty_scope_values_is_400(client, acl_path):
    login(client)
    resp = client.post("/control/acl/keys",
                       json={"name": "empty", "kb": ["", "  "],
                             "source": [], "repo": []})
    assert resp.status_code == 400
    assert not acl_path.exists()


def test_create_key_duplicate_name_is_409(client, acl_path):
    seed_acl(acl_path, [{"name": "team-a", "key": SECRET, "kb": ["team-a"]}])
    login(client)
    resp = client.post("/control/acl/keys",
                       json={"name": "team-a", "kb": ["other"]})
    assert resp.status_code == 409
    # the existing entry survived untouched
    assert read_acl(acl_path)["keys"][0]["key"] == SECRET


def test_create_secret_returned_once_and_never_audited(client, acl_path,
                                                        ops_user):
    login(client)
    resp = client.post("/control/acl/keys",
                       json={"name": "team-a", "kb": ["team-a"]})
    secret = resp.json()["key"]
    # the creation response is the one-time delivery: the secret sits in a
    # single field and the note says so
    assert [v for v in resp.json().values() if v == secret] == [secret]
    assert "only response" in resp.json()["note"]
    # every other response shows the key masked (the non-sensitive manage user)
    username, password = ops_user
    login(client, username, password)
    listed = client.get("/control/acl/keys").json()["keys"]
    assert listed[0]["key"] == acl.mask_secret(secret)
    # the audit journal never contains the secret, only name + scopes
    assert secret not in audit_text()
    records = [r for r in control.read_audit()
               if r["operation"] == "acl_key_create"]
    assert len(records) == 1
    assert records[0]["result"] == "ok"
    assert records[0]["initiator"] == "admin"
    assert records[0]["params"] == {"name": "team-a", "kb": ["team-a"],
                                    "source": [], "repo": []}
    # the same secret is in the file (the panel is the only writer here)
    assert read_acl(acl_path)["keys"][0]["key"] == secret
    assert secret not in audit_text()


def test_create_key_audited(client, acl_path):
    login(client)
    client.post("/control/acl/keys",
                json={"name": "team-a", "kb": ["team-a"], "repo": ["org/app"]})
    records = [r for r in control.read_audit()
               if r["operation"] == "acl_key_create"]
    assert len(records) == 1
    assert records[0]["component"] == "web"
    assert records[0]["params"]["repo"] == ["org/app"]


# --- PUT /control/acl/keys/{name} ------------------------------------------------

def test_update_key_changes_scopes(client, acl_path):
    seed_acl(acl_path, [{"name": "team-a", "key": SECRET, "kb": ["team-a"]}])
    login(client)
    resp = client.put("/control/acl/keys/team-a",
                      json={"kb": ["team-b", "team-c"], "source": ["git"]})
    assert resp.status_code == 200
    body = resp.json()
    assert body["name"] == "team-a"
    assert body["kb"] == ["team-b", "team-c"]
    assert body["source"] == ["git"]
    assert body["repo"] == []
    # the secret stays the same (the sensitive admin sees it in the response)
    assert body["key"] == SECRET
    # the file carries the new scopes; the removed dimension is dropped
    entry = read_acl(acl_path)["keys"][0]
    assert entry["kb"] == ["team-b", "team-c"]
    assert entry["source"] == ["git"]
    assert "repo" not in entry
    assert entry["key"] == SECRET


def test_update_key_unknown_name_is_404(client, acl_path):
    seed_acl(acl_path, [{"name": "team-a", "key": SECRET, "kb": ["team-a"]}])
    login(client)
    resp = client.put("/control/acl/keys/ghost", json={"kb": ["x"]})
    assert resp.status_code == 404
    # the 404 is audited as an error
    records = [r for r in control.read_audit()
               if r["operation"] == "acl_key_update"]
    assert len(records) == 1
    assert records[0]["result"] == "error"


def test_update_key_removing_all_scopes_is_400(client, acl_path):
    seed_acl(acl_path, [{"name": "team-a", "key": SECRET, "kb": ["team-a"]}])
    login(client)
    resp = client.put("/control/acl/keys/team-a",
                      json={"kb": [], "source": [], "repo": []})
    assert resp.status_code == 400
    # the file is untouched: a key can never become unscoped
    entry = read_acl(acl_path)["keys"][0]
    assert entry["kb"] == ["team-a"]


def test_update_key_audited_without_secret(client, acl_path):
    seed_acl(acl_path, [{"name": "team-a", "key": SECRET, "kb": ["team-a"]}])
    login(client)
    client.put("/control/acl/keys/team-a", json={"source": ["git"]})
    records = [r for r in control.read_audit()
               if r["operation"] == "acl_key_update"]
    assert len(records) == 1
    assert records[0]["result"] == "ok"
    assert records[0]["params"]["name"] == "team-a"
    assert records[0]["params"]["source"] == ["git"]
    assert SECRET not in audit_text()


# --- DELETE /control/acl/keys/{name} ----------------------------------------------

def test_delete_key_removes_entry(client, acl_path):
    seed_acl(acl_path, [
        {"name": "team-a", "key": SECRET, "kb": ["team-a"]},
        {"name": "team-b", "key": OTHER_SECRET, "kb": ["team-b"]},
    ])
    login(client)
    resp = client.delete("/control/acl/keys/team-a")
    assert resp.status_code == 200
    assert resp.json() == {"ok": True, "name": "team-a"}
    # the key is gone from the listing and from the file; the other survived
    names = [k["name"] for k in client.get("/control/acl/keys").json()["keys"]]
    assert names == ["team-b"]
    assert [e["name"] for e in read_acl(acl_path)["keys"]] == ["team-b"]


def test_delete_key_unknown_name_is_404(client, acl_path):
    seed_acl(acl_path, [{"name": "team-a", "key": SECRET, "kb": ["team-a"]}])
    login(client)
    resp = client.delete("/control/acl/keys/ghost")
    assert resp.status_code == 404
    records = [r for r in control.read_audit()
               if r["operation"] == "acl_key_delete"]
    assert len(records) == 1
    assert records[0]["result"] == "error"


def test_delete_key_audited(client, acl_path):
    seed_acl(acl_path, [{"name": "team-a", "key": SECRET, "kb": ["team-a"]}])
    login(client)
    client.delete("/control/acl/keys/team-a")
    records = [r for r in control.read_audit()
               if r["operation"] == "acl_key_delete"]
    assert len(records) == 1
    assert records[0]["result"] == "ok"
    assert records[0]["initiator"] == "admin"
    assert records[0]["params"] == {"name": "team-a"}
    assert SECRET not in audit_text()


# --- feature disabled: empty RAG_ACL_FILE is a 503, never a 500 -------------------

def test_all_endpoints_503_without_acl_file(client):
    # the autouse fixture leaves RAG_ACL_FILE unset: the feature is off
    login(client)
    assert client.get("/control/acl/keys").status_code == 503
    assert client.post("/control/acl/keys",
                       json={"name": "x", "kb": ["k"]}).status_code == 503
    assert client.put("/control/acl/keys/x",
                      json={"kb": ["k"]}).status_code == 503
    assert client.delete("/control/acl/keys/x").status_code == 503