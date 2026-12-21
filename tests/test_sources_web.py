"""E2E tests for the panel sources endpoints (GET/PUT /control/sources).

The real web app (``rag.web.main``) over a real ``sources.json`` in
``tmp_path`` (the pattern of ``test_users_web.py``): login through
``/auth/login``, role checks via the session cookie, the real control reader
(``rag.control.get_disabled_sources``) and the real atomic write. The API
``/status`` is mocked at the proxy boundary (no network): by default it is
unreachable, which must degrade to ``freshness_available: false`` and never
fail the page.

Contract under test:

- the listing carries every catalog name (``rag.source_catalog``) with its
  enabled flag; the freshness entries are grouped from the ``/status``
  ``sources`` section by the state-key name part (the colon prevents the
  ``youtrack`` / ``youtrack-att`` prefix collision);
- an unreachable API or a null ``sources`` section -> ``freshness_available``
  false and null freshness for all (never 500);
- PUT replaces the disabled list: unknown names are 400 (nothing written),
  values are trimmed and duplicates collapsed; the file carries version 1 +
  updated stamps; an empty list re-enables everything;
- the audit carries the sent list (``sources_update``), errors included;
- roles: GET for any authenticated user, PUT manage-only.
"""
import json

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import rag.events as ev
from rag import control
from rag.source_catalog import SOURCE_NAMES
from rag.web import main, proxy

ADMIN_PASS = "admin-test-pass"


def _api_down(path, body=None):
    raise HTTPException(status_code=502, detail="RAG API unreachable")


@pytest.fixture(autouse=True)
def clean_throttle():
    main._FAILS.clear()
    yield
    main._FAILS.clear()


@pytest.fixture(autouse=True)
def isolated_dirs(tmp_path, monkeypatch):
    """Side-effect directories into tmp_path."""
    monkeypatch.setattr(control, "CONTROL_DIR", tmp_path / "control")
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path / "events")
    yield


@pytest.fixture(autouse=True)
def api_down(monkeypatch):
    """The API is unreachable by default; the freshness tests opt in."""
    monkeypatch.setattr(proxy, "api_post", _api_down)
    yield


@pytest.fixture
def client():
    return TestClient(main.app)


def login(client, username="admin", password=ADMIN_PASS):
    return client.post("/auth/login", json={"username": username,
                                            "password": password})


def sources_path():
    return control.CONTROL_DIR / "sources.json"


def invalidate():
    """Force the control reader to re-read after a direct file write (the
    container clock can give two fast writes the same st_mtime)."""
    with control._config_cache_lock:
        control._config_cache.pop(str(control.CONTROL_DIR / "sources.json"), None)


def write_sources(disabled):
    """Write sources.json directly (the manual-edit/bootstrap path)."""
    control.CONTROL_DIR.mkdir(parents=True, exist_ok=True)
    sources_path().write_text(
        json.dumps({"version": 1, "disabled": disabled,
                    "updated_at": "2026-01-01T00:00:00Z",
                    "updated_by": "admin"}), encoding="utf-8")
    invalidate()


def read_sources_file():
    return json.loads(sources_path().read_text(encoding="utf-8"))


def audit_records(operation):
    return [r for r in control.read_audit() if r["operation"] == operation]


# --- role checks ----------------------------------------------------------------------------

def test_sources_get_requires_session(client):
    assert client.get("/control/sources").status_code == 401


def test_sources_get_view_role_ok(client):
    login(client, "viewer", "viewer-test-pass")
    resp = client.get("/control/sources")
    assert resp.status_code == 200
    assert resp.json()["freshness_available"] is False


def test_sources_put_requires_manage(client):
    login(client, "viewer", "viewer-test-pass")
    resp = client.put("/control/sources", json={"disabled": ["kiwi"]})
    assert resp.status_code == 403


# --- GET ------------------------------------------------------------------------------------------

def test_sources_get_shape_when_api_down(client):
    login(client)
    resp = client.get("/control/sources")
    assert resp.status_code == 200          # never 500
    body = resp.json()
    assert body["freshness_available"] is False
    assert body["disabled"] == []
    assert [s["name"] for s in body["sources"]] == list(SOURCE_NAMES)
    assert all(s["enabled"] is True for s in body["sources"])
    assert all(s["freshness"] is None for s in body["sources"])


def test_sources_get_freshness_from_status(client, monkeypatch):
    login(client)
    entries = {
        "youtrack:host": {"last_attempt_result": "ok", "documents": 5},
        "youtrack-att:server": {"last_attempt_result": "ok", "documents": 2},
        "owner/repo": {"last_attempt_result": "ok", "documents": 9},
    }
    monkeypatch.setattr(proxy, "api_post",
                        lambda path, body=None: {"sources": entries})
    body = client.get("/control/sources").json()
    assert body["freshness_available"] is True
    by_name = {s["name"]: s for s in body["sources"]}
    assert by_name["youtrack"]["freshness"] == {
        "youtrack:host": entries["youtrack:host"]}
    # the colon prevents the prefix collision: youtrack does NOT pick up
    # youtrack-att entries
    assert by_name["youtrack-att"]["freshness"] == {
        "youtrack-att:server": entries["youtrack-att:server"]}
    assert by_name["kiwi"]["freshness"] is None
    # git repository keys are not tied to a connector name
    assert all(s["freshness"] is None
               for s in body["sources"] if s["name"] not in ("youtrack", "youtrack-att"))


def test_sources_get_null_section_is_unavailable(client, monkeypatch):
    login(client)
    # the API answers but carries no measurement (state unreadable)
    monkeypatch.setattr(proxy, "api_post",
                        lambda path, body=None: {"sources": None})
    body = client.get("/control/sources").json()
    assert body["freshness_available"] is False
    assert all(s["freshness"] is None for s in body["sources"])


def test_sources_disabled_reflected_in_get(client):
    login(client)
    write_sources(["kiwi"])
    body = client.get("/control/sources").json()
    assert body["disabled"] == ["kiwi"]
    by_name = {s["name"]: s for s in body["sources"]}
    assert by_name["kiwi"]["enabled"] is False
    assert by_name["youtrack"]["enabled"] is True


# --- PUT ------------------------------------------------------------------------------------------

def test_sources_put_unknown_name_400(client):
    login(client)
    resp = client.put("/control/sources", json={"disabled": ["kiwi", "nope"]})
    assert resp.status_code == 400
    assert "nope" in resp.json()["detail"]
    assert not sources_path().exists()      # nothing was written
    records = audit_records("sources_update")
    assert len(records) == 1 and records[0]["result"] == "error"
    assert records[0]["params"] == {"disabled": ["kiwi", "nope"]}


def test_sources_put_trim_dedup_and_file_format(client):
    login(client)
    resp = client.put("/control/sources",
                      json={"disabled": [" youtrack ", "youtrack", " kiwi "]})
    assert resp.status_code == 200
    assert resp.json() == {"disabled": ["youtrack", "kiwi"]}
    data = read_sources_file()
    assert data["version"] == 1
    assert data["disabled"] == ["youtrack", "kiwi"]
    assert data["updated_by"] == "admin"
    assert data["updated_at"].endswith("Z")


def test_sources_put_empty_list_re_enables_all(client):
    login(client)
    write_sources(["kiwi"])
    resp = client.put("/control/sources", json={"disabled": []})
    assert resp.status_code == 200
    assert resp.json() == {"disabled": []}
    body = client.get("/control/sources").json()
    assert body["disabled"] == []
    assert all(s["enabled"] for s in body["sources"])


def test_sources_put_audit(client):
    login(client)
    client.put("/control/sources", json={"disabled": ["kiwi"]})
    records = audit_records("sources_update")
    assert len(records) == 1
    record = records[0]
    assert record["component"] == "web"
    assert record["initiator"] == "admin"
    assert record["result"] == "ok"
    assert record["params"] == {"disabled": ["kiwi"]}
