"""E2E tests for the panel schedule endpoints (GET/PUT /control/schedule).

The real web app (``rag.web.main``) over a real ``schedule.json`` in
``tmp_path`` (the pattern of ``test_users_web.py``): login through
``/auth/login``, role checks via the session cookie, the real control reader
(``rag.control.get_schedule``) and the real atomic write of ``rag.control``.

Contract under test:

- the effective view merges control file > env > code default per field,
  each field carries ``{value, source}`` and the ``updated`` stamps mirror
  the file (None when there is no valid file);
- PUT is partial (model_fields_set): only the sent fields are touched,
  ``null`` removes a field (the env layer applies again), ``""`` for window
  is an explicit no-window override;
- 400 on an empty body, a non-positive or non-integer interval, a malformed
  window or a non-boolean sync_on_start;
- the audit carries the sent fields (``schedule_update``), errors included;
- roles: GET for any authenticated user, PUT manage-only;
- the indexer sees the override: the poll loop resolves per iteration
  (control file > env > default, per field), a broken file fails safe to env.
"""
import json

import pytest
from fastapi.testclient import TestClient

import rag.events as ev
from rag import control
from rag.web import main

ADMIN_PASS = "admin-test-pass"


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


@pytest.fixture
def client():
    return TestClient(main.app)


def login(client, username="admin", password=ADMIN_PASS):
    return client.post("/auth/login", json={"username": username,
                                            "password": password})


def schedule_path():
    return control.CONTROL_DIR / "schedule.json"


def invalidate():
    """Force the control reader to re-read after a direct file write.

    Two fast writes can share one st_mtime in the container (coarse clock);
    the TTL cache would treat the file as unchanged without this."""
    with control._config_cache_lock:
        control._config_cache.pop(str(control.CONTROL_DIR / "schedule.json"), None)


def write_schedule(**fields):
    """Write schedule.json directly (the manual-edit/bootstrap path)."""
    control.CONTROL_DIR.mkdir(parents=True, exist_ok=True)
    schedule_path().write_text(json.dumps({"version": 1, **fields}),
                               encoding="utf-8")
    invalidate()


def read_schedule_file():
    return json.loads(schedule_path().read_text(encoding="utf-8"))


def audit_records(operation):
    return [r for r in control.read_audit() if r["operation"] == operation]


# --- role checks ----------------------------------------------------------------------------

def test_schedule_get_requires_session(client):
    assert client.get("/control/schedule").status_code == 401


def test_schedule_put_requires_manage(client):
    login(client, "viewer", "viewer-test-pass")
    resp = client.put("/control/schedule", json={"interval_sec": 60})
    assert resp.status_code == 403


# --- GET: the effective view ------------------------------------------------------------------

def test_schedule_get_default_attribution(client, monkeypatch):
    login(client)
    for var in ("RAG_SYNC_INTERVAL_SEC", "RAG_POLL_SECONDS",
                "RAG_SYNC_WINDOW", "RAG_SYNC_ON_START"):
        monkeypatch.delenv(var, raising=False)
    resp = client.get("/control/schedule")
    assert resp.status_code == 200
    assert resp.json() == {
        "interval_sec": {"value": 300, "source": "default"},
        "window": {"value": None, "source": "default"},
        "sync_on_start": {"value": True, "source": "default"},
        "updated": None,
    }


def test_schedule_get_env_attribution(client, monkeypatch):
    login(client)
    monkeypatch.setenv("RAG_SYNC_INTERVAL_SEC", "90")
    monkeypatch.setenv("RAG_SYNC_WINDOW", "09:00-17:00")
    monkeypatch.setenv("RAG_SYNC_ON_START", "false")
    body = client.get("/control/schedule").json()
    assert body["interval_sec"] == {"value": 90, "source": "env"}
    assert body["window"] == {"value": "09:00-17:00", "source": "env"}
    assert body["sync_on_start"] == {"value": False, "source": "env"}
    assert body["updated"] is None


def test_schedule_get_control_attribution(client, monkeypatch):
    login(client)
    monkeypatch.setenv("RAG_SYNC_INTERVAL_SEC", "90")
    write_schedule(interval_sec=120, window="22:00-06:00",
                   updated_at="2026-01-01T00:00:00Z", updated_by="admin")
    body = client.get("/control/schedule").json()
    # the file wins per field; the absent field falls back to env/default
    assert body["interval_sec"] == {"value": 120, "source": "control"}
    assert body["window"] == {"value": "22:00-06:00", "source": "control"}
    assert body["sync_on_start"] == {"value": True, "source": "default"}
    assert body["updated"] == {"updated_at": "2026-01-01T00:00:00Z",
                               "updated_by": "admin"}


def test_schedule_get_broken_file_falls_back(client, monkeypatch):
    login(client)
    monkeypatch.setenv("RAG_SYNC_INTERVAL_SEC", "90")
    control.CONTROL_DIR.mkdir(parents=True, exist_ok=True)
    schedule_path().write_text("{oops", encoding="utf-8")
    invalidate()
    body = client.get("/control/schedule").json()
    # fail-safe: the env layer applies, no updated stamps
    assert body["interval_sec"] == {"value": 90, "source": "env"}
    assert body["updated"] is None


# --- PUT: partial update ------------------------------------------------------------------------

def test_schedule_put_partial_and_file_format(client, monkeypatch):
    login(client)
    for var in ("RAG_SYNC_INTERVAL_SEC", "RAG_POLL_SECONDS",
                "RAG_SYNC_WINDOW", "RAG_SYNC_ON_START"):
        monkeypatch.delenv(var, raising=False)
    resp = client.put("/control/schedule", json={"interval_sec": 60})
    assert resp.status_code == 200
    # the response is the new effective view (same shape as GET)
    body = resp.json()
    assert body["interval_sec"] == {"value": 60, "source": "control"}
    assert body["window"] == {"value": None, "source": "default"}
    assert body["sync_on_start"] == {"value": True, "source": "default"}
    assert body["updated"]["updated_by"] == "admin"
    assert body["updated"]["updated_at"].endswith("Z")
    # the file carries version 1 + stamps, only the sent field
    data = read_schedule_file()
    assert data["version"] == 1
    assert data["interval_sec"] == 60
    assert "window" not in data and "sync_on_start" not in data
    assert data["updated_by"] == "admin"
    # a second PUT keeps the first field (partial by model_fields_set)
    resp = client.put("/control/schedule", json={"window": "09:00-17:00"})
    assert resp.status_code == 200
    data = read_schedule_file()
    assert data["interval_sec"] == 60          # kept
    assert data["window"] == "09:00-17:00"
    assert resp.json()["window"] == {"value": "09:00-17:00", "source": "control"}


def test_schedule_put_validations_400(client):
    login(client)
    # empty body: at least one field is required
    assert client.put("/control/schedule", json={}).status_code == 400
    # interval_sec: positive int only
    assert client.put("/control/schedule",
                      json={"interval_sec": 0}).status_code == 400
    assert client.put("/control/schedule",
                      json={"interval_sec": -5}).status_code == 400
    assert client.put("/control/schedule",
                      json={"interval_sec": "abc"}).status_code == 400
    assert client.put("/control/schedule",
                      json={"interval_sec": True}).status_code == 400
    # window: "HH:MM-HH:MM" or "" only
    assert client.put("/control/schedule",
                      json={"window": "garbage"}).status_code == 400
    assert client.put("/control/schedule",
                      json={"window": "24:00-25:00"}).status_code == 400
    assert client.put("/control/schedule",
                      json={"window": 42}).status_code == 400
    # sync_on_start: bool only
    assert client.put("/control/schedule",
                      json={"sync_on_start": "yes"}).status_code == 400
    # nothing was written
    assert not schedule_path().exists()
    # the 400s are audited as errors with the sent fields
    records = audit_records("schedule_update")
    assert len(records) == 9
    assert all(r["result"] == "error" for r in records)


def test_schedule_put_null_removes_field(client, monkeypatch):
    login(client)
    monkeypatch.setenv("RAG_SYNC_INTERVAL_SEC", "90")
    client.put("/control/schedule",
               json={"interval_sec": 60, "window": "09:00-17:00"})
    # null removes the override: env applies again for that field only
    resp = client.put("/control/schedule", json={"interval_sec": None})
    assert resp.status_code == 200
    assert resp.json()["interval_sec"] == {"value": 90, "source": "env"}
    assert resp.json()["window"] == {"value": "09:00-17:00", "source": "control"}
    data = read_schedule_file()
    assert "interval_sec" not in data
    assert data["window"] == "09:00-17:00"    # the other field survived


def test_schedule_put_empty_window_is_explicit_no_window(client, monkeypatch):
    login(client)
    monkeypatch.setenv("RAG_SYNC_WINDOW", "09:00-17:00")
    resp = client.put("/control/schedule", json={"window": ""})
    assert resp.status_code == 200
    # "" overrides the env window with an explicit "no restriction"
    assert resp.json()["window"] == {"value": "", "source": "control"}
    assert read_schedule_file()["window"] == ""
    # null instead rolls the field back to env
    resp = client.put("/control/schedule", json={"window": None})
    assert resp.json()["window"] == {"value": "09:00-17:00", "source": "env"}


def test_schedule_put_sync_on_start(client):
    login(client)
    resp = client.put("/control/schedule", json={"sync_on_start": False})
    assert resp.status_code == 200
    assert resp.json()["sync_on_start"] == {"value": False, "source": "control"}
    assert read_schedule_file()["sync_on_start"] is False


# --- audit ------------------------------------------------------------------------------------------

def test_schedule_put_audit(client):
    login(client)
    client.put("/control/schedule", json={"interval_sec": 60, "window": None})
    records = audit_records("schedule_update")
    assert len(records) == 1
    record = records[0]
    assert record["component"] == "web"
    assert record["initiator"] == "admin"
    assert record["result"] == "ok"
    # params = exactly the fields the client sent (null included)
    assert record["params"] == {"interval_sec": 60, "window": None}


# --- the indexer side sees the override (integration) -------------------------------------------------

def test_indexer_sees_override(monkeypatch):
    """The poll loop re-resolves per iteration: control file > env > default."""
    from rag.indexer import main as indexer_main

    monkeypatch.setenv("RAG_SYNC_INTERVAL_SEC", "90")
    monkeypatch.delenv("RAG_SYNC_WINDOW", raising=False)
    monkeypatch.delenv("RAG_SYNC_ON_START", raising=False)
    monkeypatch.delenv("RAG_POLL_SECONDS", raising=False)

    # no file: the env applies
    eff = indexer_main._effective_schedule()
    assert eff == {"interval_sec": 90, "window": None, "sync_on_start": True}

    # the file overrides field by field
    write_schedule(interval_sec=30, window="22:00-06:00")
    eff = indexer_main._effective_schedule()
    assert eff == {"interval_sec": 30, "window": "22:00-06:00",
                   "sync_on_start": True}

    # a broken field falls back to env for that field only
    write_schedule(interval_sec=-5, window="09:00-17:00")
    eff = indexer_main._effective_schedule()
    assert eff["interval_sec"] == 90          # field dropped -> env
    assert eff["window"] == "09:00-17:00"     # valid field still applies

    # a broken file fails safe to env (the reader already warned once)
    schedule_path().write_text("{oops", encoding="utf-8")
    invalidate()
    eff = indexer_main._effective_schedule()
    assert eff == {"interval_sec": 90, "window": None, "sync_on_start": True}
