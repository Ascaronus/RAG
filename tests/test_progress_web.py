"""E2E tests for GET /control/progress.

The real web app over tmp control/events directories: the heartbeat file, the
pause flag, the pending trigger and the run_progress journal are all seeded
directly (the writers are the indexer/api containers). The network is never
touched.

Contract under test:

- the empty state is honest: no heartbeat -> age/last_run None, alive False;
- a heartbeat younger than 2 * the effective sync interval is alive; the
  interval follows the indexer priority (control file > env > default 300);
- an unparseable timestamp is "not alive", never a fake age;
- paused mirrors pause.json (the ground truth, not the heartbeat snapshot);
- active_command is the pending trigger.json until its command_id is acked;
- recent_progress: the last 10 run_progress events, newest first, numeric/ids
  fields only;
- any authenticated session may read (no write endpoints exist).
"""
import json
from datetime import datetime, timedelta, timezone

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
    monkeypatch.setattr(control, "CONTROL_DIR", tmp_path / "control")
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path / "events")
    yield


@pytest.fixture
def client():
    return TestClient(main.app)


def login(client, username="admin", password=ADMIN_PASS):
    return client.post("/auth/login", json={"username": username,
                                            "password": password})


def iso(seconds_ago: float) -> str:
    when = datetime.now(timezone.utc) - timedelta(seconds=seconds_ago)
    return when.strftime("%Y-%m-%dT%H:%M:%SZ")


def write_heartbeat(**fields):
    ev.EVENTS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {"ts": fields.pop("ts", iso(5)), **fields}
    (ev.EVENTS_DIR / "heartbeat.json").write_text(json.dumps(payload),
                                                  encoding="utf-8")


def write_control(name, data):
    control.CONTROL_DIR.mkdir(parents=True, exist_ok=True)
    (control.CONTROL_DIR / name).write_text(json.dumps(data), encoding="utf-8")


# --- roles ------------------------------------------------------------------------------

def test_requires_session(client):
    assert client.get("/control/progress").status_code == 401


def test_viewer_can_read(client):
    login(client, "viewer", "viewer-test-pass")
    assert client.get("/control/progress").status_code == 200


# --- the honest empty state ----------------------------------------------------------------

def test_empty_state(client):
    login(client)
    body = client.get("/control/progress").json()
    assert body == {"heartbeat": None, "heartbeat_age_sec": None,
                    "alive": False, "last_run": None, "paused": False,
                    "active_command": None, "recent_progress": []}


def test_corrupt_heartbeat_is_no_heartbeat(client):
    login(client)
    ev.EVENTS_DIR.mkdir(parents=True, exist_ok=True)
    (ev.EVENTS_DIR / "heartbeat.json").write_text("[1, 2, 3]", encoding="utf-8")
    body = client.get("/control/progress").json()
    assert body["heartbeat"] is None and body["alive"] is False


# --- liveness ------------------------------------------------------------------------------

def test_fresh_heartbeat_is_alive(client):
    login(client)
    write_heartbeat(cycle=3, phase="idle", run_id="run-abc", paused=False,
                    sleep_seconds=300)
    body = client.get("/control/progress").json()
    assert body["alive"] is True
    assert body["heartbeat_age_sec"] is not None
    assert body["heartbeat_age_sec"] <= 10
    assert body["last_run"] == "run-abc"
    assert body["heartbeat"]["phase"] == "idle"


def test_stale_heartbeat_is_not_alive(client):
    login(client)
    # default interval 300 -> the threshold is 600 s
    write_heartbeat(ts=iso(3600), cycle=1, phase="idle", run_id="run-old")
    body = client.get("/control/progress").json()
    assert body["alive"] is False
    assert body["heartbeat_age_sec"] >= 3599


def test_unparseable_timestamp_is_not_alive(client):
    login(client)
    write_heartbeat(ts="not-a-timestamp", phase="idle")
    body = client.get("/control/progress").json()
    assert body["alive"] is False
    assert body["heartbeat_age_sec"] is None


def test_control_interval_widens_the_threshold(client):
    login(client)
    # a long schedule interval (control file) widens the liveness threshold:
    # a 1-hour-old heartbeat is still alive with interval_sec=7200
    write_control("schedule.json", {"version": 1, "interval_sec": 7200})
    control._config_cache.clear()
    write_heartbeat(ts=iso(3600), phase="idle", run_id="run-slow")
    body = client.get("/control/progress").json()
    assert body["alive"] is True


# --- pause and active command -----------------------------------------------------------------

def test_paused_mirrors_pause_json(client):
    login(client)
    assert client.get("/control/progress").json()["paused"] is False
    write_control("pause.json", {"paused": True})
    assert client.get("/control/progress").json()["paused"] is True


def test_active_command_until_acked(client):
    login(client)
    trigger = {"command_id": "cmd-1", "scope": "all", "source": None,
               "full": False}
    write_control("trigger.json", trigger)
    body = client.get("/control/progress").json()
    assert body["active_command"] == trigger
    # the ack by command_id clears the pending command
    write_control("ack.json", {"command_id": "cmd-1", "result": "ok",
                               "message": "", "finished_at": iso(1)})
    assert client.get("/control/progress").json()["active_command"] is None


# --- recent progress events ---------------------------------------------------------------------

def test_recent_progress_last_ten_newest_first(client):
    login(client)
    for i in range(12):
        ev.append_event("indexing", {
            "type": "run_progress", "run_id": "run-1", "phase": f"repo-{i}",
            "processed": i, "added": i, "updated": 0, "skipped": 0,
            "errors": 0, "total": 12,
            # a field outside the contract must never leak into the view
            "secret-ish": "should-not-appear"})
    ev.append_event("indexing", {"type": "doc_upsert", "run_id": "run-1"})
    body = client.get("/control/progress").json()
    recent = body["recent_progress"]
    assert len(recent) == 10
    # newest first: the last appended progress event is repo-11
    assert recent[0]["phase"] == "repo-11"
    assert recent[-1]["phase"] == "repo-2"
    assert all(set(entry) == {"ts", "run_id", "phase", "processed", "added",
                              "updated", "skipped", "errors", "total"}
               for entry in recent)
    assert "secret-ish" not in json.dumps(recent)
