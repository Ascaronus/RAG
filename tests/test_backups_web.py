"""E2E tests for the panel backup endpoints (/control/backups*).

The real web app (``rag.web.main``) over a tmp bundle directory: the docker
command is stubbed at ``dockerctl.docker`` (the argv is recorded; a snapshot
simulates the api side by writing the bundle manifest into the tmp volume).
The network and the docker daemon are never touched.

Contract under test:

- GET lists the bundles that have a readable manifest (name, created_at,
  size_bytes, collections, with_acl/has_graph/has_state/has_lessons), newest
  first;
- POST runs the FIXED argv ``docker exec rag-api python -m rag.backup
  snapshot --out /backups/<name>`` (``--include-acl`` when requested;
  ``--include-lessons`` by default — RAG-75); the bundle name is a
  server-generated UTC stamp — the client never chooses it;
- restore requires ``{"confirm": true}`` (400 otherwise), validates the name
  (400), needs a readable manifest (404) and reports a docker failure as 502;
- roles: read for any session, writes manage only; both audited, no secrets.
"""
import json
import re

import pytest
from fastapi.testclient import TestClient

import rag.events as ev
from rag import backup, control
from rag.web import backups, dockerctl, main

ADMIN_PASS = "admin-test-pass"
NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")


@pytest.fixture(autouse=True)
def clean_throttle():
    main._FAILS.clear()
    yield
    main._FAILS.clear()


@pytest.fixture(autouse=True)
def isolated_dirs(tmp_path, monkeypatch):
    monkeypatch.setattr(control, "CONTROL_DIR", tmp_path / "control")
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path / "events")
    monkeypatch.setattr(backups, "BACKUPS_DIR", tmp_path / "backups")
    yield


@pytest.fixture
def client():
    return TestClient(main.app)


def login(client, username="admin", password=ADMIN_PASS):
    return client.post("/auth/login", json={"username": username,
                                            "password": password})


def make_bundle(name, with_acl=False, with_lessons=False):
    """A bundle directory exactly as the api container would leave it."""
    bundle = backups.BACKUPS_DIR / name
    bundle.mkdir(parents=True, exist_ok=True)
    items = [{"kind": backup.KIND_SNAPSHOT, "name": "s", "collection": "code",
              "file": "code-x.snapshot", "sha256": "a" * 64, "size": 100}]
    if with_acl:
        items.append({"kind": backup.KIND_ACL, "name": "acl.json",
                      "file": "acl.json", "sha256": "b" * 64, "size": 50})
    if with_lessons:
        items.append({"kind": backup.KIND_LESSONS, "name": "lessons.json",
                      "file": "lessons.json", "sha256": "c" * 64, "size": 40})
    manifest = {"version": 1, "created": "2026-12-12T17:00:00Z", "items": items}
    (bundle / backup.MANIFEST_NAME).write_text(json.dumps(manifest),
                                               encoding="utf-8")
    return manifest


@pytest.fixture
def fake_docker(monkeypatch):
    """Record the docker argv; a snapshot simulates the api-side write."""
    calls: list[list[str]] = []

    def fake_docker(args):
        calls.append(list(args))
        if "snapshot" in args:
            make_bundle(args[args.index("--out") + 1].rsplit("/", 1)[-1],
                        with_acl="--include-acl" in args,
                        with_lessons="--include-lessons" in args)
        return True, "ok"

    monkeypatch.setattr(dockerctl, "docker", fake_docker)
    return calls


def audit_records(operation):
    return [r for r in control.read_audit() if r["operation"] == operation]


# --- roles ------------------------------------------------------------------------------

def test_list_requires_session(client):
    assert client.get("/control/backups").status_code == 401


def test_viewer_reads_but_cannot_write(client):
    login(client, "viewer", "viewer-test-pass")
    assert client.get("/control/backups").status_code == 200
    assert client.post("/control/backups", json={}).status_code == 403
    assert client.post("/control/backups/x/restore",
                       json={"confirm": True}).status_code == 403


# --- listing ------------------------------------------------------------------------------

def test_list_empty(client):
    login(client)
    assert client.get("/control/backups").json() == {"backups": []}


def test_list_shows_manifest_bundles_newest_first(client):
    login(client)
    make_bundle("20261212T170000Z")
    make_bundle("20261213T180000Z", with_acl=True, with_lessons=True)
    # a directory without a manifest is not a bundle
    (backups.BACKUPS_DIR / "garbage").mkdir(parents=True, exist_ok=True)
    body = client.get("/control/backups").json()["backups"]
    assert [entry["name"] for entry in body] == ["20261213T180000Z",
                                                  "20261212T170000Z"]
    assert body[0] == {"name": "20261213T180000Z",
                       "created_at": "2026-12-12T17:00:00Z",
                       "size_bytes": 190, "collections": ["code"],
                       "with_acl": True, "has_graph": False,
                       "has_state": False, "has_lessons": True}
    assert body[1]["size_bytes"] == 100 and body[1]["with_acl"] is False
    assert body[1]["has_lessons"] is False


# --- snapshot ------------------------------------------------------------------------------

def test_create_backup_runs_the_fixed_argv(client, fake_docker):
    login(client)
    resp = client.post("/control/backups", json={})
    assert resp.status_code == 200
    name = resp.json()["name"]
    assert NAME_RE.match(name)
    # lessons are included by default (RAG-75); ACL stays opt-in
    assert fake_docker == [["exec", "rag-api", "python", "-m", "rag.backup",
                            "snapshot", "--out", f"/backups/{name}",
                            "--include-lessons"]]
    # the simulated bundle carries snapshot (100) + lessons (40)
    assert resp.json()["size_bytes"] == 140
    assert resp.json()["collections"] == ["code"]
    assert resp.json()["has_lessons"] is True
    assert audit_records("backup_create")[-1]["params"] == \
        {"with_acl": False, "with_lessons": True}


def test_create_backup_with_acl_adds_the_flag(client, fake_docker):
    login(client)
    resp = client.post("/control/backups", json={"with_acl": True})
    assert resp.status_code == 200
    assert "--include-acl" in fake_docker[0]
    assert "--include-lessons" in fake_docker[0]
    assert resp.json()["with_acl"] is True
    assert audit_records("backup_create")[-1]["params"] == \
        {"with_acl": True, "with_lessons": True}


def test_create_backup_without_lessons_drops_the_flag(client, fake_docker):
    login(client)
    resp = client.post("/control/backups", json={"with_lessons": False})
    assert resp.status_code == 200
    assert "--include-lessons" not in fake_docker[0]
    assert resp.json()["has_lessons"] is False
    assert audit_records("backup_create")[-1]["params"] == \
        {"with_acl": False, "with_lessons": False}


def test_create_backup_docker_failure_is_502(client, monkeypatch):
    monkeypatch.setattr(dockerctl, "docker",
                        lambda args: (False, "snapshot download failed"))
    login(client)
    resp = client.post("/control/backups", json={})
    assert resp.status_code == 502
    assert "snapshot download failed" in resp.json()["detail"]
    assert audit_records("backup_create")[-1]["result"] == "error"


# --- restore --------------------------------------------------------------------------------

def test_restore_requires_confirm(client, fake_docker):
    login(client)
    make_bundle("20261212T170000Z")
    # absent confirm and explicit false are both 400 (the body defaults to false)
    assert client.post("/control/backups/20261212T170000Z/restore",
                       json={}).status_code == 400
    assert client.post("/control/backups/20261212T170000Z/restore",
                       json={"confirm": False}).status_code == 400
    assert fake_docker == []


def test_restore_rejects_invalid_names(client, fake_docker):
    login(client)
    # a name with characters outside the mask never reaches docker
    resp = client.post("/control/backups/bad%20name/restore",
                       json={"confirm": True})
    assert resp.status_code == 400
    # the dot-only names match the mask but resolve to a parent directory —
    # they are rejected outright, never a traversal into the docker argv
    assert client.post("/control/backups/%2E/restore",
                       json={"confirm": True}).status_code == 400
    assert client.post("/control/backups/%2E%2E/restore",
                       json={"confirm": True}).status_code == 400
    assert fake_docker == []


def test_restore_missing_manifest_is_404(client, fake_docker):
    login(client)
    assert client.post("/control/backups/nope/restore",
                       json={"confirm": True}).status_code == 404
    assert fake_docker == []


def test_restore_success_runs_the_fixed_argv(client, fake_docker):
    login(client)
    make_bundle("20261212T170000Z")
    resp = client.post("/control/backups/20261212T170000Z/restore",
                       json={"confirm": True})
    assert resp.status_code == 200
    assert resp.json()["name"] == "20261212T170000Z"
    assert resp.json()["restored"] is True
    assert resp.json()["collections"] == ["code"]
    assert fake_docker == [["exec", "rag-api", "python", "-m", "rag.backup",
                            "restore", "--manifest",
                            "/backups/20261212T170000Z/manifest.json"]]
    assert audit_records("backup_restore")[-1]["params"] == {
        "name": "20261212T170000Z"}


def test_restore_docker_failure_is_502(client, monkeypatch):
    monkeypatch.setattr(dockerctl, "docker", lambda args: (False, "checksum mismatch"))
    login(client)
    make_bundle("20261212T170000Z")
    resp = client.post("/control/backups/20261212T170000Z/restore",
                       json={"confirm": True})
    assert resp.status_code == 502
    assert "checksum mismatch" in resp.json()["detail"]
    assert audit_records("backup_restore")[-1]["result"] == "error"
