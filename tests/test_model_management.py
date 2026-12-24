"""Embedding-model management: the panel plan (models.json) end to end.

Covers the whole slice "plan item 3: manage embedding models via API/panel":

- the curated catalog (``rag.model_catalog``) stays a well-formed quick-pick
  menu: unique valid plan ids, positive dims, copy-on-read (drift guard);
- ``control.get_model_plan``: a structural read of models.json — missing or
  broken file (bad JSON, wrong version, non-list payload, empty list) is
  None (fail-safe: env > default applies);
- ``rag.indexer.models.active_models`` priority: control file > env
  baseline > single-model default; a semantically broken declared plan
  (bad dim, duplicate names) falls back to env fail-safe;
- ``rag.web.models_view``: the GET state (source control|env|default, known
  menu, effective entries from /status — unavailable API degrades to null,
  never fails), and the writer (strict validation through the indexer's own
  ``parse_embed_models``, atomic file with version/stamps, ``all: true``
  deletion, round-trip through the control reader);
- the panel routes ``GET/PUT /control/models`` over the real app: roles
  (GET any session, PUT manage-only), the file format, the audit entries
  (``models_update``, errors included) and a panel write reaching
  ``active_models`` in the same process.

Offline: no network (the API /status is faked at the proxy boundary), no
Qdrant, no real embedding models; the control directory is a tmp path.
"""
import json

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import rag.events as ev
from rag import control
from rag.indexer.models import (_NAME_RE, active_models, default_entry)
from rag.model_catalog import KNOWN_MODELS, known_models
from rag.web import main, models_view, proxy

ADMIN_PASS = "admin-test-pass"

PLAN = [
    {"name": "minilm",
     "model": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
     "dim": 384, "default": True},
    {"name": "mpnet",
     "model": "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
     "dim": 768},
]
ENV_PLAN_JSON = json.dumps(PLAN)


# ---------------- fixtures and helpers ------------------------------------------------

def _api_down(path, body=None):
    raise HTTPException(status_code=502, detail="RAG API unreachable")


@pytest.fixture(autouse=True)
def clean_throttle():
    main._FAILS.clear()
    yield
    main._FAILS.clear()


@pytest.fixture(autouse=True)
def isolated_dirs(tmp_path, monkeypatch):
    """Side-effect directories into tmp_path; no env plan leaks in."""
    monkeypatch.setattr(control, "CONTROL_DIR", tmp_path / "control")
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path / "events")
    monkeypatch.delenv("RAG_EMBED_MODELS", raising=False)
    control._config_cache.clear()
    yield
    control._config_cache.clear()


@pytest.fixture(autouse=True)
def api_down(monkeypatch):
    """The API is unreachable by default; the effective-plan tests opt in."""
    monkeypatch.setattr(proxy, "api_post", _api_down)


@pytest.fixture
def client():
    return TestClient(main.app)


def login(client, username="admin", password=ADMIN_PASS):
    return client.post("/auth/login", json={"username": username,
                                            "password": password})


def models_path():
    return control.CONTROL_DIR / "models.json"


def invalidate():
    """Force the control reader to re-read after a direct file write (the
    container clock can give two fast writes the same st_mtime)."""
    with control._config_cache_lock:
        control._config_cache.pop(str(control.CONTROL_DIR / "models.json"), None)


def write_models_file(models, version=1):
    """Write models.json directly (the manual-edit/bootstrap path)."""
    control.CONTROL_DIR.mkdir(parents=True, exist_ok=True)
    models_path().write_text(
        json.dumps({"version": version, "models": models,
                    "updated_at": "2026-01-01T00:00:00Z",
                    "updated_by": "admin"}), encoding="utf-8")
    invalidate()


def audit_records(operation):
    return [r for r in control.read_audit() if r["operation"] == operation]


# ---------------- a) the curated catalog stays well-formed --------------------------------

def test_catalog_is_non_empty_and_well_formed():
    assert KNOWN_MODELS, "the known-models menu must not be empty"
    names = [entry["name"] for entry in KNOWN_MODELS]
    assert len(set(names)) == len(names)  # unique plan ids
    for entry in KNOWN_MODELS:
        # the names must survive the indexer's strict plan validation
        assert _NAME_RE.match(entry["name"]), \
            f"catalog name {entry['name']!r} is not a valid plan id"
        assert isinstance(entry["model"], str) and entry["model"].strip()
        dim = entry["dim"]
        assert isinstance(dim, int) and not isinstance(dim, bool) and dim > 0


def test_known_models_returns_copies():
    original = [dict(entry) for entry in KNOWN_MODELS]
    first = known_models()
    first[0]["name"] = "hacked"
    first[0]["dim"] = 1
    first.append({"name": "extra", "model": "m", "dim": 1})
    assert KNOWN_MODELS == tuple(original)      # the catalog is untouched
    assert known_models() == original           # the next call is clean


# ---------------- b) control.get_model_plan: structural read -------------------------------

def test_get_model_plan_missing_is_none():
    assert control.get_model_plan() is None


def test_get_model_plan_valid_returns_the_list():
    write_models_file(PLAN)
    assert control.get_model_plan() == PLAN


@pytest.mark.parametrize("payload", [
    "{not json",                                     # malformed JSON
    "[1, 2, 3]",                                     # top level is not a dict
    json.dumps({"version": 2, "models": PLAN}),      # wrong version
    json.dumps({"version": 1, "models": {"a": 1}}),  # models is not a list
    json.dumps({"version": 1}),                      # models missing
])
def test_get_model_plan_broken_is_none(payload):
    control.CONTROL_DIR.mkdir(parents=True, exist_ok=True)
    models_path().write_text(payload, encoding="utf-8")
    invalidate()
    assert control.get_model_plan() is None


def test_get_model_plan_empty_list_is_broken():
    # the fail-safe rule of the MCP tool set, mirrored: an empty plan through
    # a malformed file must not silently empty the plan (env applies)
    write_models_file([])
    assert control.get_model_plan() is None


# ---------------- c) active_models priority: control > env > default ------------------------

def test_active_models_env_only(monkeypatch):
    monkeypatch.setenv("RAG_EMBED_MODELS", ENV_PLAN_JSON)
    entries = active_models()
    assert [e["name"] for e in entries] == ["minilm", "mpnet"]
    assert entries[0]["default"] is True
    assert entries[0]["collection"] == "code_minilm"


def test_active_models_control_wins_over_env(monkeypatch):
    monkeypatch.setenv("RAG_EMBED_MODELS", ENV_PLAN_JSON)
    other = [{"name": "e5", "model": "intfloat/multilingual-e5-large",
              "dim": 1024}]
    write_models_file(other)
    entries = active_models()
    assert [e["name"] for e in entries] == ["e5"]
    assert entries[0]["collection"] == "code_e5"


def test_active_models_broken_control_falls_back_to_env(monkeypatch):
    monkeypatch.setenv("RAG_EMBED_MODELS", ENV_PLAN_JSON)
    # structurally fine for the control reader (a non-empty list) but
    # semantically invalid: the indexer-side validator rejects them and the
    # env baseline applies (a broken control file never stops the indexer)
    write_models_file([{"name": "a", "model": "m", "dim": 0}])
    assert [e["name"] for e in active_models()] == ["minilm", "mpnet"]
    write_models_file([{"name": "dup", "model": "m1", "dim": 8},
                       {"name": "dup", "model": "m2", "dim": 8}])
    assert [e["name"] for e in active_models()] == ["minilm", "mpnet"]


def test_active_models_neither_control_nor_env_is_the_default():
    assert active_models() == [default_entry()]


# ---------------- d) models_view.models_state ------------------------------------------------

def test_models_state_default_without_file_and_env():
    state = models_view.models_state()
    assert state["source"] == "default"
    assert state["models"] == []
    assert state["known"] == known_models()
    assert state["effective"] is None
    assert state["effective_available"] is False


def test_models_state_env(monkeypatch):
    monkeypatch.setenv("RAG_EMBED_MODELS", ENV_PLAN_JSON)
    state = models_view.models_state()
    assert state["source"] == "env"
    assert state["models"] == PLAN


def test_models_state_broken_env_is_default(monkeypatch):
    # the panel never crashes on a broken baseline (lenient structural read)
    monkeypatch.setenv("RAG_EMBED_MODELS", "[broken")
    state = models_view.models_state()
    assert state["source"] == "default"
    assert state["models"] == []


def test_models_state_control_wins(monkeypatch):
    monkeypatch.setenv("RAG_EMBED_MODELS", ENV_PLAN_JSON)
    write_models_file(PLAN)
    state = models_view.models_state()
    assert state["source"] == "control"
    assert state["models"] == PLAN
    # the effective plan still reports what the API runs (unavailable here)
    assert state["effective_available"] is False


def test_models_state_effective_from_status(monkeypatch):
    entries = [{"name": "minilm", "model": "m-mini", "dim": 384,
                "collection": "code_minilm", "default": True, "points": 5}]
    monkeypatch.setattr(
        proxy, "api_post",
        lambda path, body=None: {"embed_models": {"default": "minilm",
                                                  "entries": entries}})
    state = models_view.models_state()
    assert state["effective"] == entries
    assert state["effective_available"] is True


def test_models_state_null_section_is_unavailable(monkeypatch):
    monkeypatch.setattr(proxy, "api_post",
                        lambda path, body=None: {"embed_models": None})
    state = models_view.models_state()
    assert state["effective"] is None
    assert state["effective_available"] is False


# ---------------- e) models_view.apply_models: the writer ------------------------------------

def test_apply_models_writes_file_and_round_trips():
    state = models_view.apply_models(PLAN, False, "admin")
    assert state["source"] == "control"
    assert state["models"] == PLAN
    data = json.loads(models_path().read_text(encoding="utf-8"))
    assert data["version"] == 1
    assert data["models"] == PLAN
    assert data["updated_by"] == "admin"
    assert data["updated_at"].endswith("Z")
    # round-trip: the control reader sees exactly what was applied
    assert control.get_model_plan() == PLAN


@pytest.mark.parametrize("models", [
    None,                                                      # neither plan nor all
    [],                                                         # empty list
    "not-a-list",                                               # wrong type
    [{"name": "a", "model": "m", "dim": 0}],                    # zero dim
    [{"name": "a", "model": "m", "dim": "384"}],                # dim as string
    [{"name": "bad name", "model": "m", "dim": 8}],             # invalid name
    [{"name": "a", "model": "", "dim": 8}],                     # empty model
    [{"name": "a", "model": "m", "dim": 8},
     {"name": "a", "model": "m2", "dim": 8}],                   # duplicate names
    [{"name": "a", "model": "m", "dim": 8, "default": True},
     {"name": "b", "model": "m2", "dim": 8, "default": True}],  # two defaults
])
def test_apply_models_invalid_is_400(models):
    with pytest.raises(HTTPException) as exc:
        models_view.apply_models(models, False, "admin")
    assert exc.value.status_code == 400
    assert not models_path().exists()       # nothing was written


def test_apply_models_all_removes_the_file(monkeypatch):
    monkeypatch.setenv("RAG_EMBED_MODELS", ENV_PLAN_JSON)
    models_view.apply_models(PLAN, False, "admin")
    assert models_path().exists()
    state = models_view.apply_models(None, True, "admin")
    assert not models_path().exists()
    assert state["source"] == "env"
    assert state["models"] == PLAN
    # idempotent when there is no file
    state = models_view.apply_models(None, True, "admin")
    assert state["source"] == "env"


def test_apply_models_all_without_env_is_default():
    models_view.apply_models(PLAN, False, "admin")
    state = models_view.apply_models(None, True, "admin")
    assert state["source"] == "default"
    assert state["models"] == []


# ---------------- f) the panel routes (/control/models) ----------------------------------------

def test_models_routes_registered():
    routes = {(route.path, method) for route in main.app.routes
              for method in getattr(route, "methods", ())}
    assert ("/control/models", "GET") in routes
    assert ("/control/models", "PUT") in routes


def test_models_get_requires_session(client):
    assert client.get("/control/models").status_code == 401


def test_models_get_viewer_ok(client):
    login(client, "viewer", "viewer-test-pass")
    body = client.get("/control/models").json()
    assert body["source"] == "default"
    assert body["models"] == []
    assert body["known"] == known_models()


def test_models_put_requires_manage(client):
    login(client, "viewer", "viewer-test-pass")
    resp = client.put("/control/models", json={"models": PLAN})
    assert resp.status_code == 403


def test_models_put_writes_file_and_audit(client):
    login(client)
    resp = client.put("/control/models", json={"models": PLAN})
    assert resp.status_code == 200
    assert resp.json()["source"] == "control"
    assert resp.json()["models"] == PLAN
    # the file on disk: version 1, the acting user, a parseable plan
    data = json.loads(models_path().read_text(encoding="utf-8"))
    assert data["version"] == 1
    assert data["models"] == PLAN
    assert data["updated_by"] == "admin"
    assert data["updated_at"].endswith("Z")
    # a subsequent GET reflects the change immediately (cache invalidated)
    assert client.get("/control/models").json()["models"] == PLAN
    records = audit_records("models_update")
    assert len(records) == 1
    assert records[0]["result"] == "ok"
    assert records[0]["params"] == {"models": PLAN}


def test_models_put_invalid_is_400_and_audited(client):
    login(client)
    resp = client.put("/control/models",
                      json={"models": [{"name": "a", "model": "m", "dim": 0}]})
    assert resp.status_code == 400
    assert not models_path().exists()
    records = audit_records("models_update")
    assert len(records) == 1 and records[0]["result"] == "error"


def test_models_put_empty_body_is_400(client):
    login(client)
    assert client.put("/control/models", json={}).status_code == 400


def test_models_put_wrong_type_is_422(client):
    # a type error is the framework's job (pydantic), the view's 400 is for
    # well-typed but invalid content
    login(client)
    resp = client.put("/control/models", json={"models": "all"})
    assert resp.status_code == 422


def test_models_put_all_deletes_file(client):
    login(client)
    client.put("/control/models", json={"models": PLAN})
    assert models_path().exists()
    resp = client.put("/control/models", json={"all": True})
    assert resp.status_code == 200
    assert resp.json()["source"] == "default"
    assert resp.json()["models"] == []
    assert not models_path().exists()
    assert audit_records("models_update")[-1]["params"] == {"all": True}


def test_models_get_effective_from_status(client, monkeypatch):
    login(client)
    entries = [{"name": "minilm", "model": "m", "dim": 384,
                "collection": "code_minilm", "default": True, "points": 3}]
    monkeypatch.setattr(
        proxy, "api_post",
        lambda path, body=None: {"embed_models": {"default": "minilm",
                                                  "entries": entries}})
    body = client.get("/control/models").json()
    assert body["effective_available"] is True
    assert body["effective"] == entries


def test_models_get_api_down_never_fails(client):
    login(client)  # api_down is the default fixture
    resp = client.get("/control/models")
    assert resp.status_code == 200
    assert resp.json()["effective_available"] is False


def test_declared_plan_reaches_active_models(client, monkeypatch):
    # the whole slice in one process: a panel write wins over the env
    # baseline for the indexer-side resolution (priority control > env)
    monkeypatch.setenv("RAG_EMBED_MODELS", ENV_PLAN_JSON)
    login(client)
    other = [{"name": "e5", "model": "intfloat/multilingual-e5-large",
              "dim": 1024}]
    resp = client.put("/control/models", json={"models": other})
    assert resp.status_code == 200
    entries = active_models()
    assert [e["name"] for e in entries] == ["e5"]
