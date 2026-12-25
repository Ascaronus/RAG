"""Indexer side of the control plane (TB-55): pause skips cycles, triggers run once."""
import json
from types import SimpleNamespace

import pytest

import rag.events as ev
from rag import control
from rag.indexer import sync
from rag.qdrant import QdrantError


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Isolated control dir, event dir and no-op side effects for sync_all."""
    monkeypatch.setattr(control, "CONTROL_DIR", tmp_path / "control")
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path / "events")
    monkeypatch.setattr(sync, "RAG_REPOS", [])
    calls = {"repo": [], "external": 0, "lex": 0}

    def fake_repo(plan, state, slug):
        calls["repo"].append(slug)

    monkeypatch.setattr(sync, "sync_repo_index", fake_repo)
    monkeypatch.setattr(sync, "sync_external", lambda m, s: calls.__setitem__("external", calls["external"] + 1))
    monkeypatch.setattr(sync, "ensure_lex_collection", lambda: None)
    monkeypatch.setattr(sync, "lex_reconcile", lambda: calls.__setitem__("lex", calls["lex"] + 1))
    monkeypatch.setattr(sync, "save_state", lambda state: None)
    monkeypatch.setattr(sync, "sweep_orphans", lambda *a, **k: None)
    return calls


def test_paused_cycle_is_skipped(env):
    control.set_paused(True, "admin")
    sync.sync_all(None, {})
    assert env["repo"] == []          # no repository was synced
    assert env["external"] == 0
    hb = ev.read_heartbeat()
    assert hb is not None and hb["phase"] == "paused"


def test_unpaused_cycle_runs(env):
    sync.sync_all(None, {})
    assert env["repo"] == []          # RAG_REPOS is empty in this fixture
    assert env["external"] == 1       # sync_external ran
    assert env["lex"] == 1


def test_trigger_source_scope_runs_once_and_acks(env, tmp_path, monkeypatch):
    monkeypatch.setattr(sync, "source_names", lambda: ["demo"])
    class FakeSource:
        name = "demo"
        slug = "host"
    monkeypatch.setattr(sync, "create_source", lambda name, e: FakeSource())
    synced = []
    monkeypatch.setattr(sync, "sync_source_index",
                        lambda m, s, src: synced.append(src.name))

    trigger = control.issue_trigger(scope="source", source="demo:host",
                                    requested_by="admin")
    state: dict = {"demo:host": {"commit": "x", "files": {}}}
    handled = sync._consume_trigger(None, state)
    assert handled is False            # scope=source does not replace the cycle
    assert synced == ["demo"]
    # the trigger file is consumed and the result is acked
    assert control.read_trigger() is None
    ack = control.read_ack()
    assert ack["command_id"] == trigger["command_id"] and ack["result"] == "ok"


def test_trigger_full_resets_the_state_entry(env, tmp_path, monkeypatch):
    monkeypatch.setattr(sync, "source_names", lambda: [])
    monkeypatch.setattr(sync, "sync_repo_index", lambda m, s, slug: None)
    state = {"owner/repo": {"commit": "old", "files": {"a.py": {}}}}
    control.issue_trigger(scope="source", source="owner/repo", full=True,
                          requested_by="admin")
    sync._consume_trigger(None, state)
    assert "owner/repo" not in state   # entry dropped -> everything re-embedded
    assert control.read_ack()["result"] == "ok"


def test_duplicate_trigger_never_runs_twice(env, tmp_path, monkeypatch):
    monkeypatch.setattr(sync, "source_names", lambda: [])
    runs = []
    monkeypatch.setattr(sync, "sync_repo_index", lambda m, s, slug: runs.append(slug))
    trigger = control.issue_trigger(scope="source", source="owner/repo",
                                    requested_by="admin")
    sync._consume_trigger(None, {})
    assert runs == ["owner/repo"]
    # the panel clicked again with the same command id: no second run
    (control.CONTROL_DIR / "trigger.json").write_text(
        json.dumps(trigger), encoding="utf-8")
    handled = sync._consume_trigger(None, {})
    assert handled is False
    assert runs == ["owner/repo"]      # unchanged


def test_trigger_unknown_source_acks_error(env, tmp_path, monkeypatch):
    monkeypatch.setattr(sync, "source_names", lambda: [])
    control.issue_trigger(scope="source", source="demo:missing", requested_by="admin")
    sync._consume_trigger(None, {})
    ack = control.read_ack()
    assert ack["result"] == "error" and "not found" in ack["message"]
    assert control.read_trigger() is None  # consumed either way


def test_trigger_all_scope_replaces_the_cycle(env, tmp_path, monkeypatch):
    monkeypatch.setattr(sync, "source_names", lambda: [])
    control.issue_trigger(scope="all", requested_by="admin")
    handled = sync._consume_trigger(None, {})
    assert handled is True              # the caller skips its own loop
    assert control.read_ack()["result"] == "ok"
    assert control.read_trigger() is None


# --- TB-55 follow-up: journal title/url + pause checked between files/documents ---
# (the ``env`` fixture above replaces sync_repo_index itself, so the tests below
#  build their own isolation and keep the real loop under test)

def test_doc_upsert_event_has_title_and_url(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path / "events")
    sync._journal_upsert("added", "git", "a.py", 3, title="a.py", url="http://x/a")
    sync._journal_upsert("added", "git", "long.py", 1, title="L" * 500)
    events = ev.read_events("indexing")
    assert len(events) == 2
    first, second = events
    assert first["type"] == "doc_upsert"
    assert first["op"] == "added"
    assert first["source"] == "git"
    assert first["path"] == "a.py"
    assert first["chunks"] == 3
    assert first["title"] == "a.py"
    assert first["url"] == "http://x/a"
    # the journal title is a display heading: capped so one long title
    # cannot bloat the file; a missing url stays null, never invented
    assert second["title"] == "L" * 300
    assert second["url"] is None


def test_source_upsert_uses_doc_title_and_url(tmp_path, monkeypatch):
    from rag.indexer.sources.base import Doc

    class FakeSource:
        name = "demo"
        slug = "host"

        def sync(self):
            pass

        def documents(self):
            yield Doc(id="d1", title="My title", url="https://x/1", text="hello")

    monkeypatch.setattr(control, "CONTROL_DIR", tmp_path / "control")
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path / "events")
    indexed: list = []
    monkeypatch.setattr(sync, "index_document",
                        lambda m, s, d: (indexed.append(d.id), ["x1"])[1])
    monkeypatch.setattr(sync, "delete_ids", lambda ids: None)
    monkeypatch.setattr(sync, "sweep_orphans", lambda *a, **k: None)
    monkeypatch.setattr(sync, "save_state", lambda state: None)

    sync.sync_source_index(None, {}, FakeSource())
    assert indexed == ["d1"]
    upserts = [e for e in ev.read_events("indexing") if e["type"] == "doc_upsert"]
    assert len(upserts) == 1
    assert upserts[0]["source"] == "demo"
    assert upserts[0]["path"] == "d1"
    assert upserts[0]["title"] == "My title"
    assert upserts[0]["url"] == "https://x/1"


def _repo_env(tmp_path, monkeypatch, on_index=None):
    """A fake repo dir plus the side-effect stubs for the sync_repo_index tests.

    ``on_index`` runs after each index_file call with the call number, so a
    test can flip the pause from inside the loop.
    """
    repo = tmp_path / "owner__repo"
    repo.mkdir()
    for name in ("a.py", "b.py", "c.py"):
        (repo / name).write_text("print(1)\n", encoding="utf-8")
    indexed: list = []

    def fake_index_file(*args, **kwargs):
        indexed.append(args[3])
        if on_index:
            on_index(len(indexed))
        return ["x1"]

    monkeypatch.setattr(sync, "REPOS_DIR", tmp_path)
    monkeypatch.setattr(sync, "git", lambda *a, **k: "a.py\nb.py\nc.py")
    monkeypatch.setattr(sync, "sync_repo", lambda slug: (None, "c0mm1t"))
    monkeypatch.setattr(sync, "index_file", fake_index_file)
    monkeypatch.setattr(sync, "delete_ids", lambda ids: None)
    monkeypatch.setattr(sync, "sweep_orphans", lambda *a, **k: None)
    monkeypatch.setattr(sync, "save_state", lambda state: None)
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path / "events")
    monkeypatch.setattr(control, "CONTROL_DIR", tmp_path / "control")
    return indexed


def test_repo_loop_stops_when_paused_before_first_file(tmp_path, monkeypatch):
    indexed = _repo_env(tmp_path, monkeypatch)
    control.set_paused(True, "test")
    state: dict = {}
    sync.sync_repo_index(None, state, "owner/repo")
    assert indexed == []                       # the loop stopped before the first file
    fr = state["owner/repo"]["freshness"]
    assert fr["last_attempt_result"] == "partial"
    assert "paused" in fr["last_attempt_error"]


def test_repo_loop_stops_between_files(tmp_path, monkeypatch):
    # the pause arrives from inside the loop: right after the first file
    indexed = _repo_env(tmp_path, monkeypatch,
                        on_index=lambda n: control.set_paused(True, "test"))
    state: dict = {}
    sync.sync_repo_index(None, state, "owner/repo")
    assert indexed == ["a.py"]                 # exactly one file was indexed
    assert "a.py" in state["owner/repo"]["files"]
    fr = state["owner/repo"]["freshness"]
    assert fr["last_attempt_result"] == "partial"
    assert fr["last_attempt_error"] == "paused mid-cycle"


def test_source_loop_stops_when_paused(tmp_path, monkeypatch):
    from rag.indexer.sources.base import Doc

    class FakeSource:
        name = "demo"
        slug = "host"

        def sync(self):
            pass

        def documents(self):
            yield Doc(id="d1", title="T1", url="https://x/1", text="one")
            yield Doc(id="d2", title="T2", url="https://x/2", text="two")

    monkeypatch.setattr(control, "CONTROL_DIR", tmp_path / "control")
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path / "events")
    indexed: list = []
    monkeypatch.setattr(sync, "index_document",
                        lambda m, s, d: (indexed.append(d.id), ["x1"])[1])
    touched: list = []
    monkeypatch.setattr(sync, "delete_ids", lambda ids: touched.append("delete"))
    monkeypatch.setattr(sync, "sweep_orphans", lambda *a, **k: touched.append("sweep"))
    monkeypatch.setattr(sync, "save_state", lambda state: None)

    control.set_paused(True, "test")
    state: dict = {}
    sync.sync_source_index(None, state, FakeSource())
    assert indexed == []                       # the walk stopped before the first doc
    fr = state["demo:host"]["freshness"]
    assert fr["last_attempt_result"] == "partial"
    assert "paused" in fr["last_attempt_error"]
    # a paused walk is not complete: no prune and no sweep happened this cycle
    assert touched == []


def test_trigger_ack_partial_when_paused(tmp_path, monkeypatch):
    monkeypatch.setattr(control, "CONTROL_DIR", tmp_path / "control")
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path / "events")
    monkeypatch.setattr(sync, "sync_repo_index",
                        lambda m, s, slug: control.set_paused(True, "mid"))
    control.issue_trigger(scope="source", source="owner/repo", requested_by="test")
    sync._consume_trigger(None, {})
    ack = control.read_ack()
    assert ack["result"] == "partial"
    assert "paused" in ack["message"]
    assert control.read_trigger() is None      # the command is consumed either way


# --- panel-managed sources (sources.json): skip + state survival + trigger ack ---------------

def _disable_sources(names):
    """Write sources.json and force the control reader to re-read it.

    Two fast writes can share one st_mtime in the container (coarse clock);
    the TTL cache would treat the file as unchanged without this pop."""
    control._write_json("sources.json", {"version": 1, "disabled": names})
    with control._config_cache_lock:
        control._config_cache.pop(str(control.CONTROL_DIR / "sources.json"), None)


class _NamedSource:
    """A minimal registry source: name + slug, no documents."""

    def __init__(self, name):
        self.name = name
        self.slug = "host"


def test_sync_external_skips_disabled_source(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(control, "CONTROL_DIR", tmp_path / "control")
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path / "events")
    synced = []
    monkeypatch.setattr(sync, "source_names", lambda: ["demo", "other"])
    monkeypatch.setattr(sync, "create_source",
                        lambda name, env: _NamedSource(name))
    monkeypatch.setattr(sync, "sync_source_index",
                        lambda m, s, src: synced.append(src.name))
    monkeypatch.setattr(sync, "save_state", lambda state: None)
    monkeypatch.setattr(sync, "sweep_orphans", lambda *a, **k: None)

    _disable_sources(["demo"])
    state = {"demo:host": {"commit": "x", "files": {}},
             "other:host": {"commit": "y", "files": {}}}
    sync.sync_external(None, state)

    assert synced == ["other"]                 # the disabled source did not run
    assert "demo:host" in state                # its state survived the sweep
    assert "other:host" in state
    assert "[sources] disabled: demo" in capsys.readouterr().out


def test_sync_external_env_removed_state_still_swept(tmp_path, monkeypatch):
    # the counterpart: without a panel disable the same state key IS swept
    # (the env-removed cleanup keeps its behaviour byte-for-byte)
    monkeypatch.setattr(control, "CONTROL_DIR", tmp_path / "control")
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path / "events")
    synced = []
    monkeypatch.setattr(sync, "source_names", lambda: ["demo", "other"])
    # demo has no credentials: create_source returns None (the env gate)
    monkeypatch.setattr(sync, "create_source",
                        lambda name, env: _NamedSource(name) if name == "other" else None)
    monkeypatch.setattr(sync, "sync_source_index",
                        lambda m, s, src: synced.append(src.name))
    monkeypatch.setattr(sync, "save_state", lambda state: None)
    swept = []
    monkeypatch.setattr(sync, "sweep_orphans",
                        lambda slug, expected, name, plan=None: swept.append(name))
    # no sources.json: nothing is disabled from the panel

    state = {"demo:host": {"commit": "x", "files": {}}}
    sync.sync_external(None, state)

    assert synced == ["other"]
    assert "demo:host" not in state            # the env-removed cleanup ran
    assert swept == ["demo"]


def test_trigger_source_scope_on_disabled_source_acks_error(env, tmp_path, monkeypatch):
    monkeypatch.setattr(sync, "source_names", lambda: ["demo"])
    monkeypatch.setattr(sync, "create_source",
                        lambda name, e: _NamedSource(name))
    synced = []
    monkeypatch.setattr(sync, "sync_source_index",
                        lambda m, s, src: synced.append(src.name))
    _disable_sources(["demo"])

    trigger = control.issue_trigger(scope="source", source="demo:host",
                                    requested_by="admin")
    state = {"demo:host": {"commit": "x", "files": {}}}
    handled = sync._consume_trigger(None, state)
    assert handled is False
    assert synced == []                        # the sync did not run
    assert "demo:host" in state                # the state entry survived
    ack = control.read_ack()
    assert ack["command_id"] == trigger["command_id"]
    assert ack["result"] == "error"
    assert "disabled" in ack["message"]
    assert control.read_trigger() is None      # consumed either way


def test_schedule_override_changes_effective_values(tmp_path, monkeypatch):
    """The poll loop re-resolves per iteration: control file > env > default."""
    monkeypatch.setattr(control, "CONTROL_DIR", tmp_path / "control")
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path / "events")
    from rag.indexer import main as indexer_main

    monkeypatch.setenv("RAG_SYNC_INTERVAL_SEC", "90")
    monkeypatch.delenv("RAG_SYNC_WINDOW", raising=False)
    monkeypatch.delenv("RAG_SYNC_ON_START", raising=False)
    monkeypatch.delenv("RAG_POLL_SECONDS", raising=False)

    # no file: the env applies
    eff = indexer_main._effective_schedule()
    assert eff == {"interval_sec": 90, "window": None, "sync_on_start": True}

    # the file overrides field by field
    control._write_json("schedule.json", {
        "version": 1, "interval_sec": 30, "window": "22:00-06:00",
        "updated_at": "2026-01-01T00:00:00Z", "updated_by": "admin"})
    with control._config_cache_lock:
        control._config_cache.pop(str(control.CONTROL_DIR / "schedule.json"), None)
    eff = indexer_main._effective_schedule()
    assert eff == {"interval_sec": 30, "window": "22:00-06:00",
                   "sync_on_start": True}

    # a broken field falls back to env for that field only
    control._write_json("schedule.json",
                        {"version": 1, "interval_sec": -5, "window": "09:00-17:00"})
    with control._config_cache_lock:
        control._config_cache.pop(str(control.CONTROL_DIR / "schedule.json"), None)
    eff = indexer_main._effective_schedule()
    assert eff["interval_sec"] == 90          # field dropped -> env
    assert eff["window"] == "09:00-17:00"     # valid field still applies

    # a broken file fails safe to env (the reader already warned once)
    (control.CONTROL_DIR / "schedule.json").write_text("{oops", encoding="utf-8")
    with control._config_cache_lock:
        control._config_cache.pop(str(control.CONTROL_DIR / "schedule.json"), None)
    eff = indexer_main._effective_schedule()
    assert eff == {"interval_sec": 90, "window": None, "sync_on_start": True}


# --- blue-green (phase 3): full-rebuild cycles, resume, rollback ----------------------
#
# The controller is the real rag.bluegreen one; only the Qdrant transport is
# faked (the per-file fake pattern of this repo). The state file, the
# state.prev.json backup and state.json live in an isolated repos dir, so the
# real state helpers (state_path/save_state) run against the tmp tree.

class FakeQdrant:
    """Minimal Qdrant stand-in: records wire calls, serves the alias routes.

    Covers exactly what the blue-green controller touches: GET /aliases, the
    POST /collections/aliases batch actions, collection existence/creation/
    deletion and the payload-index PUT. High-level helpers mirror the real
    ``rag.qdrant.Qdrant`` wire construction, so the tests assert the exact
    bodies the production code sends. No network anywhere.
    """

    def __init__(self, aliases=(), collections=(), vectors=None,
                 collection_vectors=None):
        self.calls: list[tuple[str, str, dict | None]] = []
        self.aliases = [dict(a) for a in aliases]
        self.collections = list(collections)
        self.vectors = (vectors if vectors is not None
                        else {"size": 4, "distance": "Cosine"})
        self.collection_vectors = collection_vectors or {}

    def request(self, path, method="GET", body=None):
        self.calls.append((method, path, body))
        if method == "GET" and path == "/aliases":
            # the real server shape (observed on Qdrant 1.16)
            return {"result": {"aliases": [dict(a) for a in self.aliases]}}
        if method == "POST" and path == "/collections/aliases":
            for action in (body or {}).get("actions", []):
                if "create_alias" in action:
                    spec = action["create_alias"]
                    self.aliases.append({"alias_name": spec["alias_name"],
                                         "collection_name": spec["collection_name"]})
                elif "delete_alias" in action:
                    name = action["delete_alias"]["alias_name"]
                    self.aliases = [a for a in self.aliases
                                    if a["alias_name"] != name]
                else:
                    raise AssertionError(f"unknown alias action: {action}")
            return {"result": True}
        if path.startswith("/collections/"):
            name = path[len("/collections/"):]
            if name.endswith("/index") and method == "PUT":
                return {"result": True}
            if "/" not in name:
                if method == "GET":
                    if name in self.collections:
                        vectors = self.collection_vectors.get(name, self.vectors)
                        return {"result": {"config": {"params": {
                            "vectors": vectors}}}}
                    raise QdrantError("GET", path, 404,
                                      f"Collection {name} does not exist!")
                if method == "PUT":
                    self.collections.append(name)
                    return {"result": True}
                if method == "DELETE":
                    self.collections.remove(name)
                    return {"result": True}
        raise AssertionError(f"unexpected call: {method} {path}")

    # high-level helpers with the real wire construction (mirror rag.qdrant)
    def list_aliases(self):
        result = self.request("/aliases", "GET").get("result")
        if isinstance(result, dict):
            result = result.get("aliases")
        return result or []

    def resolve_alias(self, alias):
        for entry in self.list_aliases():
            if entry.get("alias_name") == alias:
                return entry.get("collection_name")
        return None

    def collection_exists(self, collection):
        try:
            self.request(f"/collections/{collection}", "GET")
            return True
        except QdrantError as e:
            if e.code == 404:
                return False
            raise

    def create_alias(self, collection, alias):
        return self.request("/collections/aliases", "POST",
                            {"actions": [{"create_alias": {
                                "collection_name": collection,
                                "alias_name": alias}}]})

    def delete_collection(self, collection):
        return self.request(f"/collections/{collection}", "DELETE")

    def switch_aliases(self, actions):
        return self.request("/collections/aliases", "POST", {"actions": actions})

    def alias_batches(self):
        """The bodies of every POST /collections/aliases batch sent."""
        return [body for m, p, body in self.calls
                if m == "POST" and p == "/collections/aliases"]


@pytest.fixture
def bg_env(tmp_path, monkeypatch):
    """Blue-green bed: the flag on, isolated dirs, fake client, recording stubs.

    ``RAG_REPOS_DIR`` (read per call by ``bluegreen.default_path``) and the
    ``state`` module's ``REPOS_DIR`` (read at import by ``state_path``) are
    pointed at the SAME tmp tree, so the state file, the rollback backup and
    the blue-green state all live next to each other as in production.
    """
    from rag import bluegreen, config
    from rag.indexer import state as state_mod
    from rag.indexer import store as indexer_store

    repos = tmp_path / "repos"
    repos.mkdir()
    monkeypatch.setenv("RAG_REPOS_DIR", str(repos))
    monkeypatch.setattr(state_mod, "REPOS_DIR", repos)
    monkeypatch.setattr(config, "BLUEGREEN_ENABLED", True)
    monkeypatch.setattr(control, "CONTROL_DIR", tmp_path / "control")
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path / "events")
    client = FakeQdrant()
    monkeypatch.setattr(indexer_store, "CLIENT", client)
    calls = {"repo": [], "external": 0}
    monkeypatch.setattr(sync, "RAG_REPOS", ["owner/repo"])
    monkeypatch.setattr(
        sync, "sync_repo_index",
        lambda plan, state, slug: calls["repo"].append(slug))
    monkeypatch.setattr(
        sync, "sync_external",
        lambda m, s: calls.__setitem__("external", calls["external"] + 1))
    # save_state stays REAL: the restore assertions must see the actual files
    return SimpleNamespace(client=client, repos=repos, calls=calls,
                           bg_path=repos / "bluegreen.json",
                           state_file=repos / "state.json",
                           prev_file=repos / "state.prev.json")


def _bg_plan(collection="code", dim=4):
    """A ModelPlan stand-in: _consume_trigger only reads ``entries``."""
    entry = {"name": "default", "model": "m", "dim": dim, "default": True,
             "collection": collection}
    return SimpleNamespace(entries=[entry])


def _write_bg_state(path, **kwargs):
    from rag.bluegreen import BgState
    BgState(**kwargs).save(path)


def test_issue_trigger_action_field_and_validation(tmp_path, monkeypatch):
    """The additive ``action`` field: default, validation, audit passthrough."""
    monkeypatch.setattr(control, "CONTROL_DIR", tmp_path / "control")
    data = control.issue_trigger(requested_by="admin")
    assert data["action"] == "sync"                 # additive default
    assert control.read_trigger()["action"] == "sync"
    with pytest.raises(ValueError, match="action"):
        control.issue_trigger(requested_by="admin", action="bogus")
    data = control.issue_trigger(scope="all", action="bg_rollback",
                                 requested_by="admin")
    assert data["action"] == "bg_rollback"
    records = control.read_audit()
    assert records[0]["params"]["action"] == "sync"
    assert records[-1]["params"]["action"] == "bg_rollback"


def test_trigger_full_bg_cycle_builds_and_commits(bg_env, monkeypatch):
    """full+BG: begin -> redirect -> sync -> ONE atomic commit batch."""
    from rag.bluegreen import BgState

    _write_bg_state(bg_env.bg_path, version=1, phase="idle",
                    active={"code": "code__v1"}, previous={},
                    versions=["code__v1"])
    bg_env.state_file.write_text(json.dumps({"owner/repo": {"commit": "old"}}))
    bg_env.client.aliases = [{"alias_name": "code",
                              "collection_name": "code__v1"}]
    bg_env.client.collections = ["code__v1"]
    seen = []
    monkeypatch.setattr(
        sync, "sync_repo_index",
        lambda plan, state, slug: seen.append(plan.entries[0]["collection"]))
    control.issue_trigger(scope="all", full=True, requested_by="admin")

    plan = _bg_plan()
    assert sync._consume_trigger(plan, {"owner/repo": {"commit": "old"}}) is True
    ack = control.read_ack()
    assert ack["result"] == "ok"
    assert "blue-green cycle v2 committed" in ack["message"]
    # the sync ran against the physical build collection ...
    assert seen == ["code__v2"]
    # ... and the plan was restored in finally (the aliases route again)
    assert plan.entries[0]["collection"] == "code"
    # ONE atomic batch: delete then create, per the wire contract
    batches = bg_env.client.alias_batches()
    assert len(batches) == 1
    assert batches[0]["actions"] == [
        {"delete_alias": {"alias_name": "code"}},
        {"create_alias": {"collection_name": "code__v2", "alias_name": "code"}}]
    # the state moved on; the pre-build backup survived next to state.json
    st = BgState.load(bg_env.bg_path)
    assert st.phase == "idle" and st.version == 2
    assert st.active == {"code": "code__v2"}
    assert st.previous == {"code": "code__v1"}
    assert json.loads(bg_env.prev_file.read_text()) == {"owner/repo": {"commit": "old"}}
    assert "code__v2" in bg_env.client.collections
    assert control.read_trigger() is None


def test_trigger_full_bg_resume_keeps_partial_state(bg_env):
    """phase=building + matching plan: resume, no new backup, no state clear."""
    from rag.bluegreen import BgState

    _write_bg_state(bg_env.bg_path, version=1, phase="building",
                    active={"code": "code__v1"}, previous={},
                    building={"code": "code__v2"}, versions=["code__v1"])
    partial = {"owner/repo": {"commit": "c1", "files": {"a.py": {"hash": "h"}}}}
    bg_env.state_file.write_text(json.dumps(partial))
    bg_env.prev_file.write_text(json.dumps({"SENTINEL": True}))
    bg_env.client.aliases = [{"alias_name": "code",
                              "collection_name": "code__v1"}]
    bg_env.client.collections = ["code__v1", "code__v2"]
    control.issue_trigger(scope="all", full=True, requested_by="admin")

    plan = _bg_plan()
    state = dict(partial)   # the process kept the partial state in memory
    assert sync._consume_trigger(plan, state) is True
    ack = control.read_ack()
    assert ack["result"] == "ok" and "committed" in ack["message"]
    # no new backup and no clear: the partial state IS the resume point
    assert json.loads(bg_env.prev_file.read_text()) == {"SENTINEL": True}
    assert "owner/repo" in state
    # the resumed cycle recreated nothing (begin_cycle was not re-run)
    assert not [p for m, p, _ in bg_env.client.calls
                if m == "PUT" and not p.endswith("/index")]
    st = BgState.load(bg_env.bg_path)
    assert st.version == 2 and st.active == {"code": "code__v2"}
    assert plan.entries[0]["collection"] == "code"


def test_trigger_full_bg_failure_drops_builds_and_restores(bg_env, monkeypatch):
    """mid-sync exception: fail_cycle + state.prev restore + ack error."""
    from rag.bluegreen import BgState

    _write_bg_state(bg_env.bg_path, version=1, phase="idle",
                    active={"code": "code__v1"}, previous={},
                    versions=["code__v1"])
    old_state = {"owner/repo": {"commit": "old", "files": {"a.py": {}}}}
    bg_env.state_file.write_text(json.dumps(old_state))
    bg_env.client.aliases = [{"alias_name": "code",
                              "collection_name": "code__v1"}]
    bg_env.client.collections = ["code__v1"]

    def boom(plan, state, slug):
        raise RuntimeError("boom")

    monkeypatch.setattr(sync, "sync_repo_index", boom)
    control.issue_trigger(scope="all", full=True, requested_by="admin")
    plan = _bg_plan()
    state = dict(old_state)

    assert sync._consume_trigger(plan, state) is False
    ack = control.read_ack()
    assert ack["result"] == "error" and "boom" in ack["message"]
    # the build collection is gone and the aliases were never touched
    assert "code__v2" not in bg_env.client.collections
    assert bg_env.client.alias_batches() == []
    st = BgState.load(bg_env.bg_path)
    assert st.phase == "failed" and st.building is None
    # the pre-build state is back: on disk AND in the live dict
    assert json.loads(bg_env.state_file.read_text()) == old_state
    assert state == old_state
    # the plan was restored in finally even though the sync raised
    assert plan.entries[0]["collection"] == "code"
    assert control.read_trigger() is None


def test_trigger_bg_rollback_switches_aliases_and_restores_state(bg_env):
    """action=bg_rollback: one batch back + state.prev restore, no sync."""
    from rag.bluegreen import BgState

    _write_bg_state(bg_env.bg_path, version=2, phase="idle",
                    active={"code": "code__v2"},
                    previous={"code": "code__v1"},
                    versions=["code__v1", "code__v2"])
    bg_env.prev_file.write_text(json.dumps({"old": True}))
    bg_env.state_file.write_text(json.dumps({"new": True}))
    bg_env.client.aliases = [{"alias_name": "code",
                              "collection_name": "code__v2"}]
    bg_env.client.collections = ["code__v1", "code__v2"]
    control.issue_trigger(scope="all", action="bg_rollback", requested_by="admin")

    state = {"new": True}
    assert sync._consume_trigger(_bg_plan(), state) is True
    ack = control.read_ack()
    assert ack["result"] == "ok" and "rollback" in ack["message"]
    # ONE atomic batch back to the previous committed version
    batches = bg_env.client.alias_batches()
    assert len(batches) == 1
    assert batches[0]["actions"] == [
        {"delete_alias": {"alias_name": "code"}},
        {"create_alias": {"collection_name": "code__v1", "alias_name": "code"}}]
    st = BgState.load(bg_env.bg_path)
    assert st.active == {"code": "code__v1"}
    assert st.previous == {"code": "code__v2"}
    # the state was restored from the backup: file AND the live dict
    assert json.loads(bg_env.state_file.read_text()) == {"old": True}
    assert state == {"old": True}
    # the backup itself is kept (the next cycle overwrites it)
    assert bg_env.prev_file.exists()
    # no sync ran for the rollback command
    assert bg_env.calls["repo"] == [] and bg_env.calls["external"] == 0
    assert control.read_trigger() is None


def test_trigger_bg_rollback_dim_mismatch_acks_error_without_restore(bg_env):
    """A stale previous target refuses the switch and keeps both states."""
    from rag.bluegreen import BgState

    _write_bg_state(bg_env.bg_path, version=2, phase="idle",
                    active={"code": "code__v2"},
                    previous={"code": "code__v1"},
                    versions=["code__v1", "code__v2"])
    original_bg = bg_env.bg_path.read_text()
    bg_env.prev_file.write_text(json.dumps({"old": True}))
    bg_env.state_file.write_text(json.dumps({"new": True}))
    bg_env.client.aliases = [{"alias_name": "code",
                              "collection_name": "code__v2"}]
    bg_env.client.collections = ["code__v1", "code__v2"]
    bg_env.client.collection_vectors["code__v1"] = {
        "size": 8, "distance": "Cosine"}
    control.issue_trigger(scope="all", action="bg_rollback", requested_by="admin")

    state = {"new": True}
    assert sync._consume_trigger(_bg_plan(dim=4), state) is True
    ack = control.read_ack()
    assert ack["result"] == "error"
    assert "vector size 8" in ack["message"]
    assert "full rebuild" in ack["message"] and "full: true" in ack["message"]
    assert bg_env.client.alias_batches() == []
    assert bg_env.state_file.read_text() == json.dumps({"new": True})
    assert state == {"new": True}
    assert json.loads(bg_env.prev_file.read_text()) == {"old": True}
    assert bg_env.bg_path.read_text() == original_bg
    st = BgState.load(bg_env.bg_path)
    assert st.active == {"code": "code__v2"}
    assert st.previous == {"code": "code__v1"}
    assert bg_env.calls["repo"] == [] and bg_env.calls["external"] == 0
    assert control.read_trigger() is None


def test_trigger_bg_rollback_without_state_acks_error(bg_env):
    """No blue-green state at all: ack error, nothing touched, no sync."""
    control.issue_trigger(scope="all", action="bg_rollback", requested_by="admin")
    assert sync._consume_trigger(_bg_plan(), {}) is True
    ack = control.read_ack()
    assert ack["result"] == "error"
    assert "no rollback available" in ack["message"]
    assert bg_env.client.calls == []
    assert bg_env.calls["repo"] == []


def test_trigger_bg_rollback_missing_backup_acks_error(bg_env):
    """previous recorded but no state.prev.json: ack error, aliases untouched."""
    _write_bg_state(bg_env.bg_path, version=2, phase="idle",
                    active={"code": "code__v2"},
                    previous={"code": "code__v1"})
    control.issue_trigger(scope="all", action="bg_rollback", requested_by="admin")
    sync._consume_trigger(_bg_plan(), {})
    ack = control.read_ack()
    assert ack["result"] == "error"
    assert "no rollback available" in ack["message"]
    assert "backup" in ack["message"]
    assert bg_env.client.alias_batches() == []


def test_trigger_full_without_bluegreen_is_legacy(bg_env, monkeypatch):
    """BG off: the historical full-rebuild path, byte-for-byte (regression)."""
    from rag import config

    monkeypatch.setattr(config, "BLUEGREEN_ENABLED", False)
    bg_env.state_file.write_text(json.dumps({"owner/repo": {"commit": "old"}}))
    control.issue_trigger(scope="all", full=True, requested_by="admin")

    state = {"owner/repo": {"commit": "old"}}
    assert sync._consume_trigger(_bg_plan(), state) is True
    assert state == {}                        # cleared, rebuilt from scratch
    assert json.loads(bg_env.state_file.read_text()) == {}
    assert not bg_env.bg_path.exists()        # no blue-green state written
    assert not bg_env.prev_file.exists()      # no backup taken
    assert control.read_ack()["result"] == "ok"
    assert bg_env.calls["repo"] == ["owner/repo"]   # the normal loop ran