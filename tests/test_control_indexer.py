"""Indexer side of the control plane (TB-55): pause skips cycles, triggers run once."""
import json

import pytest

import rag.events as ev
from rag import control
from rag.indexer import sync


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