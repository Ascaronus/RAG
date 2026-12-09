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

    def fake_repo(model, state, slug):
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