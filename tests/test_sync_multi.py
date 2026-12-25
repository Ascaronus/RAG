"""Multi-instance external sources in sync_external (RAG-12 contract).

A factory may return a LIST of sources (one per configured instance); the
historical single-source and None gates keep working byte-for-byte. Instances
carrying the optional ``is_due()`` schedule hook are skipped when their
interval has not elapsed, and their state entries survive the pop sweep.
"""
import pytest

from rag import control
from rag.indexer import sync


class FakeSource:
    """Minimal stand-in for a registered source."""

    def __init__(self, name: str, slug: str, due: bool = True):
        self.name = name
        self.slug = slug
        self._due = due

    def is_due(self) -> bool:
        return self._due


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Isolated control dir + no-op side effects for sync_external."""
    monkeypatch.setattr(control, "CONTROL_DIR", tmp_path / "control")
    monkeypatch.setattr(sync, "RAG_REPOS", [])
    synced: list[str] = []
    swept: list[tuple[str, set]] = []
    saved: list[dict] = []
    monkeypatch.setattr(sync, "sync_source_index",
                        lambda plan, state, src: synced.append(f"{src.name}:{src.slug}"))
    monkeypatch.setattr(sync, "sweep_orphans",
                        lambda slug, expected, name=None, plan=None: swept.append((name or slug, set(expected))))
    monkeypatch.setattr(sync, "save_state", lambda state: saved.append(dict(state)))
    monkeypatch.setattr(sync, "_distrib_claim", lambda key: True)
    return {"synced": synced, "swept": swept, "saved": saved}


def _run(monkeypatch, names, created, state):
    monkeypatch.setattr(sync, "source_names", lambda: names)
    monkeypatch.setattr(sync, "create_source", lambda name, e: created)
    sync.sync_external(None, state)


def test_list_factory_syncs_every_instance(env, monkeypatch):
    sources = [FakeSource("rest-api", "alpha"), FakeSource("rest-api", "beta")]
    _run(monkeypatch, ["rest-api"], sources, {})
    assert env["synced"] == ["rest-api:alpha", "rest-api:beta"]


def test_single_source_factory_regression(env, monkeypatch):
    _run(monkeypatch, ["demo"], FakeSource("demo", "host"), {})
    assert env["synced"] == ["demo:host"]


def test_none_and_empty_factory_gates(env, monkeypatch):
    _run(monkeypatch, ["demo"], None, {})
    _run(monkeypatch, ["demo"], [], {})
    assert env["synced"] == []


def test_tuple_factory_result_is_accepted(env, monkeypatch):
    sources = (FakeSource("rest-api", "a"), FakeSource("rest-api", "b"))
    _run(monkeypatch, ["rest-api"], sources, {})
    assert env["synced"] == ["rest-api:a", "rest-api:b"]


def test_not_due_instance_skipped_and_state_survives(env, monkeypatch):
    sources = [FakeSource("rest-api", "due", due=True),
               FakeSource("rest-api", "later", due=False)]
    state = {"rest-api:later": {"commit": "", "files": {"old": {"ids": ["x"]}},
                                "failed": {}, "stats": {}}}
    _run(monkeypatch, ["rest-api"], sources, state)
    assert env["synced"] == ["rest-api:due"]
    # the not-due instance was neither synced nor swept: its state entry and
    # its indexed points survive the pop sweep (an empty sweep would be
    # issued as sweep_orphans(slug, set(), name) — it must not happen)
    assert "rest-api:later" in state
    assert ("rest-api", set()) not in env["swept"]


def test_removed_instance_is_swept_by_the_existing_policy(env, monkeypatch):
    # the factory no longer returns "beta": its state entry is dropped and its
    # points are cleaned (the documented gate behaviour, unchanged by RAG-12)
    sources = [FakeSource("rest-api", "alpha")]
    state = {"rest-api:alpha": {"commit": "", "files": {}, "failed": {}, "stats": {}},
             "rest-api:beta": {"commit": "", "files": {"old": {"ids": ["x"]}},
                               "failed": {}, "stats": {}}}
    _run(monkeypatch, ["rest-api"], sources, state)
    assert env["synced"] == ["rest-api:alpha"]
    assert "rest-api:beta" not in state
    assert ("rest-api", set()) in env["swept"]


def test_paused_mid_cycle_stops_before_the_next_instance(env, monkeypatch):
    sources = [FakeSource("rest-api", "a"), FakeSource("rest-api", "b")]
    calls = {"n": 0}

    def fake_sync(plan, state, src):
        env["synced"].append(f"{src.name}:{src.slug}")
        calls["n"] += 1
        if calls["n"] == 1:
            control.set_paused(True, "test")

    monkeypatch.setattr(sync, "sync_source_index", fake_sync)
    try:
        _run(monkeypatch, ["rest-api"], sources, {})
    finally:
        control.set_paused(False, "test")
    assert env["synced"] == ["rest-api:a"]
