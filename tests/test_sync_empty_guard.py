"""Empty-cycle guard for protected sources (RAG-72).

A tracker selection that comes back EMPTY while the state still holds records
means a scope/token/API anomaly — not "the source emptied". The cycle must
keep every indexed point and every state record, mark itself partial and log
loudly (the stage's RAG-* coverage was lost exactly this way: a TB-only scope
pruned the rest without a trace).

Unprotected sources keep the historical "emptied -> cleaned" contract
(see test_last_copy_vanished_leaves_clean_state in test_dedup.py).
"""
import pytest

import rag.events as ev
from rag import control
from rag.indexer import sync
from rag.indexer.sources.base import Doc


class FakeSource:
    name = "demo"
    slug = "host"
    empty_cycle_protected = False

    def __init__(self, docs):
        self._docs = docs

    def sync(self):
        pass

    def documents(self):
        yield from self._docs


class ProtectedSource(FakeSource):
    empty_cycle_protected = True


@pytest.fixture
def env(tmp_path, monkeypatch):
    """Same stubbed side effects as the source tests in test_dedup.py."""
    calls: dict = {"indexed": [], "deleted": [], "swept": 0}
    monkeypatch.setattr(control, "CONTROL_DIR", tmp_path / "control")
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path / "events")

    def fake_index_document(plan, src, doc):
        calls["indexed"].append(doc.id)
        return [f"{src.name}:{doc.id}:id"]

    monkeypatch.setattr(sync, "index_document", fake_index_document)
    monkeypatch.setattr(sync, "delete_ids",
                        lambda ids: calls["deleted"].append(list(ids)))
    monkeypatch.setattr(sync, "sweep_orphans",
                        lambda *a, **k: calls.__setitem__("swept", calls["swept"] + 1))
    monkeypatch.setattr(sync, "save_state", lambda state: None)
    return calls


def _doc(i):
    return Doc(id=f"D{i}", title=f"T{i}", url=f"u{i}", text=f"text {i}\n")


def test_protected_empty_cycle_keeps_coverage(env):
    state: dict = {}
    sync.sync_source_index(None, state, ProtectedSource([_doc(1), _doc(2)]))
    assert env["indexed"] == ["D1", "D2"]
    swept_after_first = env["swept"]

    # an anomalous empty selection over a non-empty state
    sync.sync_source_index(None, state, ProtectedSource([]))

    # nothing re-indexed, nothing deleted, no sweep issued...
    assert env["indexed"] == ["D1", "D2"]
    assert env["deleted"] == []
    assert env["swept"] == swept_after_first
    # ...and every state record survives untouched
    st = state["demo:host"]
    assert set(st["files"]) == {"D1", "D2"}
    assert st["files"]["D1"]["ids"] == ["demo:D1:id"]
    # the attempt is marked partial with the anomaly as its reason
    fr = st["freshness"]
    assert fr["last_attempt_result"] == "partial"
    assert "anomaly" in (fr["last_attempt_error"] or "")


def test_unprotected_empty_cycle_still_cleans(env):
    # the historical contract stays byte-for-byte for ordinary sources
    state: dict = {}
    sync.sync_source_index(None, state, FakeSource([_doc(1)]))
    sync.sync_source_index(None, state, FakeSource([]))
    assert state["demo:host"]["files"] == {}
    assert env["deleted"] == [["demo:D1:id"]]


def test_protected_empty_first_cycle_is_ok(env):
    # nothing indexed yet: an empty selection is not an anomaly
    state: dict = {}
    sync.sync_source_index(None, state, ProtectedSource([]))
    assert env["deleted"] == []
    assert state["demo:host"]["freshness"]["last_attempt_result"] == "ok"
