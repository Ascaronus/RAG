"""Cycle duration on the terminal run_progress event (metrics section 9).

The sync loops journal their progress through ``_journal_progress``; the
TERMINAL event of a source (the write after the source's last document)
carries the wall time of the sync phase as ``duration_ms``. Mid-cycle batch
and pause events keep the historical shape without the field, and a cycle
that crashed with an exception never reaches the terminal write, so it
carries no duration (a missing measurement is never reported as zero).

The integration tests drive the real ``sync_repo_index``/``sync_source_index``
loops with stubbed side effects (same pattern as the dedup integration
tests), so the journal events are the ones production would write.
"""
import time

import pytest

import rag.events as ev
from rag import control
from rag.indexer import sync
from rag.indexer.sources.base import Doc


@pytest.fixture
def repo_env(tmp_path, monkeypatch):
    """Isolated dirs, stubbed side effects and a fake repo made of real files."""
    calls: dict = {"indexed": []}
    monkeypatch.setattr(control, "CONTROL_DIR", tmp_path / "control")
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path / "events")
    monkeypatch.setattr(sync, "REPOS_DIR", tmp_path)
    monkeypatch.setattr(sync, "sync_repo", lambda slug: (None, "c0mm1t"))
    monkeypatch.setattr(sync, "delete_ids", lambda ids: None)
    monkeypatch.setattr(sync, "sweep_orphans", lambda *a, **k: None)
    monkeypatch.setattr(sync, "save_state", lambda state: None)

    def fake_index_file(plan, slug, commit, rel, repo_dir, branch="", commit_ts=0):
        time.sleep(0.01)  # stand-in for the embedding work: keeps the phase > 0
        calls["indexed"].append((slug, rel))
        return [f"{slug}:{rel}:id"]

    monkeypatch.setattr(sync, "index_file", fake_index_file)

    def make_repo(slug: str, files: dict):
        repo_dir = tmp_path / slug.replace("/", "__")
        repo_dir.mkdir(exist_ok=True)
        for rel, content in files.items():
            (repo_dir / rel).write_text(content, encoding="utf-8")
        monkeypatch.setattr(sync, "git", lambda *a, **k: "\n".join(files))

    calls["make_repo"] = make_repo
    return calls


def _progress_events() -> list[dict]:
    return [e for e in ev.read_events("indexing")
            if e.get("type") == "run_progress"]


def test_terminal_repo_progress_carries_duration_ms(repo_env):
    env = repo_env
    env["make_repo"]("owner/aaa", {"a.py": "print(1)\n"})
    sync.sync_repo_index(None, {}, "owner/aaa")
    events = _progress_events()
    assert len(events) == 1  # single file: no batch boundary mid-cycle
    last = events[-1]
    assert isinstance(last["duration_ms"], int)
    assert last["duration_ms"] > 0


class FakeSource:
    name = "demo"
    slug = "host"

    def __init__(self, docs):
        self._docs = docs

    def sync(self):
        pass

    def documents(self):
        yield from self._docs


def test_terminal_source_progress_carries_duration_ms(tmp_path, monkeypatch):
    monkeypatch.setattr(control, "CONTROL_DIR", tmp_path / "control")
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path / "events")
    def fake_index_document(plan, src, doc):
        time.sleep(0.01)  # stand-in for the embedding work: keeps the phase > 0
        return [f"{src.name}:{doc.id}:id"]

    monkeypatch.setattr(sync, "index_document", fake_index_document)
    monkeypatch.setattr(sync, "delete_ids", lambda ids: None)
    monkeypatch.setattr(sync, "sweep_orphans", lambda *a, **k: None)
    monkeypatch.setattr(sync, "save_state", lambda state: None)
    sync.sync_source_index(
        None, {}, FakeSource([Doc(id="d1", title="T", url="u", text="x\n")]))
    events = _progress_events()
    assert len(events) == 1
    assert isinstance(events[-1]["duration_ms"], int)
    assert events[-1]["duration_ms"] > 0


def test_crashed_cycle_writes_no_duration(tmp_path, monkeypatch):
    """A cycle that crashes before the terminal journal write carries no
    duration: the terminal run_progress event simply never happens."""
    monkeypatch.setattr(control, "CONTROL_DIR", tmp_path / "control")
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path / "events")
    monkeypatch.setattr(sync, "REPOS_DIR", tmp_path)
    monkeypatch.setattr(sync, "sync_repo", lambda slug: (None, "c0mm1t"))
    monkeypatch.setattr(sync, "delete_ids", lambda ids: None)
    monkeypatch.setattr(sync, "save_state", lambda state: None)

    def boom(*a, **k):
        raise RuntimeError("qdrant down")

    monkeypatch.setattr(sync, "sweep_orphans", boom)  # after the file loop, before the terminal write

    def fake_index_file(plan, slug, commit, rel, repo_dir, branch="", commit_ts=0):
        return [f"{slug}:{rel}:id"]

    monkeypatch.setattr(sync, "index_file", fake_index_file)
    repo_dir = tmp_path / "owner__aaa"
    repo_dir.mkdir(exist_ok=True)
    (repo_dir / "a.py").write_text("print(1)\n", encoding="utf-8")
    monkeypatch.setattr(sync, "git", lambda *a, **k: "a.py")

    with pytest.raises(RuntimeError):
        sync.sync_repo_index(None, {}, "owner/aaa")
    # no terminal progress event -> no duration anywhere in the journal
    assert _progress_events() == []


def test_journal_progress_omits_duration_when_absent(tmp_path, monkeypatch):
    """Mid-cycle batch/pause events keep the historical shape: the field is
    only present when the terminal call passes it."""
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path / "events")
    sync._journal_progress("owner/repo", 1, 1, 0, 0, 0, 1)
    sync._journal_progress("owner/repo", 2, 2, 0, 0, 0, 2, duration_ms=42)
    events = _progress_events()
    assert "duration_ms" not in events[0]
    assert events[1]["duration_ms"] == 42
