"""Content deduplication (plan item 35): fingerprint, original lookup, sync integration.

The integration tests drive the real ``sync_repo_index``/``sync_source_index``
loops with stubbed side effects (indexing, qdrant deletes, state saving) and
real files under ``tmp_path``, so the state.json records and the journal events
are the ones production would write.
"""
import hashlib

import pytest

import rag.events as ev
from rag import control
from rag.indexer import sync
from rag.indexer.dedup import content_fingerprint, find_original, normalized_text
from rag.indexer.sources.base import Doc


# --- pure helpers -------------------------------------------------------------------

def test_normalized_text_strips_and_collapses_whitespace():
    assert normalized_text("  hello   world \n\n ") == "hello world"
    assert normalized_text("a\tb\nc") == "a b c"
    assert normalized_text("") == ""
    assert normalized_text("   ") == ""


def test_content_fingerprint_ignores_whitespace_only_differences():
    a = content_fingerprint("  def f():\n    return 1  ")
    b = content_fingerprint("def f(): return 1")
    assert a == b  # a whitespace-only difference is the same document
    assert content_fingerprint("def f(): return 2") != a


def test_find_original_excludes_self_and_tolerates_junk():
    state = {"owner/repo": {"files": {"a.py": {"csum": "x", "ids": ["1"]}}}}
    # the document's own entry is not its own duplicate
    assert find_original(state, "owner/repo", "a.py", "x") is None
    # a different path under the same fingerprint
    assert find_original(state, "owner/repo", "b.py", "x") == "owner/repo/a.py"
    # a different source key
    assert find_original(state, "youtrack:host", "ISSUE-1", "x") == "owner/repo/a.py"
    # unknown fingerprint, malformed entries: no crash, no false positive
    assert find_original(state, "other/repo", "z.py", "y") is None
    assert find_original({"broken": 42, "also": {"files": None}}, "k", "p", "x") is None


# --- git path -------------------------------------------------------------------------

@pytest.fixture
def repo_env(tmp_path, monkeypatch):
    """Isolated dirs, stubbed side effects and a fake repo made of real files."""
    calls: dict = {"indexed": [], "deleted": []}
    monkeypatch.setattr(control, "CONTROL_DIR", tmp_path / "control")
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path / "events")
    monkeypatch.setattr(sync, "REPOS_DIR", tmp_path)
    monkeypatch.setattr(sync, "sync_repo", lambda slug: (None, "c0mm1t"))
    monkeypatch.setattr(sync, "delete_ids", lambda ids: calls["deleted"].append(list(ids)))
    monkeypatch.setattr(sync, "sweep_orphans", lambda *a, **k: None)
    monkeypatch.setattr(sync, "save_state", lambda state: None)

    def fake_index_file(model, slug, commit, rel, repo_dir, branch="", commit_ts=0):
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


def test_identical_file_in_another_repo_is_a_duplicate(repo_env):
    env = repo_env
    env["make_repo"]("owner/aaa", {"a.py": "print('same')\n"})
    state: dict = {}
    sync.sync_repo_index(None, state, "owner/aaa")
    assert env["indexed"] == [("owner/aaa", "a.py")]

    # the very same content in a different repository: a legal duplicate case
    env["make_repo"]("owner/bbb", {"b.py": "print('same')\n"})
    sync.sync_repo_index(None, state, "owner/bbb")
    assert env["indexed"] == [("owner/aaa", "a.py")]  # b.py was NOT embedded

    rec = state["owner/bbb"]["files"]["b.py"]
    assert rec["duplicate_of"] == "owner/aaa/a.py"
    assert rec["chunks"] == 0 and rec["ids"] == []
    # the original carries the fingerprint the next documents are checked against
    assert state["owner/aaa"]["files"]["a.py"]["csum"] == content_fingerprint("print('same')\n")
    assert state["owner/bbb"]["stats"]["duplicates"] == 1

    dups = [e for e in ev.read_events("indexing") if e["type"] == "doc_duplicate"]
    assert len(dups) == 1
    assert dups[0]["source"] == "git"
    assert dups[0]["path"] == "b.py"
    assert dups[0]["duplicate_of"] == "owner/aaa/a.py"


def test_identical_files_in_one_repo_are_duplicates(repo_env):
    env = repo_env
    env["make_repo"]("owner/aaa", {"a.py": "shared\n", "b.py": "shared\n"})
    state: dict = {}
    sync.sync_repo_index(None, state, "owner/aaa")
    # ls-files order: a.py is indexed first and becomes the original
    assert env["indexed"] == [("owner/aaa", "a.py")]
    assert state["owner/aaa"]["files"]["b.py"]["duplicate_of"] == "owner/aaa/a.py"


def test_whitespace_only_difference_is_a_duplicate(repo_env):
    env = repo_env
    env["make_repo"]("owner/aaa", {"a.py": "print('x')\n"})
    state: dict = {}
    sync.sync_repo_index(None, state, "owner/aaa")
    env["make_repo"]("owner/bbb", {"b.py": "  print('x')\n\n"})
    sync.sync_repo_index(None, state, "owner/bbb")
    assert env["indexed"] == [("owner/aaa", "a.py")]
    assert state["owner/bbb"]["files"]["b.py"]["duplicate_of"] == "owner/aaa/a.py"


def test_different_content_is_not_a_duplicate(repo_env):
    env = repo_env
    env["make_repo"]("owner/aaa", {"a.py": "print(1)\n"})
    state: dict = {}
    sync.sync_repo_index(None, state, "owner/aaa")
    env["make_repo"]("owner/bbb", {"b.py": "print(2)\n"})
    sync.sync_repo_index(None, state, "owner/bbb")
    assert env["indexed"] == [("owner/aaa", "a.py"), ("owner/bbb", "b.py")]
    assert "duplicate_of" not in state["owner/bbb"]["files"]["b.py"]


def test_changed_content_is_reindexed_not_deduplicated(repo_env):
    env = repo_env
    env["make_repo"]("owner/aaa", {"a.py": "print(1)\n"})
    state: dict = {}
    sync.sync_repo_index(None, state, "owner/aaa")
    # the same file moves to a new version (different sha256): an update, not a
    # duplicate — nothing else carries this content
    env["make_repo"]("owner/aaa", {"a.py": "print(2)\n"})
    sync.sync_repo_index(None, state, "owner/aaa")
    assert env["indexed"] == [("owner/aaa", "a.py"), ("owner/aaa", "a.py")]
    rec = state["owner/aaa"]["files"]["a.py"]
    assert "duplicate_of" not in rec
    assert rec["csum"] == content_fingerprint("print(2)\n")


def test_dedup_can_be_disabled(repo_env, monkeypatch):
    monkeypatch.setattr(sync, "DEDUP_ENABLED", False)
    env = repo_env
    env["make_repo"]("owner/aaa", {"a.py": "shared\n", "b.py": "shared\n"})
    state: dict = {}
    sync.sync_repo_index(None, state, "owner/aaa")
    assert env["indexed"] == [("owner/aaa", "a.py"), ("owner/aaa", "b.py")]
    # no fingerprint work at all while the check is off
    assert "csum" not in state["owner/aaa"]["files"]["a.py"]


# --- external-source path ---------------------------------------------------------------

class FakeSource:
    name = "demo"
    slug = "host"

    def __init__(self, docs):
        self._docs = docs

    def sync(self):
        pass

    def documents(self):
        yield from self._docs


@pytest.fixture
def source_env(tmp_path, monkeypatch):
    calls: dict = {"indexed": [], "deleted": []}
    monkeypatch.setattr(control, "CONTROL_DIR", tmp_path / "control")
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path / "events")

    def fake_index_document(model, src, doc):
        calls["indexed"].append(doc.id)
        return [f"{src.name}:{doc.id}:id"]

    monkeypatch.setattr(sync, "index_document", fake_index_document)
    monkeypatch.setattr(sync, "delete_ids", lambda ids: calls["deleted"].append(list(ids)))
    monkeypatch.setattr(sync, "sweep_orphans", lambda *a, **k: None)
    monkeypatch.setattr(sync, "save_state", lambda state: None)
    return calls


def test_source_document_matching_a_git_file_is_a_duplicate(source_env):
    text = "the same content everywhere\n"
    state = {
        "owner/repo": {"commit": "c", "files": {
            "a.py": {"hash": "h", "chunker": "3-scrub", "chunks": 1, "ids": ["g1"],
                     "csum": content_fingerprint(text)},
        }},
    }
    # whitespace-padded text: the normalized form matches the git file
    src = FakeSource([Doc(id="d1", title="T", url="u", text="  " + text + "  ")])
    sync.sync_source_index(None, state, src)
    assert source_env["indexed"] == []  # not embedded
    rec = state["demo:host"]["files"]["d1"]
    assert rec["duplicate_of"] == "owner/repo/a.py"
    assert rec["chunks"] == 0 and rec["ids"] == []
    dups = [e for e in ev.read_events("indexing") if e["type"] == "doc_duplicate"]
    assert len(dups) == 1
    assert dups[0]["source"] == "demo" and dups[0]["path"] == "d1"
    assert dups[0]["duplicate_of"] == "owner/repo/a.py"


def test_previously_indexed_document_becoming_a_duplicate_drops_its_points(source_env):
    text = "shared text\n"
    state = {
        "owner/repo": {"files": {"a.py": {"csum": content_fingerprint(text), "ids": ["g1"]}}},
        # d1 was indexed before with different content; now it carries text that
        # duplicates the git file -> its old points must leave the index
        "demo:host": {"files": {"d1": {"hash": "old-hash", "chunker": "3-scrub",
                                       "chunks": 2, "ids": ["s1", "s2"]}}},
    }
    src = FakeSource([Doc(id="d1", title="T", url="u", text=text)])
    sync.sync_source_index(None, state, src)
    assert source_env["indexed"] == []
    assert source_env["deleted"] == [["s1", "s2"]]
    rec = state["demo:host"]["files"]["d1"]
    assert rec["duplicate_of"] == "owner/repo/a.py"
    assert rec["ids"] == []


def test_unique_source_documents_are_indexed_with_csum(source_env):
    state: dict = {}
    src = FakeSource([Doc(id="d1", title="T", url="u", text="unique one\n"),
                      Doc(id="d2", title="T2", url="u2", text="unique two\n")])
    sync.sync_source_index(None, state, src)
    assert source_env["indexed"] == ["d1", "d2"]
    assert state["demo:host"]["files"]["d1"]["csum"] == content_fingerprint("unique one\n")
    assert state["demo:host"]["stats"]["duplicates"] == 0


def test_unchanged_documents_are_not_rescored(source_env):
    # the dedup runs only at (re)indexing time: an unchanged document keeps its
    # old record without a fingerprint and is skipped before any dedup work
    text = "stable text\n"
    state = {"demo:host": {"files": {"d1": {
        "hash": hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest(),
        "chunker": "3-scrub", "chunks": 1, "ids": ["s1"],
    }}}}
    src = FakeSource([Doc(id="d1", title="T", url="u", text=text)])
    sync.sync_source_index(None, state, src)
    assert source_env["indexed"] == []
    assert "duplicate_of" not in state["demo:host"]["files"]["d1"]
    assert "csum" not in state["demo:host"]["files"]["d1"]
