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
from rag.chunking import CHUNKER_VERSION
from rag.indexer import sync
from rag.indexer.dedup import (content_fingerprint, find_live_original,
                               find_original, live_fingerprints, normalized_text)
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


def test_live_fingerprints_and_find_live_original():
    """RAG-7 validity checks: only records that still hold points are
    originals — a duplicate (ids == []) never counts as one."""
    csum = content_fingerprint("shared\n")
    state = {
        "owner/repo": {"files": {
            "a.py": {"csum": csum, "ids": ["1"]},                             # live original
            "b.py": {"csum": csum, "ids": [], "duplicate_of": "owner/repo/a.py"},  # duplicate
        }},
        "demo:host": {"files": {
            "d1": {"csum": csum, "ids": []},  # no points: not an original either
        }},
    }
    assert live_fingerprints(state) == {csum}
    # the duplicate's record is not an original for itself, but the live one is
    assert find_live_original(state, "owner/repo", "b.py", csum) == "owner/repo/a.py"
    # a record holding no points is never a live original
    no_points = {"owner/repo": {"files": {"b.py": {"csum": csum, "ids": []}}}}
    assert live_fingerprints(no_points) == set()
    assert find_live_original(no_points, "owner/repo", "b.py", csum) is None
    # an empty fingerprint never matches; junk is tolerated
    assert find_live_original(state, "k", "p", "") is None
    assert live_fingerprints({"broken": 42, "also": {"files": None}}) == set()
    assert find_live_original({"broken": 42}, "k", "p", "x") is None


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

    def fake_index_file(plan, slug, commit, rel, repo_dir, branch="", commit_ts=0):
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

    def fake_index_document(plan, src, doc):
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
            "a.py": {"hash": "h", "chunker": CHUNKER_VERSION, "chunks": 1, "ids": ["g1"],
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
        "demo:host": {"files": {"d1": {"hash": "old-hash", "chunker": CHUNKER_VERSION,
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
        "chunker": CHUNKER_VERSION, "chunks": 1, "ids": ["s1"],
    }}}}
    src = FakeSource([Doc(id="d1", title="T", url="u", text=text)])
    sync.sync_source_index(None, state, src)
    assert source_env["indexed"] == []
    assert "duplicate_of" not in state["demo:host"]["files"]["d1"]
    assert "csum" not in state["demo:host"]["files"]["d1"]


# --- RAG-7 scenario 1: duplicates whose original is gone (promotion) ----------
#
# A duplicate record is only trustworthy while its original still holds the
# content. When the original is deleted (git: stale_files; source: vanished) or
# its text changed, the copy must be PROMOTED in the same successful cycle:
# indexed under its own metadata (hash/chunker/chunks/ids/csum, no
# duplicate_of) instead of disappearing from the search with a dangling link.
# Chunk ids are content-addressed, so the original's points must leave the
# index BEFORE the promoted copy writes the identical ids.


def _dangling_record(raw: bytes, original_ref: str) -> dict:
    """A duplicate record as the OLD (buggy) version would have left it: the
    original is already gone from the state, the copy still points at it.
    ``raw`` are the exact bytes the document carries (git: the file on disk —
    on Windows write_text may store CRLF; source: doc.text encoded)."""
    return {
        "hash": hashlib.sha256(raw).hexdigest(),
        "chunker": CHUNKER_VERSION,
        "chunks": 0, "ids": [],
        "csum": content_fingerprint(raw.decode("utf-8", errors="ignore")),
        "duplicate_of": original_ref,
    }


# --- git path -------------------------------------------------------------------------

def test_scenario_original_deleted_promotes_duplicate_git(repo_env, monkeypatch, tmp_path):
    """Exact replication of the RAG-7 scenario (cycles 1-3) on the git path."""
    env = repo_env
    text = "print('the characteristic phrase')\n"
    indexed_docs: list[tuple[str, str, str]] = []

    def fake_index_file(plan, slug, commit, rel, repo_dir, branch="", commit_ts=0):
        indexed_docs.append((slug, rel, (repo_dir / rel).read_text(encoding="utf-8")))
        return [f"{slug}:{rel}:id"]

    monkeypatch.setattr(sync, "index_file", fake_index_file)

    env["make_repo"]("owner/aaa", {"a.py": text, "b.py": text})
    state: dict = {}
    sync.sync_repo_index(None, state, "owner/aaa")
    # cycle 1: A received its points, B is duplicate_of A
    assert indexed_docs == [("owner/aaa", "a.py", text)]
    assert state["owner/aaa"]["files"]["b.py"]["duplicate_of"] == "owner/aaa/a.py"
    assert state["owner/aaa"]["files"]["a.py"]["csum"] == content_fingerprint(text)
    assert state["owner/aaa"]["stats"]["documents"] == 2
    assert state["owner/aaa"]["stats"]["chunks"] == 1

    # cycle 2: A was deleted from the repo, only B remains
    env["make_repo"]("owner/aaa", {"b.py": text})
    sync.sync_repo_index(None, state, "owner/aaa")
    # B was promoted in this same successful cycle: indexed with its OWN text
    assert indexed_docs == [("owner/aaa", "a.py", text), ("owner/aaa", "b.py", text)]
    rec = state["owner/aaa"]["files"]["b.py"]
    assert "duplicate_of" not in rec
    assert rec["chunks"] == 1
    assert rec["ids"] == ["owner/aaa:b.py:id"]
    assert rec["csum"] == content_fingerprint(text)
    # the state hash covers the exact file bytes (CRLF on Windows included)
    assert rec["hash"] == hashlib.sha256(
        (tmp_path / "owner__aaa" / "b.py").read_bytes()).hexdigest()
    assert rec["chunker"] == CHUNKER_VERSION
    assert "a.py" not in state["owner/aaa"]["files"]
    assert state["owner/aaa"]["stats"]["documents"] == 1
    assert state["owner/aaa"]["stats"]["chunks"] == 1
    assert state["owner/aaa"]["freshness"]["last_attempt_result"] == "ok"
    # the deleted original's points left the index
    assert env["deleted"] == [["owner/aaa:a.py:id"]]

    # cycle 3: repeat with the same state — stable, B is not re-indexed
    sync.sync_repo_index(None, state, "owner/aaa")
    assert indexed_docs == [("owner/aaa", "a.py", text), ("owner/aaa", "b.py", text)]
    assert "duplicate_of" not in state["owner/aaa"]["files"]["b.py"]


def test_promotion_deletes_original_ids_before_writing_copy_git(repo_env, monkeypatch):
    """Content-addressed ids: A and B share the same point ids. The original's
    points must be deleted BEFORE the promoted copy writes them — the reverse
    order would erase the fresh points with the delete of the identical ids."""
    env = repo_env
    text = "print('shared')\n"
    shared_id = "content-addressed:id"
    order: list = []

    def fake_index_file(plan, slug, commit, rel, repo_dir, branch="", commit_ts=0):
        order.append(("index", rel))
        return [shared_id]

    def fake_delete(ids):
        order.append(("delete", tuple(ids)))

    monkeypatch.setattr(sync, "index_file", fake_index_file)
    monkeypatch.setattr(sync, "delete_ids", fake_delete)

    env["make_repo"]("owner/aaa", {"a.py": text, "b.py": text})
    state: dict = {}
    sync.sync_repo_index(None, state, "owner/aaa")
    # cycle 1: a.py holds the shared id, b.py is the duplicate (no points)
    assert state["owner/aaa"]["files"]["a.py"]["ids"] == [shared_id]
    assert state["owner/aaa"]["files"]["b.py"]["duplicate_of"] == "owner/aaa/a.py"
    order.clear()

    # cycle 2: a.py is deleted -> its shared id leaves the index FIRST, then b.py
    # is promoted and writes the SAME id again
    env["make_repo"]("owner/aaa", {"b.py": text})
    sync.sync_repo_index(None, state, "owner/aaa")
    assert order == [("delete", (shared_id,)), ("index", "b.py")]
    assert state["owner/aaa"]["files"]["b.py"]["ids"] == [shared_id]


def test_promotion_after_original_text_changed_deletes_old_ids_first(repo_env, monkeypatch):
    """The original's text changed: its OLD points (the ones the duplicate's
    content would produce) are dropped during the reindex — the promoted copy
    must be written AFTER that delete, never before it."""
    env = repo_env
    shared = "print('shared')\n"
    order: list = []

    def fake_index_file(plan, slug, commit, rel, repo_dir, branch="", commit_ts=0):
        # content-addressed: the id follows the FILE CONTENT, not the path
        content = (repo_dir / rel).read_text(encoding="utf-8")
        order.append(("index", rel))
        return ["id-of-shared" if content == shared else "id-of-new"]

    def fake_delete(ids):
        order.append(("delete", tuple(ids)))

    monkeypatch.setattr(sync, "index_file", fake_index_file)
    monkeypatch.setattr(sync, "delete_ids", fake_delete)

    env["make_repo"]("owner/aaa", {"a.py": shared, "b.py": shared})
    state: dict = {}
    sync.sync_repo_index(None, state, "owner/aaa")
    assert state["owner/aaa"]["files"]["a.py"]["ids"] == ["id-of-shared"]
    assert state["owner/aaa"]["files"]["b.py"]["duplicate_of"] == "owner/aaa/a.py"
    order.clear()

    # cycle 2: a.py gets a new text; b.py stays on the OLD text (unchanged)
    env["make_repo"]("owner/aaa", {"a.py": "print('new')\n", "b.py": shared})
    sync.sync_repo_index(None, state, "owner/aaa")
    # a.py is reindexed first (its dropped id-of-shared is deleted), THEN b.py
    # is promoted and writes id-of-shared again
    assert order == [("index", "a.py"), ("delete", ("id-of-shared",)), ("index", "b.py")]
    files = state["owner/aaa"]["files"]
    assert files["a.py"]["ids"] == ["id-of-new"]
    assert "duplicate_of" not in files["b.py"]
    assert files["b.py"]["ids"] == ["id-of-shared"]
    assert files["b.py"]["csum"] == content_fingerprint(shared)


def test_three_copies_original_deleted_promotes_one_rebinds_others_git(repo_env):
    """A is the original, B and C are duplicates. A is deleted: the first copy
    in the deterministic order (sorted paths) becomes the new original, the
    rest re-bind to it — no dangling reference, no cycle, no self-reference."""
    env = repo_env
    text = "print('shared')\n"
    env["make_repo"]("owner/aaa", {"a.py": text, "b.py": text, "c.py": text})
    state: dict = {}
    sync.sync_repo_index(None, state, "owner/aaa")
    assert env["indexed"] == [("owner/aaa", "a.py")]
    assert state["owner/aaa"]["files"]["b.py"]["duplicate_of"] == "owner/aaa/a.py"
    assert state["owner/aaa"]["files"]["c.py"]["duplicate_of"] == "owner/aaa/a.py"

    # a.py is deleted -> b.py is promoted, c.py re-binds to the new original
    env["make_repo"]("owner/aaa", {"b.py": text, "c.py": text})
    sync.sync_repo_index(None, state, "owner/aaa")
    assert env["indexed"] == [("owner/aaa", "a.py"), ("owner/aaa", "b.py")]
    files = state["owner/aaa"]["files"]
    assert "a.py" not in files
    assert "duplicate_of" not in files["b.py"]
    assert files["b.py"]["chunks"] == 1
    assert files["c.py"]["duplicate_of"] == "owner/aaa/b.py"
    assert files["c.py"]["ids"] == [] and files["c.py"]["chunks"] == 0

    # the re-bound state is stable: the next cycle changes nothing
    sync.sync_repo_index(None, state, "owner/aaa")
    assert env["indexed"] == [("owner/aaa", "a.py"), ("owner/aaa", "b.py")]
    assert state["owner/aaa"]["files"]["c.py"]["duplicate_of"] == "owner/aaa/b.py"


def test_original_returns_after_promotion_becomes_duplicate_again_git(repo_env):
    """The promoted copy is a full original: when the old original file comes
    back with the same text, it is marked as the duplicate of the promoted one
    (no cycle, no reindex of the shared content)."""
    env = repo_env
    text = "print('shared')\n"
    env["make_repo"]("owner/aaa", {"a.py": text, "b.py": text})
    state: dict = {}
    sync.sync_repo_index(None, state, "owner/aaa")
    # a.py is deleted -> b.py is promoted
    env["make_repo"]("owner/aaa", {"b.py": text})
    sync.sync_repo_index(None, state, "owner/aaa")
    assert "duplicate_of" not in state["owner/aaa"]["files"]["b.py"]
    # a.py is restored with the same text -> duplicate of b.py, NOT re-indexed
    env["make_repo"]("owner/aaa", {"a.py": text, "b.py": text})
    sync.sync_repo_index(None, state, "owner/aaa")
    assert env["indexed"] == [("owner/aaa", "a.py"), ("owner/aaa", "b.py")]
    assert state["owner/aaa"]["files"]["a.py"]["duplicate_of"] == "owner/aaa/b.py"


def test_dangling_reference_repaired_without_source_changes_git(repo_env, tmp_path):
    """Restart repair: state.json was written by the OLD version — the original
    is already gone, the duplicate still carries duplicate_of. The repo itself
    is unchanged (same commit, same hashes): only the repair gate can stop the
    early exit and promote the copy without a manual full reindex."""
    env = repo_env
    text = "print('x')\n"
    env["make_repo"]("owner/aaa", {"b.py": text})
    state: dict = {"owner/aaa": {
        "commit": "c0mm1t",
        "files": {"b.py": _dangling_record(
            (tmp_path / "owner__aaa" / "b.py").read_bytes(), "owner/aaa/a.py")},
        "failed": {}, "stats": {},
    }}
    sync.sync_repo_index(None, state, "owner/aaa")
    assert env["indexed"] == [("owner/aaa", "b.py")]
    rec = state["owner/aaa"]["files"]["b.py"]
    assert "duplicate_of" not in rec
    assert rec["ids"] == ["owner/aaa:b.py:id"]
    assert rec["chunks"] == 1
    assert state["owner/aaa"]["freshness"]["last_attempt_result"] == "ok"


def test_last_copy_deleted_leaves_no_dangling_git(repo_env):
    """Deleting the LAST copy cleans everything: all records leave the state,
    no dangling reference survives (the duplicate held no points of its own)."""
    env = repo_env
    text = "print('shared')\n"
    env["make_repo"]("owner/aaa", {"a.py": text, "b.py": text})
    state: dict = {}
    sync.sync_repo_index(None, state, "owner/aaa")
    # both copies are deleted
    env["make_repo"]("owner/aaa", {})
    sync.sync_repo_index(None, state, "owner/aaa")
    assert state["owner/aaa"]["files"] == {}
    assert env["deleted"] == [["owner/aaa:a.py:id"]]  # b.py held no points
    assert env["indexed"] == [("owner/aaa", "a.py")]


def test_promotion_uses_own_repo_routing_git(repo_env, monkeypatch, tmp_path):
    """The same text in two repos (isolated kb): when the original's repo lost
    the file, the copy in the OTHER repo is promoted with its own slug — the
    write path receives the promoted document's key, never the original's."""
    env = repo_env
    text = "print('same')\n"
    trees: dict[str, dict[str, str]] = {}

    def write_tree(slug: str, files: dict):
        trees[slug] = files
        repo_dir = tmp_path / slug.replace("/", "__")
        repo_dir.mkdir(exist_ok=True)
        for rel, content in files.items():
            (repo_dir / rel).write_text(content, encoding="utf-8")

    def fake_git(repo_dir, *args, **kwargs):
        slug = repo_dir.name.replace("__", "/")
        return "\n".join(trees.get(slug, {}))

    monkeypatch.setattr(sync, "git", fake_git)
    write_tree("owner/aaa", {"a.py": text})
    write_tree("owner/bbb", {"b.py": text})
    state: dict = {}
    sync.sync_repo_index(None, state, "owner/aaa")
    sync.sync_repo_index(None, state, "owner/bbb")
    assert env["indexed"] == [("owner/aaa", "a.py")]
    assert state["owner/bbb"]["files"]["b.py"]["duplicate_of"] == "owner/aaa/a.py"

    # owner/aaa lost a.py: its record and points are gone
    write_tree("owner/aaa", {})
    sync.sync_repo_index(None, state, "owner/aaa")
    assert "a.py" not in state["owner/aaa"]["files"]

    # owner/bbb's cycle sees the dangling reference and promotes b.py under
    # owner/bbb's routing: index_file receives slug="owner/bbb"
    sync.sync_repo_index(None, state, "owner/bbb")
    assert env["indexed"] == [("owner/aaa", "a.py"), ("owner/bbb", "b.py")]
    assert "duplicate_of" not in state["owner/bbb"]["files"]["b.py"]


def test_dedup_disabled_leaves_dangling_records_untouched_git(repo_env, monkeypatch, tmp_path):
    """DEDUP_ENABLED=0: the repair/promotion logic must not run at all — the
    cycle exits early as before and a leftover duplicate record is not touched
    (byte-for-byte historical behaviour)."""
    monkeypatch.setattr(sync, "DEDUP_ENABLED", False)
    env = repo_env
    text = "print('x')\n"
    env["make_repo"]("owner/aaa", {"b.py": text})
    state: dict = {"owner/aaa": {
        "commit": "c0mm1t",
        "files": {"b.py": _dangling_record(
            (tmp_path / "owner__aaa" / "b.py").read_bytes(), "owner/aaa/a.py")},
        "failed": {}, "stats": {},
    }}
    sync.sync_repo_index(None, state, "owner/aaa")
    assert env["indexed"] == []  # early exit, exactly as before the fix
    rec = state["owner/aaa"]["files"]["b.py"]
    assert rec["duplicate_of"] == "owner/aaa/a.py"
    assert rec["ids"] == []


def test_git_sync_failure_does_not_promote_or_clean(repo_env, monkeypatch, tmp_path):
    """An interrupted cycle (git failed): no premature cleanup, no promotion —
    the dangling record waits for a healthy cycle (RAG-7 acceptance)."""
    env = repo_env
    text = "print('x')\n"
    env["make_repo"]("owner/aaa", {"b.py": text})
    state: dict = {"owner/aaa": {
        "commit": "c0mm1t",
        "files": {"b.py": _dangling_record(
            (tmp_path / "owner__aaa" / "b.py").read_bytes(), "owner/aaa/a.py")},
        "failed": {}, "stats": {},
    }}

    def broken_sync(slug):
        raise RuntimeError("git is down")

    monkeypatch.setattr(sync, "sync_repo", broken_sync)
    sync.sync_repo_index(None, state, "owner/aaa")
    assert env["indexed"] == []
    assert env["deleted"] == []
    assert state["owner/aaa"]["files"]["b.py"]["duplicate_of"] == "owner/aaa/a.py"
    assert state["owner/aaa"]["freshness"]["last_attempt_result"] == "error"


# --- external-source path ----------------------------------------------------------------

def test_scenario_original_vanished_promotes_duplicate_source(source_env, monkeypatch):
    """Exact replication of the RAG-7 scenario (cycles 1-3) via sync_source_index."""
    env = source_env
    text = "the characteristic phrase of document B\n"
    indexed_docs: list[tuple[str, str]] = []

    def fake_index_document(plan, src, doc):
        indexed_docs.append((doc.id, doc.text))
        return [f"{src.name}:{doc.id}:id"]

    monkeypatch.setattr(sync, "index_document", fake_index_document)

    state: dict = {}
    sync.sync_source_index(None, state, FakeSource([
        Doc(id="A", title="TA", url="ua", text=text),
        Doc(id="B", title="TB", url="ub", text=text)]))
    # cycle 1: A is the original, B is a duplicate of A
    assert indexed_docs == [("A", text)]
    assert state["demo:host"]["files"]["B"]["duplicate_of"] == "demo:host/A"
    assert state["demo:host"]["stats"]["documents"] == 2
    assert state["demo:host"]["stats"]["chunks"] == 1

    # cycle 2: A vanished from the source, only B is left
    sync.sync_source_index(None, state, FakeSource([
        Doc(id="B", title="TB", url="ub", text=text)]))
    # B was re-indexed with its OWN text and metadata in the same cycle
    assert indexed_docs == [("A", text), ("B", text)]
    rec = state["demo:host"]["files"]["B"]
    assert "duplicate_of" not in rec
    assert rec["chunks"] == 1
    assert rec["ids"] == ["demo:B:id"]
    assert rec["csum"] == content_fingerprint(text)
    assert rec["hash"] == hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()
    assert "A" not in state["demo:host"]["files"]
    assert state["demo:host"]["stats"]["documents"] == 1
    assert state["demo:host"]["stats"]["chunks"] == 1
    assert state["demo:host"]["freshness"]["last_attempt_result"] == "ok"

    # cycle 3: repeat with the same state — stable, nothing is re-indexed
    sync.sync_source_index(None, state, FakeSource([
        Doc(id="B", title="TB", url="ub", text=text)]))
    assert indexed_docs == [("A", text), ("B", text)]
    assert "duplicate_of" not in state["demo:host"]["files"]["B"]


def test_promotion_deletes_vanished_original_before_writing_copy_source(source_env, monkeypatch):
    """Content-addressed ids on the source path: A vanished — its points are
    deleted FIRST, then the promoted copy B writes the SAME id again."""
    env = source_env
    text = "shared text\n"
    order: list = []

    def fake_index_document(plan, src, doc):
        order.append(("index", doc.id))
        return ["id-of-shared"]

    def fake_delete(ids):
        order.append(("delete", tuple(ids)))

    monkeypatch.setattr(sync, "index_document", fake_index_document)
    monkeypatch.setattr(sync, "delete_ids", fake_delete)

    state: dict = {}
    sync.sync_source_index(None, state, FakeSource([
        Doc(id="A", title="TA", url="ua", text=text),
        Doc(id="B", title="TB", url="ub", text=text)]))
    assert state["demo:host"]["files"]["A"]["ids"] == ["id-of-shared"]
    assert state["demo:host"]["files"]["B"]["duplicate_of"] == "demo:host/A"
    order.clear()

    # cycle 2: A vanished -> delete before write, never the reverse
    sync.sync_source_index(None, state, FakeSource([
        Doc(id="B", title="TB", url="ub", text=text)]))
    assert order == [("delete", ("id-of-shared",)), ("index", "B")]
    assert state["demo:host"]["files"]["B"]["ids"] == ["id-of-shared"]


def test_original_text_changed_promotes_duplicate_source(source_env):
    """A is still in the stream but its text changed: the unchanged duplicate B
    must be promoted in this same cycle (A no longer holds B's content)."""
    env = source_env
    shared = "the shared text\n"
    state: dict = {}
    sync.sync_source_index(None, state, FakeSource([
        Doc(id="A", title="TA", url="ua", text=shared),
        Doc(id="B", title="TB", url="ub", text=shared)]))
    assert env["indexed"] == ["A"]
    assert state["demo:host"]["files"]["B"]["duplicate_of"] == "demo:host/A"

    sync.sync_source_index(None, state, FakeSource([
        Doc(id="A", title="TA", url="ua", text="A has new text\n"),
        Doc(id="B", title="TB", url="ub", text=shared)]))
    assert env["indexed"] == ["A", "A", "B"]
    rec = state["demo:host"]["files"]["B"]
    assert "duplicate_of" not in rec
    assert rec["csum"] == content_fingerprint(shared)
    assert state["demo:host"]["files"]["A"]["csum"] == content_fingerprint("A has new text\n")


def test_three_copies_source_original_vanished(source_env):
    """A vanished, B and C remain: the first copy in the deterministic order
    (sorted doc ids) becomes the original, C re-binds to it."""
    env = source_env
    text = "the same text three times\n"
    state: dict = {}
    sync.sync_source_index(None, state, FakeSource([
        Doc(id="A", title="TA", url="ua", text=text),
        Doc(id="B", title="TB", url="ub", text=text),
        Doc(id="C", title="TC", url="uc", text=text)]))
    assert env["indexed"] == ["A"]
    assert state["demo:host"]["files"]["B"]["duplicate_of"] == "demo:host/A"
    assert state["demo:host"]["files"]["C"]["duplicate_of"] == "demo:host/A"

    sync.sync_source_index(None, state, FakeSource([
        Doc(id="B", title="TB", url="ub", text=text),
        Doc(id="C", title="TC", url="uc", text=text)]))
    assert env["indexed"] == ["A", "B"]
    files = state["demo:host"]["files"]
    assert "A" not in files
    assert "duplicate_of" not in files["B"]
    assert files["B"]["chunks"] == 1
    assert files["C"]["duplicate_of"] == "demo:host/B"
    assert files["C"]["ids"] == []


def test_last_copy_vanished_leaves_clean_state(source_env):
    """The whole source emptied: every record leaves the state, the index is
    clean, no dangling reference survives."""
    env = source_env
    text = "shared\n"
    state: dict = {}
    sync.sync_source_index(None, state, FakeSource([
        Doc(id="A", title="TA", url="ua", text=text),
        Doc(id="B", title="TB", url="ub", text=text)]))
    assert env["indexed"] == ["A"]
    sync.sync_source_index(None, state, FakeSource([]))
    assert state["demo:host"]["files"] == {}
    assert env["deleted"] == [["demo:A:id"]]
    assert env["indexed"] == ["A"]


def test_dangling_repair_restart_source(source_env):
    """Restart repair on the source path: the state was written by the OLD
    version (the original is already gone) and the stream is unchanged — the
    unchanged-skip would hide the duplicate forever without the promotion pass."""
    env = source_env
    text = "stable text\n"
    state: dict = {"demo:host": {
        "commit": "",
        "files": {"B": _dangling_record(text.encode("utf-8", errors="ignore"), "demo:host/A")},
        "failed": {}, "stats": {},
    }}
    src = FakeSource([Doc(id="B", title="TB", url="ub", text=text)])
    sync.sync_source_index(None, state, src)
    assert env["indexed"] == ["B"]
    rec = state["demo:host"]["files"]["B"]
    assert "duplicate_of" not in rec
    assert rec["ids"] == ["demo:B:id"]
    assert rec["chunks"] == 1
    assert state["demo:host"]["freshness"]["last_attempt_result"] == "ok"


def test_failed_promotion_keeps_record_and_retries_next_cycle(source_env, monkeypatch):
    """A failed promotion does not lose the record: the cycle is partial, the
    dangling reference survives and the NEXT healthy cycle retries it."""
    env = source_env
    text = "shared\n"
    state: dict = {"demo:host": {
        "commit": "",
        "files": {"B": _dangling_record(text.encode("utf-8", errors="ignore"), "demo:host/A")},
        "failed": {}, "stats": {},
    }}
    src = FakeSource([Doc(id="B", title="TB", url="ub", text=text)])

    def broken_index(plan, src_, doc):
        raise RuntimeError("embed is down")

    monkeypatch.setattr(sync, "index_document", broken_index)
    sync.sync_source_index(None, state, src)
    # the cycle is partial; the record keeps its dangling reference for retry
    assert state["demo:host"]["freshness"]["last_attempt_result"] == "partial"
    assert state["demo:host"]["files"]["B"]["duplicate_of"] == "demo:host/A"
    assert state["demo:host"]["failed"]["B"]["count"] == 1

    # the next healthy cycle promotes B (the dangling check re-selects it)
    monkeypatch.setattr(sync, "index_document",
                        lambda plan, src_, doc: (env["indexed"].append(doc.id),
                                                 [f"{src_.name}:{doc.id}:id"])[1])
    sync.sync_source_index(None, state, src)
    assert env["indexed"] == ["B"]
    rec = state["demo:host"]["files"]["B"]
    assert "duplicate_of" not in rec
    assert rec["ids"] == ["demo:B:id"]
    assert "B" not in state["demo:host"]["failed"]
    assert state["demo:host"]["freshness"]["last_attempt_result"] == "ok"


def test_interrupted_walk_does_not_promote_or_clean_source(source_env):
    """An interrupted walk (exception in documents()): no prune, no sweep and
    no promotion — the premature-cleanup guarantee holds even with a dangling
    duplicate record in the state."""
    env = source_env
    text = "shared\n"
    state: dict = {"demo:host": {
        "commit": "",
        "files": {
            "A": {"hash": "hA", "chunker": CHUNKER_VERSION, "chunks": 1,
                  "ids": ["sA"], "csum": content_fingerprint(text)},
            "B": _dangling_record(text.encode("utf-8", errors="ignore"), "demo:host/A"),
        },
        "failed": {}, "stats": {},
    }}

    class BrokenSource(FakeSource):
        def documents(self):
            yield Doc(id="B", title="TB", url="ub", text=text)
            raise RuntimeError("stream broke")

    sync.sync_source_index(None, state, BrokenSource([]))
    assert env["indexed"] == []
    assert env["deleted"] == []
    files = state["demo:host"]["files"]
    assert files["A"]["ids"] == ["sA"]  # the original's points are intact
    assert files["B"]["duplicate_of"] == "demo:host/A"  # the record is untouched
    assert state["demo:host"]["freshness"]["last_attempt_result"] == "partial"


def test_dedup_disabled_no_promotion_source(source_env, monkeypatch):
    """DEDUP_ENABLED=0: the unchanged-skip and the vanished cleanup behave as
    before; the promotion pass does not run and a leftover duplicate record is
    not touched (byte-for-byte historical behaviour)."""
    monkeypatch.setattr(sync, "DEDUP_ENABLED", False)
    env = source_env
    text = "shared\n"
    state: dict = {"demo:host": {
        "commit": "",
        "files": {"B": _dangling_record(text.encode("utf-8", errors="ignore"), "demo:host/A")},
        "failed": {}, "stats": {},
    }}
    src = FakeSource([Doc(id="B", title="TB", url="ub", text=text)])
    sync.sync_source_index(None, state, src)
    assert env["indexed"] == []  # B was unchanged-skipped, as before the fix
    rec = state["demo:host"]["files"]["B"]
    assert rec["duplicate_of"] == "demo:host/A"
    assert rec["ids"] == []
