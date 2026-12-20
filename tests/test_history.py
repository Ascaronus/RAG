"""History indexing (TB-63): the indexer-side contract tests.

The feature is opt-in (``RAG_HISTORY_ENABLED``, default off). These tests
drive ``rag.indexer.history.sync_repo_history`` against an in-memory fake
git and a fake index store, so they need no network and no Qdrant:

- ``history.git`` / ``history.git_bytes`` / ``history.commit_timestamp`` /
  ``history.remote_branches`` / ``history.is_ancestor`` /
  ``history.ensure_history_clone`` are bound to ``FakeGit`` (a tiny commit
  graph: chains, timestamps, blobs, per-commit changed files);
- ``history.idx_store`` is bound to ``FakeIdxStore`` (records upserts and
  deletes; ``STORE.scroll`` evaluates the Qdrant filter shape over a live
  point set);
- ``history.save_state`` records state snapshots; the journal and the
  control plane are redirected into ``tmp_path``.

Covered: off-by-default inertness, first backfill and incremental advance,
the point-id scheme, the retention policy (keep count and age cap),
force-push re-windowing, deleted-branch cleanup, and the ACL compatibility
of history payloads (the TB-59 filters apply to them unchanged).
"""
import copy
import time
import uuid
from pathlib import Path
from types import SimpleNamespace

import pytest

from rag import control
from rag import events as ev
from rag.api.services.filters import build_filter
from rag.chunking import chunk_point_id
from rag.indexer import history, settings
from rag.indexer.indexing import git_blob_url
from rag.indexer.models import ModelPlan, default_entry

SLUG = "owner/repo"
TEXT_V1 = "def f():\n    return 1\n"
TEXT_V2 = "def f():\n    return 2\n"
TEXT_V3 = "def f():\n    return 3\n"


# ---------------- fakes ---------------------------------------------------------

class FakeModel:
    """Embedding stub: deterministic vectors of the configured dimension."""

    def embed(self, batch):
        return [[0.25] * settings.DIM for _ in batch]


def _clause_ok(payload: dict, clause: dict) -> bool:
    """One Qdrant-style constraint (match value/any, range) over a payload."""
    value = payload.get(clause.get("key"))
    if "range" in clause:
        try:
            num = float(value)
        except (TypeError, ValueError):
            return False
        rng = clause["range"]
        if "gte" in rng and num < float(rng["gte"]):
            return False
        if "lte" in rng and num > float(rng["lte"]):
            return False
        return True
    match = clause.get("match") or {}
    if "value" in match:
        return value == match["value"]
    if "any" in match:
        return any(value == want for want in match["any"])
    return False


def _flt_ok(payload: dict, flt) -> bool:
    """The ``{"must": [...]}`` shape produced by _scroll_history / build_filter."""
    if not flt:
        return True
    for clause in flt.get("must", []):
        if "must_not" in clause:
            if _clause_ok(payload, clause["must_not"]):
                return False
        elif not _clause_ok(payload, clause):
            return False
    return True


class FakeIdxStore:
    """``rag.indexer.store`` stand-in: live point set, records every write.

    ``STORE.scroll`` evaluates the filter shape over the live set (a deleted
    point disappears, an upserted one shows up), like a real backend would.
    """

    def __init__(self):
        self.points: dict[str, dict] = {}
        self.upsert_batches: list[list[dict]] = []
        self.upsert_collections: list[str | None] = []
        self.delete_batches: list[list[str]] = []
        self.scroll_calls: list[dict] = []
        self.STORE = self  # history reads idx_store.STORE.scroll

    def upsert_points(self, points, collection=None):
        # the multi-model write (plan item 34) routes the batch to a collection;
        # history stays on the default entry's one
        self.upsert_collections.append(collection)
        self.upsert_batches.append(copy.deepcopy(points))
        for p in points:
            self.points[p["id"]] = copy.deepcopy(p)

    def delete_ids(self, ids):
        self.delete_batches.append(list(ids))
        for pid in ids:
            self.points.pop(pid, None)

    def scroll(self, collection, flt=None, limit=256, with_payload=True, offset=None):
        self.scroll_calls.append({"collection": collection, "flt": flt,
                                  "with_payload": with_payload})
        pts = [p for p in self.points.values()
               if _flt_ok(p.get("payload") or {}, flt)][:limit]
        return {"result": {"points": copy.deepcopy(pts), "next_page_offset": None}}

    def all_payloads(self) -> dict[str, dict]:
        """Every payload ever upserted, by point id."""
        return {p["id"]: p["payload"]
                for batch in self.upsert_batches for p in batch}

    def all_deleted(self) -> list[str]:
        return [pid for batch in self.delete_batches for pid in batch]


class FakeGit:
    """In-memory commit graph: no subprocess, no repo on disk.

    A branch is a linear chain of shas (oldest first); the tip is the last
    element. ``changed`` maps a sha to the files it touches (the diff-tree
    answer); the tree of a root commit is the union of the changes up to it.
    Any git call outside the model raises: an unexpected call must not pass
    silently as an empty answer.
    """

    def __init__(self):
        self.head = "main"
        self.chains: dict[str, list[str]] = {}
        self.ts: dict[str, int] = {}
        self.blobs: dict[tuple[str, str], bytes] = {}
        self.changed: dict[str, list[str]] = {}
        self.git_calls: list[tuple] = []
        self.clone_calls: list[tuple] = []
        self.repo_dir = Path("<fake-repo>")

    # -- scenario helpers ---------------------------------------------------
    def chain_of(self, sha: str) -> list[str]:
        for chain in self.chains.values():
            if sha in chain:
                return chain
        raise RuntimeError(f"bad revision '{sha}'")

    def tree_at(self, sha: str) -> list[str]:
        chain = self.chain_of(sha)
        paths: list[str] = []
        for c in chain[:chain.index(sha) + 1]:
            for rel in self.changed.get(c, []):
                if rel not in paths:
                    paths.append(rel)
        return paths

    # -- the history module bindings -----------------------------------------
    def ensure_history_clone(self, slug: str, depth: int) -> Path:
        self.clone_calls.append((slug, depth))
        return self.repo_dir

    def remote_branches(self, repo_dir) -> list[str]:
        return list(self.chains.keys())

    def commit_timestamp(self, repo_dir, sha: str) -> int:
        return self.ts[sha]

    def is_ancestor(self, repo_dir, older: str, newer: str) -> bool:
        try:
            chain = self.chain_of(newer)
        except RuntimeError:
            return False
        return older in chain and chain.index(older) <= chain.index(newer)

    def git_bytes(self, repo_dir, *args):
        self.git_calls.append(args)
        if len(args) == 2 and args[0] == "show" and ":" in args[1]:
            sha, _, rel = args[1].partition(":")
            key = (sha, rel)
            if key not in self.blobs:
                raise RuntimeError(f"path '{rel}' does not exist at '{sha}'")
            return self.blobs[key]
        raise AssertionError(f"unexpected git_bytes call: {args}")

    def git(self, repo_dir, *args):
        self.git_calls.append(args)
        a = list(args)
        if a == ["rev-parse", "--abbrev-ref", "HEAD"]:
            return self.head
        if len(a) == 2 and a[0] == "rev-parse" and a[1].startswith("origin/"):
            branch = a[1].removeprefix("origin/")
            if branch not in self.chains:
                raise RuntimeError(f"not a git reference: '{a[1]}'")
            return self.chains[branch][-1]
        if a[0] == "rev-list":
            if a[1:3] == ["--no-walk", "--parents"]:
                sha = a[3]
                chain = self.chain_of(sha)
                i = chain.index(sha)
                return sha if i == 0 else f"{sha} {chain[i - 1]}"
            if a[1] == "--reverse":
                if len(a) == 3:  # rev-list --reverse <old>..<tip>
                    old, _, tip = a[2].partition("..")
                    chain = self.chain_of(tip)
                    if old not in chain:
                        raise RuntimeError("bad revision range")
                    return " ".join(chain[chain.index(old) + 1:])
                if a[2] == "--max-count":  # rev-list --reverse --max-count N <tip>
                    n, tip = int(a[3]), a[4]
                    chain = self.chain_of(tip)
                    return " ".join(chain[-n:]) if n > 0 else ""
        if a[0] == "ls-tree" and a[1:3] == ["-r", "--name-only"]:
            return "\n".join(self.tree_at(a[3]))
        if a[0] == "diff-tree" and a[-2:] == ["-r", a[-1]] and "--name-only" in a:
            return "\n".join(self.changed.get(a[-1], []))
        raise AssertionError(f"unexpected git call: {args}")


def _base_repo(g: FakeGit):
    """The standard scenario: main = c1 -> c2 -> c3, one file touched everywhere."""
    g.chains["main"] = ["c1", "c2", "c3"]
    g.ts = {"c1": 1600000000, "c2": 1600000600, "c3": 1600001200}
    g.changed = {"c1": ["src/app.py"], "c2": ["src/app.py"], "c3": ["src/app.py"]}
    g.blobs = {
        ("c1", "src/app.py"): TEXT_V1.encode(),
        ("c2", "src/app.py"): TEXT_V2.encode(),
        ("c3", "src/app.py"): TEXT_V3.encode(),
    }


def _hist_point(pid: str, branch: str, commit: str, ts: int, path: str = "src/app.py",
               repo: str = SLUG) -> dict:
    """A history point in the upsert shape (retention/cleanup scenarios)."""
    return {"id": pid, "vector": [0.25] * settings.DIM, "payload": {
        "kind": "code", "source": "git", "repo": repo, "kb": "default",
        "path": path, "url": f"https://example.com/{path}", "commit": commit,
        "hash": "h" * 64, "chunk": 0, "title": path, "text": "x",
        "token_count": 5, "is_history": True, "branch": branch, "commit_ts": ts,
    }}


# ---------------- fixture ---------------------------------------------------------

@pytest.fixture
def env(tmp_path, monkeypatch):
    """History ON, isolated dirs, every side effect of the job bound to fakes."""
    # settings are read at call time through ``settings.X``
    monkeypatch.setattr(settings, "HISTORY_ENABLED", True)
    monkeypatch.setattr(settings, "HISTORY_DEPTH", 50)
    monkeypatch.setattr(settings, "HISTORY_BRANCHES", "")
    monkeypatch.setattr(settings, "HISTORY_KEEP", 20)
    monkeypatch.setattr(settings, "HISTORY_MAX_AGE_DAYS", 0)
    monkeypatch.setattr(settings, "KB_MAP", [])
    monkeypatch.setattr(settings, "KB_DEFAULT", "default")
    # side-effect directories into tmp_path
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path / "events")
    monkeypatch.setattr(control, "CONTROL_DIR", tmp_path / "control")
    # the git plumbing and the index store
    g = FakeGit()
    idx = FakeIdxStore()
    saved: list[dict] = []
    monkeypatch.setattr(history, "git", g.git)
    monkeypatch.setattr(history, "git_bytes", g.git_bytes)
    monkeypatch.setattr(history, "commit_timestamp", g.commit_timestamp)
    monkeypatch.setattr(history, "remote_branches", g.remote_branches)
    monkeypatch.setattr(history, "is_ancestor", g.is_ancestor)
    monkeypatch.setattr(history, "ensure_history_clone", g.ensure_history_clone)
    monkeypatch.setattr(history, "save_state",
                        lambda st: saved.append(copy.deepcopy(st)))
    monkeypatch.setattr(history, "idx_store", idx)
    model = FakeModel()
    return SimpleNamespace(git=g, idx=idx, saved=saved, model=model,
                           # the default single-entry plan around the fake model:
                           # history writes with the default entry only
                           plan=ModelPlan([default_entry()], {"default": model}),
                           tmp=tmp_path)


# ---------------- 1. off by default -----------------------------------------------

def test_history_disabled_is_inert(env, monkeypatch):
    """Default off: the job returns None and touches no git, index or state."""
    monkeypatch.setattr(settings, "HISTORY_ENABLED", False)
    state: dict = {}
    assert history.sync_repo_history(env.plan, state, SLUG) is None
    assert state == {}  # no state entry, no history section created
    assert env.git.git_calls == []
    assert env.git.clone_calls == []
    assert env.idx.upsert_batches == []
    assert env.idx.delete_batches == []


def test_history_claim_prefix_constant():
    """The distributed claim key of the job is namespaced history:<slug>."""
    assert history.HISTORY_CLAIM_PREFIX == "history:"


# ---------------- 2. first backfill -------------------------------------------------

def test_first_backfill_stores_old_versions(env):
    """c1 -> c2 -> c3: both older versions become history points, the tip does not."""
    _base_repo(env.git)
    state: dict = {}
    stats = history.sync_repo_history(env.plan, state, SLUG)
    assert stats is not None
    assert stats["branches"] == 1
    assert stats["commits"] == 2  # c1 and c2; the tip c3 stays a current point

    payloads = env.idx.all_payloads()
    v1_id = history.history_point_id("main", "c1", TEXT_V1)
    v2_id = history.history_point_id("main", "c2", TEXT_V2)
    assert v1_id in payloads and v2_id in payloads
    assert not any(pl["commit"] == "c3" for pl in payloads.values())

    pay = payloads[v1_id]
    assert pay["is_history"] is True
    assert pay["branch"] == "main"
    assert pay["commit"] == "c1"
    assert pay["commit_ts"] == 1600000000
    # the ACL-relevant fields match the current-point shape (TB-59 compatibility)
    assert pay["kind"] == "code"
    assert pay["source"] == "git"
    assert pay["repo"] == SLUG
    assert pay["kb"] == "default"
    assert pay["path"] == "src/app.py"
    assert pay["url"] == git_blob_url(SLUG, "c1", "src/app.py")
    assert pay["title"] == "src/app.py"
    assert pay["text"] == TEXT_V1
    assert isinstance(pay["hash"], str) and pay["hash"]
    assert isinstance(pay["chunk"], int)

    # the history id differs from the current point id and is deterministic
    assert v1_id != chunk_point_id(TEXT_V1)
    assert v1_id == history.history_point_id("main", "c1", TEXT_V1)

    # state records the branch tip and the backfilled stamps
    hist = state[SLUG]["history"]
    assert hist["branches"]["main"] == {"tip": "c3"}
    assert hist["backfilled"] == {"c1": 1600000000, "c2": 1600000600}
    # the state was saved (batch boundaries), not only kept in memory
    assert env.saved and env.saved[-1][SLUG]["history"]["branches"]["main"]["tip"] == "c3"


def test_incremental_advance_backfills_only_new_commits(env):
    """Tip c3 recorded; after c4/c5 land only c4 is backfilled (tip excluded)."""
    _base_repo(env.git)
    state: dict = {}
    history.sync_repo_history(env.plan, state, SLUG)
    before = set(env.idx.all_payloads())

    g = env.git
    g.chains["main"] = ["c1", "c2", "c3", "c4", "c5"]
    g.ts["c4"] = 1600001800
    g.ts["c5"] = 1600002400
    g.changed["c4"] = ["src/app.py"]
    g.changed["c5"] = ["src/app.py"]
    g.blobs[("c4", "src/app.py")] = TEXT_V3.encode()
    g.blobs[("c5", "src/app.py")] = b"def f():\n    return 4\n"

    stats = history.sync_repo_history(env.plan, state, SLUG)
    assert stats["commits"] == 1  # only c4: c5 is the new tip
    new_ids = set(env.idx.all_payloads()) - before
    assert new_ids == {history.history_point_id("main", "c4", TEXT_V3)}
    assert state[SLUG]["history"]["branches"]["main"]["tip"] == "c5"


# ---------------- 3. point id scheme --------------------------------------------------

def test_history_point_id_scheme():
    """Stable per (branch, commit, text); never collides with the current id."""
    a = history.history_point_id("main", "c1", TEXT_V1)
    assert a == history.history_point_id("main", "c1", TEXT_V1)  # stable
    assert a != history.history_point_id("main", "c2", TEXT_V1)  # commit matters
    assert a != history.history_point_id("dev", "c1", TEXT_V1)   # branch matters
    assert a != history.history_point_id("main", "c1", TEXT_V2)  # text matters
    assert a != chunk_point_id(TEXT_V1)                          # distinct namespace
    # the documented formula: uuid5 over "history:<branch>:<commit>:<chunk id>"
    assert a == str(uuid.uuid5(uuid.NAMESPACE_URL,
                               f"history:main:c1:{chunk_point_id(TEXT_V1)}"))


# ---------------- 4/7. retention ---------------------------------------------------------

def test_retention_keeps_newest_versions_per_group(env, monkeypatch):
    """HISTORY_KEEP caps the versions per (branch, path); other groups are safe."""
    monkeypatch.setattr(settings, "HISTORY_KEEP", 2)
    for i, ts in enumerate([100, 200, 300, 400, 500]):
        env.idx.upsert_points([_hist_point(f"h{i}", "main", f"c{i}", ts)])
    env.idx.upsert_points([_hist_point("other", "main", "x1", 999, path="docs/guide.md")])

    res = history.apply_retention(SLUG)
    assert res == {"removed": 3, "kept": 3}  # 3 pruned, h3/h4 + the other group kept
    assert sorted(env.idx.all_deleted()) == ["h0", "h1", "h2"]
    assert set(env.idx.points) == {"h3", "h4", "other"}


def test_retention_age_cap_prunes_old_commits(env, monkeypatch):
    """HISTORY_MAX_AGE_DAYS > 0 removes points older than the cutoff."""
    monkeypatch.setattr(settings, "HISTORY_MAX_AGE_DAYS", 30)
    now = int(time.time())
    env.idx.upsert_points([
        _hist_point("old", "main", "c-old", now - 60 * 86400),
        _hist_point("new", "main", "c-new", now - 86400),
    ])
    res = history.apply_retention(SLUG)
    assert res is not None and res["removed"] == 1
    assert env.idx.all_deleted() == ["old"]
    assert set(env.idx.points) == {"new"}


def test_retention_zero_age_keeps_old_points(env, monkeypatch):
    """HISTORY_MAX_AGE_DAYS = 0 (default): no age-based removal at all."""
    monkeypatch.setattr(settings, "HISTORY_MAX_AGE_DAYS", 0)
    env.idx.upsert_points([
        _hist_point("old", "main", "c-old", 1600000000),
        _hist_point("new", "main", "c-new", int(time.time())),
    ])
    res = history.apply_retention(SLUG)
    assert res is None or res.get("removed", 0) == 0
    assert env.idx.delete_batches == []
    assert set(env.idx.points) == {"old", "new"}


def test_retention_scroll_filters_repo_and_is_history(env):
    """The retention scroll asks for repo + is_history only (not current points)."""
    env.idx.upsert_points([_hist_point("h0", "main", "c0", 100)])
    history.apply_retention(SLUG)
    assert env.idx.scroll_calls, "retention must scroll the index"
    flt = env.idx.scroll_calls[0]["flt"]
    must = flt["must"]
    assert {"key": "repo", "match": {"value": SLUG}} in must
    assert {"key": "is_history", "match": {"value": True}} in must


# ---------------- 5. force push -----------------------------------------------------------

def test_force_push_drops_old_window_and_rebackfills(env):
    """Recorded tip not an ancestor of the new tip: points dropped, window redone."""
    _base_repo(env.git)
    g = env.git
    state: dict = {SLUG: {"history": {
        "branches": {"main": {"tip": "c2"}},
        "backfilled": {"c1": 1600000000},
    }}}
    # the pre-force-push points are on the index
    env.idx.upsert_points([
        _hist_point("pre-c1", "main", "c1", 1600000000),
        _hist_point("pre-c2", "main", "c2", 1600000600),
    ])
    # force-push: c2 leaves history, the branch is rewritten as c1 -> c3 -> c4
    g.chains["main"] = ["c1", "c3", "c4"]
    g.ts["c4"] = 1600001800
    g.changed["c3"] = ["src/app.py"]
    g.changed["c4"] = ["src/app.py"]
    g.blobs[("c3", "src/app.py")] = TEXT_V2.encode()
    g.blobs[("c4", "src/app.py")] = TEXT_V3.encode()

    stats = history.sync_repo_history(env.plan, state, SLUG)
    assert stats is not None
    # the old window's points are gone
    deleted = env.idx.all_deleted()
    assert "pre-c1" in deleted and "pre-c2" in deleted
    assert stats["removed"] >= 2
    # the window was re-backfilled: c1 and c3 (the new tip c4 stays current)
    payloads = env.idx.all_payloads()
    assert history.history_point_id("main", "c1", TEXT_V1) in payloads
    assert history.history_point_id("main", "c3", TEXT_V2) in payloads
    assert not any(pl["commit"] == "c4" for pl in payloads.values())
    assert state[SLUG]["history"]["branches"]["main"]["tip"] == "c4"


# ---------------- 6. deleted branch ---------------------------------------------------------

def test_deleted_branch_loses_points_and_state(env):
    """A branch gone from origin: its history points deleted, state entry dropped."""
    g = env.git
    g.chains["main"] = ["c1", "c2"]
    g.chains["feature"] = ["f1", "f2"]
    g.ts = {"c1": 100, "c2": 200, "f1": 300, "f2": 400}
    g.changed = {"c2": [], "f2": []}
    state: dict = {SLUG: {"history": {
        "branches": {"main": {"tip": "c2"}, "feature": {"tip": "f2"}},
        "backfilled": {},
    }}}
    env.idx.upsert_points([
        _hist_point("m1", "main", "c1", 100),
        _hist_point("f1", "feature", "f1", 300),
        _hist_point("f2", "feature", "f2", 400),
    ])
    # origin no longer has the branch
    del g.chains["feature"]

    stats = history.sync_repo_history(env.plan, state, SLUG)
    assert stats is not None
    deleted = env.idx.all_deleted()
    assert "f1" in deleted and "f2" in deleted
    assert "m1" not in deleted  # the surviving branch keeps its points
    assert stats["removed"] == 2
    branches = state[SLUG]["history"]["branches"]
    assert "feature" not in branches
    assert branches["main"] == {"tip": "c2"}


# ---------------- ACL compatibility (TB-59 phase 1 basis) ------------------------------------

def test_history_points_obey_acl_style_filters(env, tmp_path):
    """History payloads go through the same build_filter as current points:
    an allowed filter passes them, a forbidden one drops them."""
    _base_repo(env.git)
    history.sync_repo_history(env.plan, {}, SLUG)
    payloads = env.idx.all_payloads()
    assert payloads

    from rag.sqlite_store import SqliteStore
    store = SqliteStore(str(tmp_path / "acl.sqlite"))
    store.create_collection("code", 2)
    store.upsert_points("code", [
        {"id": pid, "vector": [1.0, 0.0], "payload": pl}
        for pid, pl in payloads.items()
    ])
    try:
        def scroll_ids(flt_in, repos=None):
            flt = build_filter(flt_in, repos or [])
            return {p["id"] for p in
                    store.scroll("code", flt=flt, limit=10)["result"]["points"]}

        # allowed: this repo, history scope
        assert scroll_ids({"repo": SLUG, "history": "history"}) == set(payloads)
        # default scope hides every history point (they are not current)
        assert scroll_ids({"repo": SLUG}) == set()
        # forbidden: a foreign repo drops them
        assert scroll_ids({"repo": "other/repo", "history": "history"}) == set()
        # forbidden: a kb the points do not belong to drops them
        assert scroll_ids({"kb": "secret-team", "history": "history"}) == set()
        # allowed: the shared source/kind shape passes them
        assert scroll_ids({"source": "git", "history": "history"}) == set(payloads)
    finally:
        store.close()