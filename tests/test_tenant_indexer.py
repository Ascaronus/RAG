"""Per-tenant index isolation (epic TB-64, ADR-0001): the indexer-side
routing tests -- all against fakes, no live Qdrant.

``RAG_TENANT_ISOLATION`` (``rag.config.TENANT_ISOLATION``, read live) gives
every knowledge base its own dense/lex collection pair. Covered here:

- the write path groups points by ``payload["kb"]`` and routes every group to
  its tenant pair (feature off: the historical single pair, byte-for-byte);
- the startup guarantee creates every planned pair and prints the
  kb -> collections map (``rag.indexer.models`` pattern);
- deletions, the lexical mirror, the reconciliation invariant and the orphan
  sweep run per tenant pair (feature off: exactly one pair);
- history points (same ``kb`` field) scroll and delete through their pair.

The contract module ``rag.tenant`` (``planned_kbs`` / ``tenant_collection`` /
``tenant_lex_collection``) is exercised against its documented naming rules.
"""
import hashlib

import pytest

from rag import config
from rag.indexer import settings
from rag.indexer import store
from rag.tenant import tenant_collection, tenant_lex_collection, planned_kbs

# the KB map used by the "feature on" fixture: two named tenants plus the
# default kb -> three planned pairs
KB_MAP = [
    ("git", "org/repo", "team-a"),
    ("youtrack", None, "team-tickets"),
]
PLANNED = ["default", "team-a", "team-tickets"]


# ---------------- fixtures ---------------------------------------------------------

@pytest.fixture
def tenant_off(monkeypatch):
    """Feature off (the default): single COLLECTION/LEX_COLLECTION pair."""
    monkeypatch.setattr(config, "TENANT_ISOLATION", False, raising=False)
    monkeypatch.setattr(config, "KB_MAP", [])
    monkeypatch.setattr(config, "KB_DEFAULT", "default")
    monkeypatch.setattr(settings, "KB_MAP", [])
    monkeypatch.setattr(settings, "KB_DEFAULT", "default")


@pytest.fixture
def tenant_on(monkeypatch):
    """Feature on: the flag live via rag.config, the plan from KB_MAP."""
    monkeypatch.setattr(config, "TENANT_ISOLATION", True, raising=False)
    monkeypatch.setattr(config, "KB_MAP", KB_MAP)
    monkeypatch.setattr(config, "KB_DEFAULT", "default")
    monkeypatch.setattr(settings, "KB_MAP", KB_MAP)
    monkeypatch.setattr(settings, "KB_DEFAULT", "default")
    # isolation of the module-level lexical state between tests
    monkeypatch.setattr(store, "_lex_states", {})
    monkeypatch.setattr(store, "_lex_baselines", {})


class FakeDenseStore:
    """``rag.indexer.store.STORE`` stand-in: records writes per collection."""

    def __init__(self):
        self.upserts: list[tuple[str, list[str]]] = []  # (collection, ids)
        self.deletes: list[tuple[str, list[str]]] = []

    def upsert_points(self, collection, points):
        self.upserts.append((collection, [p["id"] for p in points]))

    def delete_ids(self, collection, ids):
        self.deletes.append((collection, list(ids)))


class FakeQdrant:
    """``rag.indexer.store.qdrant`` stand-in: records every raw REST call.

    Answers the shape ``ensure_lex_collection`` expects: a GET on an existing
    collection carries a matching sparse-vector config, so the channel stays
    enabled and the write/delete paths proceed.
    """

    def __init__(self):
        self.calls: list[tuple[str, str, dict | None]] = []

    def __call__(self, path, method="GET", body=None):
        self.calls.append((path, method, body))
        if method == "GET" and path.count("/") == 2:
            return {"result": {"config": {"params": {"sparse_vectors": {
                "sparse": {"modifier": "idf"}}}}}}
        return {"result": {}}

    def paths(self, method: str | None = None) -> list[str]:
        return [p for p, m, _ in self.calls if method is None or m == method]


def _point(pid: str, kb: str, text: str = "alpha beta gamma token") -> dict:
    return {"id": pid, "vector": [0.1] * 4,
            "payload": {"kb": kb, "text": text, "repo": "org/repo",
                        "source": "git", "path": "a.py", "chunk": 0}}


# ---------------- 1. the contract module (rag.tenant) ---------------------------------

def test_contract_module_naming_rules(tenant_on):
    """The documented naming contract the indexer routes against."""
    # planned kbs: KB_MAP values plus the default, sorted and deduplicated
    assert planned_kbs() == PLANNED
    # a canonical kb maps to tenant_<kb>; its mirror follows the dense name
    assert tenant_collection("team-a") == "tenant_team-a"
    assert tenant_lex_collection("team-a") == "tenant_team-a_lex"
    # any other string maps to tenant_t + sha256[:16] of the exact input
    expected = "tenant_t" + hashlib.sha256(b"Team A").hexdigest()[:16]
    assert tenant_collection("Team A") == expected
    assert tenant_lex_collection("Team A") == expected + "_lex"
    # the flag itself lives on rag.config and is read live
    assert config.TENANT_ISOLATION is True


def test_planned_pairs_off_returns_empty(tenant_off):
    """Feature off: no tenant plan at all (the indexer never depends on it)."""
    assert store.planned_tenant_pairs() == []


def test_planned_pairs_on_lists_every_kb(tenant_on):
    pairs = store.planned_tenant_pairs()
    assert pairs == [(kb, f"tenant_{kb}", f"tenant_{kb}_lex") for kb in PLANNED]


# ---------------- 2. the write path: upsert routing ------------------------------------

def test_upsert_off_writes_the_single_pair(tenant_off, monkeypatch):
    """Feature off: the whole batch goes to COLLECTION, the mirror to
    LEX_COLLECTION -- the historical path, whatever the kb field says."""
    fake = FakeDenseStore()
    qdrant = FakeQdrant()
    monkeypatch.setattr(store, "STORE", fake)
    monkeypatch.setattr(store, "qdrant", qdrant)
    monkeypatch.setattr(store, "ensure_lex_collection", lambda name=None: True)
    points = [_point("p1", "team-a"), _point("p2", "team-b")]
    store.upsert_points(points)
    assert fake.upserts == [(store.COLLECTION, ["p1", "p2"])]
    assert qdrant.paths("PUT") == [f"/collections/{store.LEX_COLLECTION}/points"]


def test_upsert_on_groups_points_by_kb(tenant_on, monkeypatch):
    """Feature on: every point goes to the tenant pair of its payload kb;
    the shared collection is never written."""
    fake = FakeDenseStore()
    qdrant = FakeQdrant()
    monkeypatch.setattr(store, "STORE", fake)
    monkeypatch.setattr(store, "qdrant", qdrant)
    monkeypatch.setattr(store, "ensure_lex_collection", lambda name=None: True)
    points = [_point("p1", "team-a"), _point("p2", "team-b"), _point("p3", "team-a")]
    store.upsert_points(points)
    # grouped by kb: one dense upsert per pair, the group keeps its points
    by_collection = {c: ids for c, ids in fake.upserts}
    assert by_collection == {"tenant_team-a": ["p1", "p3"], "tenant_team-b": ["p2"]}
    # the lexical mirrors follow the same routing (tenant_<kb>_lex)
    lex_puts = [p for p in qdrant.paths("PUT") if p.endswith("/points")]
    assert lex_puts == ["/collections/tenant_team-a_lex/points",
                        "/collections/tenant_team-b_lex/points"]
    # the legacy single pair stays untouched (no migration, no stray writes)
    assert store.COLLECTION not in by_collection
    all_paths = " ".join(call[0] for call in qdrant.calls)
    assert store.LEX_COLLECTION not in all_paths


def test_upsert_on_history_points_route_by_kb(tenant_on, monkeypatch):
    """History points carry the same kb field: the same routing applies."""
    fake = FakeDenseStore()
    monkeypatch.setattr(store, "STORE", fake)
    monkeypatch.setattr(store, "qdrant", FakeQdrant())
    monkeypatch.setattr(store, "ensure_lex_collection", lambda name=None: True)
    hist = _point("h1", "team-tickets")
    hist["payload"].update({"is_history": True, "branch": "main", "commit_ts": 1})
    store.upsert_points([hist])
    assert fake.upserts == [("tenant_team-tickets", ["h1"])]


# ---------------- 3. deletions ----------------------------------------------------------

def test_delete_ids_off_single_pair(tenant_off, monkeypatch):
    fake = FakeDenseStore()
    qdrant = FakeQdrant()
    monkeypatch.setattr(store, "STORE", fake)
    monkeypatch.setattr(store, "qdrant", qdrant)
    monkeypatch.setattr(store, "_lex_states", {store.LEX_COLLECTION: "ok"})
    store.delete_ids(["a", "b"])
    assert fake.deletes == [(store.COLLECTION, ["a", "b"])]
    assert qdrant.paths("POST") == [f"/collections/{store.LEX_COLLECTION}/points/delete"]


def test_delete_ids_on_routes_the_pair(tenant_on, monkeypatch):
    """Feature on: the ids go to the tenant pair of the owning kb."""
    fake = FakeDenseStore()
    qdrant = FakeQdrant()
    monkeypatch.setattr(store, "STORE", fake)
    monkeypatch.setattr(store, "qdrant", qdrant)
    monkeypatch.setattr(store, "_lex_states", {"tenant_team-a_lex": "ok"})
    store.delete_ids(["a", "b"], kb="team-a")
    assert fake.deletes == [("tenant_team-a", ["a", "b"])]
    assert qdrant.paths("POST") == ["/collections/tenant_team-a_lex/points/delete"]


# ---------------- 4. the startup guarantee ----------------------------------------------

def test_ensure_tenant_collections_on(tenant_on, monkeypatch, capsys):
    """Every planned kb gets its dense collection and its lex mirror; the
    kb -> collections map is printed (the models.py pattern)."""
    dense_calls: list[str] = []
    lex_calls: list[str] = []
    monkeypatch.setattr(store, "ensure_collection",
                        lambda name=None, dim=None: dense_calls.append(name))
    monkeypatch.setattr(store, "ensure_lex_collection",
                        lambda name=None: lex_calls.append(name) or True)
    pairs = store.ensure_tenant_collections()
    assert dense_calls == [f"tenant_{kb}" for kb in PLANNED]
    assert lex_calls == [f"tenant_{kb}_lex" for kb in PLANNED]
    assert pairs == [(kb, f"tenant_{kb}", f"tenant_{kb}_lex") for kb in PLANNED]
    out = capsys.readouterr().out
    for kb in PLANNED:
        assert f"{kb}->tenant_{kb}+tenant_{kb}_lex" in out


def test_ensure_tenant_collections_off_is_noop(tenant_off, monkeypatch, capsys):
    """Feature off: nothing is planned, nothing is ensured, nothing printed."""
    calls: list = []
    monkeypatch.setattr(store, "ensure_collection", lambda name=None, dim=None: calls.append(name))
    monkeypatch.setattr(store, "ensure_lex_collection", lambda name=None: calls.append(name))
    assert store.ensure_tenant_collections() == []
    assert calls == []
    assert capsys.readouterr().out == ""


# ---------------- 5. lexical mirror and reconciliation per pair --------------------------

def test_lex_upsert_targets_the_given_collection(tenant_on, monkeypatch):
    """The generalized mirror helper writes to the collection it is given
    (default: the configured LEX_COLLECTION)."""
    qdrant = FakeQdrant()
    monkeypatch.setattr(store, "qdrant", qdrant)
    monkeypatch.setattr(store, "ensure_lex_collection", lambda name=None: True)
    store.lex_upsert([_point("p1", "team-a")], "tenant_team-a_lex")
    assert qdrant.paths("PUT") == ["/collections/tenant_team-a_lex/points"]
    store.lex_upsert([_point("p2", "team-a")])
    assert qdrant.paths("PUT")[-1] == f"/collections/{store.LEX_COLLECTION}/points"


def test_lex_reconcile_off_single_pair(tenant_off, monkeypatch):
    """Feature off: exactly the historical pair is reconciled."""
    rebuilt: list[tuple[str, str]] = []
    monkeypatch.setattr(store, "ensure_lex_collection", lambda name=None: True)
    monkeypatch.setattr(store, "lex_rebuild",
                        lambda dense=None, lex=None: rebuilt.append((dense, lex)))
    monkeypatch.setattr(store, "collection_points_count", lambda name: 10)
    store.lex_reconcile()
    assert rebuilt == [(store.COLLECTION, store.LEX_COLLECTION)]


def test_lex_reconcile_on_every_pair(tenant_on, monkeypatch):
    """Feature on: every planned pair is reconciled -- one pair's divergence
    never masks another's (the invariant is kept per pair)."""
    rebuilt: list[tuple[str, str]] = []
    counts = {  # pair team-a lags (gap 4 > baseline 2), team-tickets is level
        "tenant_team-a": 12, "tenant_team-a_lex": 8,
        "tenant_team-tickets": 10, "tenant_team-tickets_lex": 8,
        "tenant_default": 5, "tenant_default_lex": 5,
    }
    monkeypatch.setattr(store, "ensure_lex_collection", lambda name=None: True)
    monkeypatch.setattr(store, "lex_rebuild",
                        lambda dense=None, lex=None: rebuilt.append((dense, lex)))
    monkeypatch.setattr(store, "collection_points_count", lambda name: counts.get(name))
    # baseline after the last full rebuild: (dense, lex) per pair
    monkeypatch.setattr(store, "_lex_baselines", {
        ("tenant_team-a", "tenant_team-a_lex"): (10, 8),
        ("tenant_team-tickets", "tenant_team-tickets_lex"): (10, 8),
        ("tenant_default", "tenant_default_lex"): (5, 5),
    })
    store.lex_reconcile()
    # only the lagging pair is rebuilt; the level pairs keep their invariant
    assert rebuilt == [("tenant_team-a", "tenant_team-a_lex")]


def test_lex_reconcile_on_first_rebuilds_all_pairs(tenant_on, monkeypatch):
    """Without a baseline the first reconciliation rebuilds every pair once."""
    rebuilt: list[tuple[str, str]] = []
    monkeypatch.setattr(store, "ensure_lex_collection", lambda name=None: True)
    monkeypatch.setattr(store, "lex_rebuild",
                        lambda dense=None, lex=None: rebuilt.append((dense, lex)))
    monkeypatch.setattr(store, "collection_points_count", lambda name: 7)
    store.lex_reconcile()
    store.lex_reconcile()  # second pass: baselines now match -> no rebuild
    assert rebuilt == [(f"tenant_{kb}", f"tenant_{kb}_lex") for kb in PLANNED]


# ---------------- 6. history points: scroll and delete per pair --------------------------

class FakeHistStore:
    """``history.idx_store`` stand-in: records the scroll collection and the
    raw delete call shape (positional vs kb-routed)."""

    def __init__(self, points: list[dict] | None = None):
        self.points = points or []
        self.scrolls: list[str] = []
        self.deletes: list[tuple[tuple, dict]] = []
        self.STORE = self  # history reads idx_store.STORE.scroll

    def scroll(self, collection, flt=None, limit=256, with_payload=True, offset=None):
        self.scrolls.append(collection)
        return {"result": {"points": list(self.points), "next_page_offset": None}}

    def delete_ids(self, *args, **kwargs):
        self.deletes.append((args, kwargs))


def _hist_point(pid: str, kb: str = "team-a", path: str = "src/app.py",
                branch: str = "main", ts: int = 100) -> dict:
    return {"id": pid, "vector": [0.1] * 4, "payload": {
        "kind": "code", "source": "git", "repo": "org/repo", "kb": kb,
        "path": path, "url": "u", "commit": "c" + pid, "hash": "h" * 64,
        "chunk": 0, "title": path, "text": "x", "token_count": 5,
        "is_history": True, "branch": branch, "commit_ts": ts,
    }}


def test_history_off_uses_the_single_collection(tenant_off, monkeypatch):
    from rag.indexer import history
    fake = FakeHistStore([_hist_point("h1")])
    monkeypatch.setattr(history, "idx_store", fake)
    removed = history.delete_repo_history("org/repo")
    assert removed == 1
    assert fake.scrolls == [settings.COLLECTION]
    # the historical single-argument delete call
    assert fake.deletes == [( (["h1"],), {} )]


def test_history_on_uses_the_tenant_pair(tenant_on, monkeypatch):
    from rag.indexer import history
    fake = FakeHistStore([_hist_point("h1", kb="team-a")])
    monkeypatch.setattr(history, "idx_store", fake)
    removed = history.delete_repo_history("org/repo")
    assert removed == 1
    # the scroll runs over the tenant dense collection of the repo's kb
    assert fake.scrolls == ["tenant_team-a"]
    # the delete is routed to the pair (kb kwarg), not to the shared collection
    assert fake.deletes == [( (["h1"],), {"kb": "team-a"} )]


def test_history_retention_on_prunes_via_the_pair(tenant_on, monkeypatch):
    """The retention job scrolls the tenant pair and its prunes are routed."""
    from rag.indexer import history
    monkeypatch.setattr(settings, "HISTORY_KEEP", 1)
    monkeypatch.setattr(settings, "HISTORY_MAX_AGE_DAYS", 0)
    points = [_hist_point(f"h{i}", kb="team-a", ts=100 + i) for i in range(3)]
    fake = FakeHistStore(points)
    monkeypatch.setattr(history, "idx_store", fake)
    res = history.apply_retention("org/repo")
    assert res == {"removed": 2, "kept": 1}
    assert fake.scrolls == ["tenant_team-a"]
    doomed = fake.deletes[0][0][0]
    assert sorted(doomed) == ["h0", "h1"]  # the two oldest versions
    assert fake.deletes[0][1] == {"kb": "team-a"}


# ---------------- 7. the orphan sweep ------------------------------------------------------

def test_sweep_orphans_off_single_collection(tenant_off, monkeypatch):
    from rag.indexer import indexing
    scrolls: list[str] = []
    deletes: list[tuple[tuple, dict]] = []

    def fake_qdrant(path, method="GET", body=None):
        scrolls.append(path)
        return {"result": {"points": [{"id": "gone"}], "next_page_offset": None}}

    monkeypatch.setattr(indexing, "qdrant", fake_qdrant)
    monkeypatch.setattr(indexing, "delete_ids",
                        lambda *a, **k: deletes.append((a, k)))
    indexing.sweep_orphans("org/repo", set())
    assert scrolls == [f"/collections/{settings.COLLECTION}/points/scroll"]
    assert deletes == [( (["gone"],), {} )]


def test_sweep_orphans_on_tenant_collection(tenant_on, monkeypatch):
    """The sweep scrolls the tenant pair of the source/repo kb and routes the
    deletes to the same pair."""
    from rag.indexer import indexing
    scrolls: list[str] = []
    deletes: list[tuple[tuple, dict]] = []

    def fake_qdrant(path, method="GET", body=None):
        scrolls.append(path)
        return {"result": {"points": [{"id": "gone"}], "next_page_offset": None}}

    monkeypatch.setattr(indexing, "qdrant", fake_qdrant)
    monkeypatch.setattr(indexing, "delete_ids",
                        lambda *a, **k: deletes.append((a, k)))
    indexing.sweep_orphans("org/repo", set())
    assert scrolls == ["/collections/tenant_team-a/points/scroll"]
    assert deletes == [( (["gone"],), {"kb": "team-a"} )]
    # the shared collection is never scrolled with the feature on
    assert store.COLLECTION not in scrolls[0]