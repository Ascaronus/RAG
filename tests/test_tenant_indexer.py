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
- the reconciliation baseline is persisted per pair and survives a restart:
  a normal restart of a consistent pair does NOT rebuild the lexical channel
  (RAG-7), while a vocabulary/settings change, a corrupted or missing
  baseline file, a replaced collection (same point count) and a channel
  divergence still do; in distributed mode one claim serializes a pair's
  rebuild across replicas;
- history points (same ``kb`` field) scroll and delete through their pair.

The contract module ``rag.tenant`` (``planned_kbs`` / ``tenant_collection`` /
``tenant_lex_collection``) is exercised against its documented naming rules.
"""
import hashlib
import json

import pytest

from rag import config, lexical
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

@pytest.fixture(autouse=True)
def isolated_lex_state(monkeypatch, tmp_path):
    """Hermetic lexical state for every test in this module: the persisted
    reconciliation baselines go to a temporary ``REPOS_DIR`` (the real
    ``/repos`` is never touched) and the in-memory caches start empty, so no
    test can observe -- or pollute -- another test's reconciliation state."""
    monkeypatch.setattr(settings, "REPOS_DIR", tmp_path)
    monkeypatch.setattr(store, "_lex_baselines", {})
    monkeypatch.setattr(store, "_lex_states", {})
    monkeypatch.setattr(store, "_lex_state", "unknown")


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


class SampleQdrant:
    """``rag.indexer.store.qdrant`` stand-in for the reconciliation tests.

    Answers the identity probe (the payload-less scroll of a collection the
    baseline keeps a sample of) with the ids currently in ``samples`` per
    collection -- a test swaps the sample to simulate a replaced or restored
    collection. Everything else gets the empty result the reconciler never
    reads.
    """

    def __init__(self, samples: dict[str, list[str]] | None = None):
        self.samples: dict[str, list[str]] = samples if samples is not None else {}
        self.calls: list[tuple[str, str, dict | None]] = []

    def __call__(self, path, method="GET", body=None):
        self.calls.append((path, method, body))
        parts = path.strip("/").split("/")
        if method == "POST" and parts[-2:] == ["points", "scroll"]:
            ids = self.samples.get(parts[1], [])
            return {"result": {"points": [{"id": i} for i in ids],
                               "next_page_offset": None}}
        if method == "GET" and len(parts) == 2:
            return {"result": {"config": {"params": {"sparse_vectors": {
                "sparse": {"modifier": "idf"}}}}}}
        return {"result": {}}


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

def _baseline(dense_n: int, lex_n: int, sample: list[str] | None = None) -> dict:
    """A reconciliation baseline record as the reconciler stores it:
    compatible with the current vocabulary version and settings fingerprint,
    so an in-process consumer trusts it without a re-probe."""
    return {"dense_n": dense_n, "lex_n": lex_n,
            "vocab": lexical.LEX_VOCAB_VERSION,
            "fingerprint": store._lex_settings_fingerprint(),
            "sample": [] if sample is None else sample}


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
    monkeypatch.setattr(store, "qdrant", FakeQdrant())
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
    monkeypatch.setattr(store, "qdrant", FakeQdrant())
    # baseline after the last full rebuild: (dense, lex) per pair
    monkeypatch.setattr(store, "_lex_baselines", {
        ("tenant_team-a", "tenant_team-a_lex"): _baseline(10, 8),
        ("tenant_team-tickets", "tenant_team-tickets_lex"): _baseline(10, 8),
        ("tenant_default", "tenant_default_lex"): _baseline(5, 5),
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
    monkeypatch.setattr(store, "qdrant", FakeQdrant())
    store.lex_reconcile()
    store.lex_reconcile()  # second pass: baselines now match -> no rebuild
    assert rebuilt == [(f"tenant_{kb}", f"tenant_{kb}_lex") for kb in PLANNED]


# ---------------- 5b. the reconciliation baseline survives a restart (RAG-7) --------------

def test_lex_baseline_survives_restart(tenant_off, monkeypatch):
    """The RAG-7 scenario, step by step: 10k points per channel, two
    reconciliations in one process (the first rebuilds, the second confirms
    the in-memory baseline), then a restart that loses ONLY the process
    memory -- the third reconciliation must confirm the persisted baseline
    and skip the rebuild instead of falling into "first reconciliation" and
    rewriting the unchanged lexical channel in full."""
    counts = {store.COLLECTION: 10000, store.LEX_COLLECTION: 10000}
    rebuilds: list[tuple[str, str]] = []
    monkeypatch.setattr(store, "ensure_lex_collection", lambda name=None: True)
    monkeypatch.setattr(store, "lex_rebuild",
                        lambda dense=None, lex=None: rebuilds.append((dense, lex)))
    monkeypatch.setattr(store, "collection_points_count", lambda name: counts.get(name))
    monkeypatch.setattr(store, "qdrant", SampleQdrant())
    store.lex_reconcile()
    store.lex_reconcile()
    assert rebuilds == [(store.COLLECTION, store.LEX_COLLECTION)]
    # the restart: only the in-memory caches are lost, the baseline file stays
    store._lex_baselines.clear()
    store.lex_reconcile()
    assert rebuilds == [(store.COLLECTION, store.LEX_COLLECTION)], \
        "a restart must not rebuild an unchanged, consistent pair"


def _reconcile_harness(monkeypatch, counts: dict,
                       samples: dict[str, list[str]] | None = None) -> list:
    """Wire the reconciler against fakes: point counts per collection,
    identity samples per lex collection and a rebuild counter. Returns the
    rebuild log (one entry per ``lex_rebuild`` call)."""
    rebuilds: list[tuple[str, str]] = []
    monkeypatch.setattr(store, "ensure_lex_collection", lambda name=None: True)
    monkeypatch.setattr(store, "lex_rebuild",
                        lambda dense=None, lex=None: rebuilds.append((dense, lex)))
    monkeypatch.setattr(store, "collection_points_count", lambda name: counts.get(name))
    monkeypatch.setattr(store, "qdrant", SampleQdrant(samples))
    return rebuilds


def test_lex_baseline_vocab_change_rebuilds(tenant_off, monkeypatch):
    """A vocabulary version bump invalidates the persisted baseline: the
    reconciliation after it rebuilds once -- this is how a tokenization
    change reaches an existing index. The new baseline carries the new
    version, so the restart after it does NOT rebuild again."""
    counts = {store.COLLECTION: 100, store.LEX_COLLECTION: 98}
    rebuilds = _reconcile_harness(monkeypatch, counts)
    store.lex_reconcile()  # first run: rebuild + persist (v1)
    store._lex_baselines.clear()  # restart
    monkeypatch.setattr(lexical, "LEX_VOCAB_VERSION", lexical.LEX_VOCAB_VERSION + 1)
    store.lex_reconcile()  # vocab mismatch -> rebuild
    assert len(rebuilds) == 2
    store._lex_baselines.clear()  # restart again
    store.lex_reconcile()  # the record carries v2 now -> confirmed
    assert len(rebuilds) == 2


def test_lex_baseline_settings_change_rebuilds(tenant_off, monkeypatch):
    """A settings change that shapes the sparse vectors
    (RAG_LEX_PATH_ID_BOOST) changes the fingerprint and invalidates the
    persisted baseline: the channel rebuilds from dense, no re-embedding."""
    counts = {store.COLLECTION: 100, store.LEX_COLLECTION: 98}
    rebuilds = _reconcile_harness(monkeypatch, counts)
    store.lex_reconcile()
    store._lex_baselines.clear()  # restart
    monkeypatch.setattr(lexical, "LEX_PATH_ID_BOOST", 7)
    store.lex_reconcile()  # fingerprint mismatch -> rebuild
    assert len(rebuilds) == 2
    store._lex_baselines.clear()
    store.lex_reconcile()  # the new fingerprint is recorded -> confirmed
    assert len(rebuilds) == 2


def test_lex_baseline_corrupt_file_rebuilds(tenant_off, monkeypatch, tmp_path):
    """A corrupted baseline file degrades to "no baseline": rebuild (the safe
    path), never a crash -- and the rebuild replaces the file with a valid
    record the next restart confirms."""
    counts = {store.COLLECTION: 100, store.LEX_COLLECTION: 98}
    rebuilds = _reconcile_harness(monkeypatch, counts)
    store.lex_reconcile()
    store._lex_baselines.clear()  # restart
    path = next((tmp_path / store.LEX_BASELINES_DIRNAME).glob("*.json"))
    path.write_text("{corrupt", encoding="utf-8")
    store.lex_reconcile()
    assert len(rebuilds) == 2
    store._lex_baselines.clear()
    store.lex_reconcile()  # the file is valid again -> confirmed
    assert len(rebuilds) == 2


def test_lex_baseline_identity_mismatch_rebuilds(tenant_off, monkeypatch):
    """A replaced/restored collection with the SAME point count is caught by
    the identity sample: the counts alone cannot tell it from a healthy
    pair. The rebuild re-captures the sample, so the next restart confirms."""
    samples = {store.LEX_COLLECTION: ["p1", "p2", "p3"]}
    counts = {store.COLLECTION: 3, store.LEX_COLLECTION: 3}
    rebuilds = _reconcile_harness(monkeypatch, counts, samples)
    store.lex_reconcile()  # rebuild + persist (sample p1..p3)
    store._lex_baselines.clear()  # restart
    samples[store.LEX_COLLECTION] = ["x1", "x2", "x3"]  # the collection was replaced
    store.lex_reconcile()
    assert len(rebuilds) == 2
    store._lex_baselines.clear()
    store.lex_reconcile()  # the sample was re-captured at the rebuild -> confirmed
    assert len(rebuilds) == 2


def test_lex_baseline_gap_invariant_still_runs(tenant_off, monkeypatch, tmp_path):
    """The historical gap invariant still runs on a trusted baseline: a lag
    (dense moved ahead) and orphans (lex grew beyond dense) each rebuild, and
    every new baseline is persisted for the next restart."""
    counts = {store.COLLECTION: 10, store.LEX_COLLECTION: 0}
    rebuilds: list[tuple[str, str]] = []

    def fake_rebuild(dense=None, lex=None):
        rebuilds.append((dense, lex))
        # a rebuild syncs the channels: every dense chunk but the two
        # word-less ones lands in the lex collection
        counts[lex] = counts[dense] - 2

    monkeypatch.setattr(store, "ensure_lex_collection", lambda name=None: True)
    monkeypatch.setattr(store, "lex_rebuild", fake_rebuild)
    monkeypatch.setattr(store, "collection_points_count", lambda name: counts.get(name))
    monkeypatch.setattr(store, "qdrant", SampleQdrant())
    store.lex_reconcile()  # first run: rebuild -> baseline (10, 8)
    assert len(rebuilds) == 1
    counts[store.COLLECTION] = 13  # dense moved ahead: a lag of 3 over the baseline
    store.lex_reconcile()
    assert len(rebuilds) == 2
    # the new baseline (13, 11) is on disk: a restart confirms it
    record = json.loads(
        next((tmp_path / store.LEX_BASELINES_DIRNAME).glob("*.json")).read_text())
    assert (record["dense_n"], record["lex_n"]) == (13, 11)
    store._lex_baselines.clear()
    store.lex_reconcile()
    assert len(rebuilds) == 2
    counts[store.LEX_COLLECTION] = 20  # orphans: the lex channel outgrew the dense one
    store.lex_reconcile()
    assert len(rebuilds) == 3


def test_lex_baseline_tenants_are_independent(tenant_on, monkeypatch):
    """One pair's divergence never masks or triggers another's: every pair
    keeps its own persisted baseline, confirmed independently after a
    restart."""
    counts = {"tenant_team-a": 10, "tenant_team-a_lex": 8,
              "tenant_team-tickets": 10, "tenant_team-tickets_lex": 8,
              "tenant_default": 5, "tenant_default_lex": 5}
    rebuilds = _reconcile_harness(monkeypatch, counts)
    store.lex_reconcile()  # first run: all three pairs rebuild
    assert len(rebuilds) == 3
    store._lex_baselines.clear()  # restart: all confirmed from the file
    store.lex_reconcile()
    assert len(rebuilds) == 3
    counts["tenant_team-a"] = 12  # only team-a diverges now
    store.lex_reconcile()
    assert rebuilds[-1] == ("tenant_team-a", "tenant_team-a_lex")
    assert len(rebuilds) == 4


def test_lex_rebuild_claim_dedupes_workers(tenant_off, monkeypatch, tmp_path):
    """Distributed mode: one pair's rebuild runs on a single replica. A
    worker that cannot claim skips the cycle; after the claim is released and
    the baseline persisted, the other worker confirms the record instead of
    rebuilding a second time."""
    from rag.indexer import claims
    # claims.py binds REPOS_DIR at import time: point its module attribute too
    monkeypatch.setattr(claims, "REPOS_DIR", tmp_path)
    monkeypatch.setattr(settings, "DISTRIBUTED_ENABLED", True)
    monkeypatch.setattr(settings, "WORKER_ID", "worker-a")
    counts = {store.COLLECTION: 10, store.LEX_COLLECTION: 0}
    rebuilds: list[tuple[str, str]] = []

    def fake_rebuild(dense=None, lex=None):
        rebuilds.append((dense, lex))
        counts[lex] = counts[dense] - 1

    monkeypatch.setattr(store, "ensure_lex_collection", lambda name=None: True)
    monkeypatch.setattr(store, "lex_rebuild", fake_rebuild)
    monkeypatch.setattr(store, "collection_points_count", lambda name: counts.get(name))
    monkeypatch.setattr(store, "qdrant", SampleQdrant())
    # worker-a holds the rebuild claim but has not finished yet (the crash
    # window the TTL exists for): worker-b must skip, not duplicate
    assert claims.try_claim(f"lex:{store.COLLECTION}", "worker-a", 900)
    monkeypatch.setattr(settings, "WORKER_ID", "worker-b")
    store.lex_reconcile()
    assert rebuilds == []  # the claim is held: this cycle skips the rebuild
    # worker-a finishes: its own claim refreshes, it rebuilds, persists, releases
    monkeypatch.setattr(settings, "WORKER_ID", "worker-a")
    store.lex_reconcile()
    assert rebuilds == [(store.COLLECTION, store.LEX_COLLECTION)]
    assert claims.claim_owner(f"lex:{store.COLLECTION}") is None
    # worker-b with fresh process memory: confirms the persisted baseline
    store._lex_baselines.clear()
    monkeypatch.setattr(settings, "WORKER_ID", "worker-b")
    store.lex_reconcile()
    assert len(rebuilds) == 1


def test_lex_baseline_not_written_when_channel_off(tenant_off, monkeypatch, tmp_path):
    """The sqlite backend and RAG_LEX_ENABLED=0 keep the historical no-op:
    no baseline is read or written, no rebuild is attempted -- byte-for-byte
    the old behaviour."""
    rebuilds: list[tuple[str, str]] = []
    monkeypatch.setattr(store, "lex_rebuild",
                        lambda dense=None, lex=None: rebuilds.append((dense, lex)))
    monkeypatch.setattr(store, "collection_points_count", lambda name: 10)
    monkeypatch.setattr(store, "qdrant", SampleQdrant())
    # sqlite backend: the store serves the lexical channel itself (FTS5)
    monkeypatch.setattr(store, "LEX_BACKEND_ENABLED", False)
    store.lex_reconcile()
    assert rebuilds == []
    assert not (tmp_path / store.LEX_BASELINES_DIRNAME).exists()
    assert store._lex_baselines == {}
    # qdrant backend but the channel disabled (RAG_LEX_ENABLED=0)
    monkeypatch.setattr(store, "LEX_BACKEND_ENABLED", True)
    monkeypatch.setattr(store, "LEX_ENABLED", False)
    store.lex_reconcile()
    assert rebuilds == []
    assert not (tmp_path / store.LEX_BASELINES_DIRNAME).exists()
    assert store._lex_baselines == {}


def test_lex_rebuild_restores_from_dense_without_embeddings(tenant_off, monkeypatch):
    """lex_rebuild scrolls the dense collection and rewrites the sparse points
    from the payload texts: the restoration path needs no embeddings (the
    dense vectors are never read or recomputed), and stale lex points
    without a dense pair are removed."""
    dense_points = [
        {"id": "p1", "payload": {"text": "alpha beta gamma", "path": "TB-61.py",
                                 "title": "card TB-61"}},
        {"id": "p2", "payload": {"text": "", "path": "x.py"}},  # word-less: a legal gap
    ]
    puts: list[dict] = []
    deleted: list[list[str]] = []

    def fake_qdrant(path, method="GET", body=None):
        parts = path.strip("/").split("/")
        if method == "POST" and parts[-2:] == ["points", "scroll"]:
            if parts[1] == store.COLLECTION:
                return {"result": {"points": dense_points, "next_page_offset": None}}
            # the lex orphan sweep: a stale point without a dense pair
            return {"result": {"points": [{"id": "stale"}], "next_page_offset": None}}
        if method == "PUT" and parts[-1] == "points":
            puts.extend(body["points"])
            return {"result": {}}
        if method == "POST" and parts[-1] == "delete":
            deleted.append(body["points"])
            return {"result": {}}
        return {"result": {}}

    monkeypatch.setattr(store, "qdrant", fake_qdrant)
    store.lex_rebuild(store.COLLECTION, store.LEX_COLLECTION)
    # only the word-carrying chunk is mirrored; the identifier boost applied
    assert [p["id"] for p in puts] == ["p1"]
    vec = puts[0]["vector"][lexical.LEX_VECTOR]
    assert lexical.term_id("tb-61") in vec["indices"]
    assert deleted == [["stale"]]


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