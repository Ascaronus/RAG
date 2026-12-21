"""Per-tenant index isolation (epic TB-64, ADR-0001) at the API edge.

In-process FastAPI over a fake store (the ``tests/test_e2e_smoke.py``
conventions): every request goes through the real routes, auth, filter
builder and search pipeline; only the store edges are faked. The isolation
flag is patched on ``rag.config`` (module attribute) exactly like every
other test in this suite.

Covers:

- the search fan-out merge: two tenant collections, hits merged into one
  global list by score (desc), dedup by point id, global dense/lex ranks;
- the soft lexical channel: one failing tenant mirror never breaks the
  request, all mirrors failing keeps ``hybrid`` false;
- the byte-for-byte OFF behaviour: a single query to the shared collection,
  the historical /status shape without the ``tenant`` section;
- the startup key gate: an unscoped key with the flag on crashes the
  service import (fail-fast), an all-scoped config starts;
- /status aggregation over the principal's collections with foreign
  freshness entries hidden, and the /health target;
- the query cache: no cross-principal serving inside the tenant mode.
"""
import importlib
import json
import sys

import pytest
from fastapi.testclient import TestClient

from rag import acl, config, control, events, lexical, tenant
from rag.api import deps, settings
from rag.api.main import app
from rag.api.services import freshness, lexical_channel, results
from rag.api.services import search as search_svc
from rag.indexer import graph_store
from rag.qdrant import QdrantError

# conftest.py sets RAG_API_KEYS to this value before any rag.* import
KEY = "test-key-do-not-use-123456"
HEADERS = {"x-api-key": KEY}
TENANT_KEY = "tenant-key-alpha"


# ---------------- fakes ----------------------------------------------------------

class TenantStore:
    """``VectorStore`` stand-in routing every call by collection name.

    ``dense`` / ``sparse`` / ``info`` / ``facets`` / ``points`` / ``counts``
    map a collection name (or ``(collection, key)`` for facets) to the canned
    answer. ``errors`` maps ``(method, collection)`` to the exception the
    call raises before recording -- the shape a per-collection outage takes.
    """

    def __init__(self, dense=None, sparse=None, info=None, facets=None,
                 points=None, counts=None, errors=None):
        self.calls: list[tuple[str, tuple]] = []
        self.dense = dense or {}
        self.sparse = sparse or {}
        self.info = info or {}
        self.facets = facets or {}
        self.points = points or {}
        self.counts = counts or {}
        self.errors = errors or {}

    def _record(self, method, collection):
        # the call is recorded BEFORE the error is raised: an attempted call
        # that failed still counts as attempted (the fan-out tried the mirror)
        self.calls.append((method, (collection,)))
        key = (method, collection)
        if key in self.errors:
            raise self.errors[key]

    def collection_info(self, collection):
        self._record("collection_info", collection)
        if collection not in self.info:
            raise QdrantError("GET", f"/collections/{collection}", 404,
                              "Not found: nothing specified")
        return self.info[collection]

    def dense_search(self, collection, vector, flt=None, limit=10, with_payload=True):
        self._record("dense_search", collection)
        return {"result": self.dense.get(collection, [])}

    def sparse_search(self, collection, vector, flt=None, limit=10, with_payload=True):
        self._record("sparse_search", collection)
        return {"result": self.sparse.get(collection, [])}

    def get_points(self, collection, ids, with_payload=None):
        self._record("get_points", collection)
        table = self.points.get(collection, {})
        return {"result": [{"id": pid, "payload": table[pid]}
                           for pid in ids if pid in table]}

    def facet(self, collection, key, flt=None, exact=True, limit=20):
        self._record("facet", collection)
        return {"result": {"hits": self.facets.get((collection, key), [])}}

    def count(self, collection, flt=None):
        self._record("count", collection)
        return {"result": {"count": self.counts.get(collection, 0)}}

    def calls_to(self, method):
        return [args for m, args in self.calls if m == method]


class FakeModel:
    """Embedding stub: one deterministic vector per query, no download."""

    def embed(self, batch):
        return [[0.25] * 4 for _ in batch]


def _hit(pid: str, score: float, kb: str | None = None,
         repo: str = "org/repo", text: str = "chunk text for the budget\n") -> dict:
    """A dense_search hit in the Qdrant response shape."""
    payload = {
        "text": text, "path": f"src/{pid}.py", "repo": repo, "source": "git",
        "kind": "code", "commit": "abc123", "url": f"https://example.com/{pid}",
        "title": pid, "chunk": 0, "token_count": 10,
    }
    if kb is not None:
        payload["kb"] = kb
    return {"id": pid, "score": score, "payload": payload}


def _state_entry(attempt: str, result: str, documents=None) -> dict:
    """One indexer state entry in the shape freshness.sources_summary reads."""
    stats = {"documents": documents} if documents is not None else {}
    return {
        "commit": "abc", "files": {}, "failed": {}, "stats": stats,
        "freshness": {
            "last_attempt_at": attempt,
            "last_attempt_result": result,
            "last_attempt_error": None,
            "last_success_at": attempt if result == "ok" else None,
        },
    }


def _acl_file(tmp_path, entries) -> str:
    """Write an ACL file with the given entries and return its path."""
    path = tmp_path / "acl.json"
    path.write_text(json.dumps({"version": 1, "keys": entries}), encoding="utf-8")
    return str(path)


# ---------------- fixtures -------------------------------------------------------

@pytest.fixture
def store():
    return TenantStore()


@pytest.fixture
def client(store, tmp_path, monkeypatch):
    """The real app wired to the fake store and isolated side-effect dirs."""
    monkeypatch.setattr(deps, "STORE", store)
    # lexical_channel and results bind STORE by name at import time
    monkeypatch.setattr(lexical_channel, "STORE", store)
    monkeypatch.setattr(results, "STORE", store)
    monkeypatch.setattr(deps, "get_model", lambda: FakeModel())
    # deterministic pipeline knobs (env values must not leak into the session)
    monkeypatch.setattr(settings, "LEX_ENABLED", False)
    monkeypatch.setattr(settings, "SEARCH_CACHE_TTL", 0.0)
    monkeypatch.setattr(settings, "RERANK_MODE", "none")
    monkeypatch.setattr(settings, "PATH_BONUS", 0.0)
    monkeypatch.setattr(settings, "JUNK_PATHS", [])
    monkeypatch.setattr(settings, "RAG_REPOS", [])
    monkeypatch.setattr(settings, "QUERY_EXPANSION", False)
    # the isolation flag starts OFF; each tenant test flips it on
    monkeypatch.setattr(config, "TENANT_ISOLATION", False)
    # side-effect directories into tmp_path
    monkeypatch.setattr(events, "EVENTS_DIR", tmp_path / "events")
    monkeypatch.setattr(control, "CONTROL_DIR", tmp_path / "control")
    monkeypatch.setattr(graph_store, "REPOS_DIR", tmp_path / "repos")
    monkeypatch.setattr(freshness, "STATE_PATH", tmp_path / "state.json")
    # no cross-test state in the process caches
    search_svc.cache_clear()
    search_svc._reset_graph_cache()
    monkeypatch.setattr(lexical_channel, "_lex_ok", None)
    monkeypatch.setattr(lexical_channel, "_lex_ok_by_collection", {})
    return TestClient(app)


# ---------------- OFF mode: byte-for-byte the historical path --------------------

def test_search_tenant_off_queries_only_the_shared_collection(client, store):
    store.dense = {config.COLLECTION: [_hit("p1", 0.9), _hit("p2", 0.5)]}
    r = client.post("/search", json={"query": "config"}, headers=HEADERS)
    assert r.status_code == 200
    # exactly one dense query, against the shared collection
    assert store.calls_to("dense_search") == [(config.COLLECTION,)]
    body = r.json()
    assert [item["id"] for item in body["results"]] == ["p1", "p2"]
    assert body["results"][0]["dense_rank"] == 1
    assert body["dense_hits"] == 2


def test_status_tenant_off_keeps_the_historical_shape(client, store):
    store.info = {config.COLLECTION: {"result": {"points_count": 42,
                                                 "indexed": True}}}
    r = client.post("/status", headers=HEADERS)
    assert r.status_code == 200
    body = r.json()
    assert "tenant" not in body  # the section exists only when the flag is on
    assert body["collection"] == config.COLLECTION
    assert body["points"] == 42
    # every collection_info call targets the shared collection: the main
    # block plus the additive embed_models section, whose default plan
    # entry is the same collection -- no foreign collection is touched
    assert store.calls_to("collection_info") == [(config.COLLECTION,)] * 2


def test_health_tenant_off_checks_the_shared_collection(client, store):
    store.info = {config.COLLECTION: {"result": {"points_count": 0,
                                                 "indexed": True}}}
    r = client.get("/health")
    assert r.status_code == 200
    assert store.calls_to("collection_info") == [(config.COLLECTION,)]


# ---------------- ON mode: search fan-out ----------------------------------------

def _tenant_store(monkeypatch, tmp_path, kbs=("team-a", "team-b")):
    """Wire the ACL store with a kb-scoped key and turn the flag on."""
    monkeypatch.setattr(config, "TENANT_ISOLATION", True)
    monkeypatch.setattr(deps, "ACL_STORE", acl.build_store({KEY}, _acl_file(tmp_path, [
        {"name": "alpha", "key": TENANT_KEY, "kb": list(kbs)},
    ])))
    return {"x-api-key": TENANT_KEY}


def test_search_tenant_fanout_merges_scores_dedups_and_ranks(client, store, tmp_path,
                                                              monkeypatch):
    headers = _tenant_store(monkeypatch, tmp_path)
    store.dense = {
        "tenant_team-a": [_hit("p1", 0.9, kb="team-a"),
                          _hit("p-shared", 0.5, kb="team-a")],
        "tenant_team-b": [_hit("p-shared", 0.95, kb="team-b"),
                          _hit("p2", 0.8, kb="team-b")],
    }
    r = client.post("/search", json={"query": "config", "top_k": 5},
                    headers=headers)
    assert r.status_code == 200
    body = r.json()
    # global dense order by score desc: p-shared (0.95), p1 (0.9), p2 (0.8)
    assert [item["id"] for item in body["results"]] == ["p-shared", "p1", "p2"]
    # dedup by id keeps the best occurrence
    shared = body["results"][0]
    assert shared["score"] == 0.95
    assert shared["dense_rank"] == 1
    assert body["results"][1]["dense_rank"] == 2
    assert body["results"][2]["dense_rank"] == 3
    assert body["dense_hits"] == 3  # the deduplicated global list
    # only the principal's tenant collections were queried
    assert store.calls_to("dense_search") == [("tenant_team-a",), ("tenant_team-b",)]
    assert config.COLLECTION not in [args[0] for args in store.calls_to("dense_search")]


def test_search_tenant_hybrid_lex_global_ranks(client, store, tmp_path, monkeypatch):
    headers = _tenant_store(monkeypatch, tmp_path)
    monkeypatch.setattr(settings, "LEX_ENABLED", True)
    # only the team-a mirror is available: the fan-out must check per collection
    monkeypatch.setattr(lexical_channel, "lex_available",
                        lambda collection=None: collection == "tenant_team-a_lex")
    store.dense = {
        "tenant_team-a": [_hit("p1", 0.9, kb="team-a")],
        "tenant_team-b": [_hit("p2", 0.8, kb="team-b")],
    }
    store.sparse = {
        "tenant_team-a_lex": [{"id": "p2", "score": 5.0, "payload": {}}],
    }
    r = client.post("/search", json={"query": "config", "top_k": 5, "hybrid": True},
                    headers=headers)
    assert r.status_code == 200
    body = r.json()
    assert body["hybrid"] is True
    by_id = {item["id"]: item for item in body["results"]}
    # the single available mirror's hit got the global lex rank 1
    assert by_id["p2"]["lex_rank"] == 1
    assert by_id["p2"]["lex_score"] == 5.0
    # the unavailable mirror was never queried
    assert store.calls_to("sparse_search") == [("tenant_team-a_lex",)]


def test_search_tenant_lex_mirror_failure_is_soft(client, store, tmp_path, monkeypatch):
    headers = _tenant_store(monkeypatch, tmp_path)
    monkeypatch.setattr(settings, "LEX_ENABLED", True)
    monkeypatch.setattr(lexical_channel, "lex_available", lambda collection=None: True)
    store.errors[("sparse_search", "tenant_team-b_lex")] = QdrantError(
        "POST", "/collections/tenant_team-b_lex/points/search", 503, "down")
    store.dense = {
        "tenant_team-a": [_hit("p1", 0.9, kb="team-a")],
        "tenant_team-b": [_hit("p2", 0.8, kb="team-b")],
    }
    store.sparse = {
        "tenant_team-a_lex": [{"id": "p1", "score": 3.0, "payload": {}}],
    }
    r = client.post("/search", json={"query": "config", "top_k": 5, "hybrid": True},
                    headers=headers)
    # one dead mirror must not break the request
    assert r.status_code == 200
    body = r.json()
    # both mirrors were attempted, the surviving one keeps hybrid alive
    assert store.calls_to("sparse_search") == [("tenant_team-a_lex",),
                                               ("tenant_team-b_lex",)]
    assert body["hybrid"] is True
    by_id = {item["id"]: item for item in body["results"]}
    assert by_id["p1"]["lex_rank"] == 1
    assert by_id["p1"]["lex_score"] == 3.0


def test_search_tenant_all_lex_fail_keeps_hybrid_false(client, store, tmp_path,
                                                       monkeypatch):
    headers = _tenant_store(monkeypatch, tmp_path)
    monkeypatch.setattr(settings, "LEX_ENABLED", True)
    monkeypatch.setattr(lexical_channel, "lex_available", lambda collection=None: True)
    for coll in ("tenant_team-a_lex", "tenant_team-b_lex"):
        store.errors[("sparse_search", coll)] = QdrantError(
            "POST", f"/collections/{coll}/points/search", 503, "down")
    store.dense = {
        "tenant_team-a": [_hit("p1", 0.9, kb="team-a")],
        "tenant_team-b": [_hit("p2", 0.8, kb="team-b")],
    }
    r = client.post("/search", json={"query": "config", "top_k": 5, "hybrid": True},
                    headers=headers)
    assert r.status_code == 200
    body = r.json()
    # every mirror failed: exactly like the single-collection outage case
    assert body["hybrid"] is False
    assert [item["id"] for item in body["results"]] == ["p1", "p2"]


def test_search_tenant_dense_failure_maps_to_502(client, store, tmp_path, monkeypatch):
    headers = _tenant_store(monkeypatch, tmp_path)
    store.errors[("dense_search", "tenant_team-b")] = QdrantError(
        "POST", "/collections/tenant_team-b/points/search", 503, "down")
    store.dense = {"tenant_team-a": [_hit("p1", 0.9, kb="team-a")]}
    r = client.post("/search", json={"query": "config"}, headers=headers)
    # a dead dense collection fails the request, like the shared one does
    assert r.status_code == 502
    assert "qdrant" in r.json()["detail"].lower()


def test_search_tenant_hydrates_lex_only_hits_from_tenant_collections(
        client, store, tmp_path, monkeypatch):
    headers = _tenant_store(monkeypatch, tmp_path, kbs=("team-a",))
    monkeypatch.setattr(settings, "LEX_ENABLED", True)
    monkeypatch.setattr(lexical_channel, "lex_available", lambda collection=None: True)
    store.dense = {"tenant_team-a": []}
    store.sparse = {
        "tenant_team-a_lex": [{"id": "lex-only", "score": 4.0, "payload": {}}],
    }
    store.points = {
        "tenant_team-a": {"lex-only": {
            "text": "backfilled text", "path": "src/lex.py", "repo": "org/repo",
            "source": "git", "kind": "code", "commit": "c1", "url": "",
            "title": "", "chunk": 1, "token_count": 5}},
    }
    r = client.post("/search", json={"query": "config", "hybrid": True},
                    headers=headers)
    assert r.status_code == 200
    body = r.json()
    assert body["hydrated"] == 1
    assert body["results"][0]["id"] == "lex-only"
    assert body["results"][0]["text"] == "backfilled text"
    # the backfill went to the tenant collection, never to the shared one
    assert store.calls_to("get_points") == [("tenant_team-a",)]


def test_search_tenant_cache_is_isolated_per_principal(client, store, tmp_path,
                                                       monkeypatch):
    monkeypatch.setattr(config, "TENANT_ISOLATION", True)
    monkeypatch.setattr(settings, "SEARCH_CACHE_TTL", 300.0)
    monkeypatch.setattr(deps, "ACL_STORE", acl.build_store({KEY}, _acl_file(tmp_path, [
        {"name": "alpha", "key": "key-alpha", "kb": ["team-a"]},
        {"name": "beta", "key": "key-beta", "kb": ["team-b"]},
    ])))
    store.dense = {
        "tenant_team-a": [_hit("p-alpha", 0.9, kb="team-a", repo="org/alpha")],
        "tenant_team-b": [_hit("p-beta", 0.9, kb="team-b", repo="org/beta")],
    }
    r1 = client.post("/search", json={"query": "q"},
                     headers={"x-api-key": "key-alpha"})
    assert r1.status_code == 200
    assert r1.json()["results"][0]["id"] == "p-alpha"
    r2 = client.post("/search", json={"query": "q"},
                     headers={"x-api-key": "key-beta"})
    assert r2.status_code == 200
    # no cross-talk: beta gets its own hits, not alpha's cached result
    assert r2.json()["results"][0]["id"] == "p-beta"
    assert len(store.calls_to("dense_search")) == 2
    # alpha again: served from the cache (no third dense call), own result
    r3 = client.post("/search", json={"query": "q"},
                     headers={"x-api-key": "key-alpha"})
    assert r3.json()["results"][0]["id"] == "p-alpha"
    assert len(store.calls_to("dense_search")) == 2


# ---------------- ON mode: the startup key gate ----------------------------------

def _fresh_deps_import():
    """Import rag.api.deps afresh; the original module is restored afterwards.

    The gate runs at module import, so the only honest test of "the service
    refuses to start" re-imports the module. The popped module object is put
    back in sys.modules whatever the outcome, so the rest of the session keeps
    the original singletons.
    """
    saved = sys.modules.pop("rag.api.deps")
    try:
        return importlib.import_module("rag.api.deps")
    finally:
        sys.modules["rag.api.deps"] = saved


def test_startup_gate_unscoped_key_fails_the_start(monkeypatch):
    """ADR-0001 item 8: with the flag on, an unscoped (legacy env) key crashes
    the service import -- the same fail-fast as a broken ACL file."""
    monkeypatch.setattr(config, "TENANT_ISOLATION", True)
    monkeypatch.delenv("RAG_ACL_FILE", raising=False)
    # the env key (conftest) is an unscoped legacy principal: the gate must
    # reject it and raise AclError out of the deps import
    with pytest.raises(acl.AclError) as exc:
        _fresh_deps_import()
    assert "kb scope" in str(exc.value)
    assert acl.env_principal_name(KEY) in str(exc.value)


def test_startup_gate_all_keys_scoped_starts(monkeypatch):
    """With every key kb-scoped the same import succeeds (no env legacy keys)."""
    monkeypatch.setattr(config, "TENANT_ISOLATION", True)
    monkeypatch.delenv("RAG_ACL_FILE", raising=False)
    monkeypatch.setattr(settings, "API_KEYS", set())
    module = _fresh_deps_import()  # must not raise
    assert module.ACL_STORE is not None


def test_startup_gate_off_is_a_noop(monkeypatch):
    """Off (the default): the import succeeds even with the unscoped env key."""
    monkeypatch.setattr(config, "TENANT_ISOLATION", False)
    monkeypatch.delenv("RAG_ACL_FILE", raising=False)
    module = _fresh_deps_import()  # must not raise
    assert module.ACL_STORE is not None


# ---------------- ON mode: /status aggregation ------------------------------------

def test_status_tenant_aggregates_and_hides_foreign_freshness(client, store, tmp_path,
                                                              monkeypatch):
    headers = _tenant_store(monkeypatch, tmp_path)
    # the key also carries a repo scope: foreign repos must not leak either
    monkeypatch.setattr(deps, "ACL_STORE", acl.build_store({KEY}, _acl_file(tmp_path, [
        {"name": "alpha", "key": TENANT_KEY, "kb": ["team-a", "team-b"],
         "repo": ["org/own"]},
    ])))
    store.info = {
        "tenant_team-a": {"result": {"points_count": 7, "indexed": True}},
        "tenant_team-b": {"result": {"points_count": 3, "indexed": True}},
    }
    store.facets = {
        ("tenant_team-a", "repo"): [{"value": "org/own", "count": 5},
                                    {"value": "org/other", "count": 2}],
        ("tenant_team-a", "source"): [{"value": "git", "count": 7}],
        ("tenant_team-b", "repo"): [{"value": "org/own", "count": 3}],
        ("tenant_team-b", "source"): [{"value": "git", "count": 3}],
        ("tenant_team-a", "kb"): [{"value": "team-a", "count": 5},
                                  {"value": "team-b", "count": 2}],
        ("tenant_team-b", "kb"): [{"value": "team-a", "count": 3}],
    }
    (tmp_path / "state.json").write_text(json.dumps({
        "org/own": _state_entry("2026-12-10T10:00:00Z", "ok", documents=5),
        "org/foreign": _state_entry("2026-12-10T10:00:00Z", "ok", documents=9),
        "youtrack:host": _state_entry("2026-12-10T10:00:00Z", "ok", documents=4),
    }), encoding="utf-8")
    r = client.post("/status", headers=headers)
    assert r.status_code == 200
    body = r.json()
    # additive section, aggregated stats over the principal's own collections
    assert body["tenant"] == {"enabled": True}
    assert body["collection"] == ["tenant_team-a", "tenant_team-b"]
    assert body["points"] == 10
    # facets summed across the principal's collections
    assert body["by_repo"] == {"org/own": 8, "org/other": 2}
    assert body["by_source"] == {"git": 10}
    # the additive kb facet section aggregates the same way (team-a appears in
    # both tenant collections: 5 + 3 = 8)
    assert body["by_kb"] == {"team-a": 8, "team-b": 2}
    # freshness: only the principal's own repo scope survives -- the foreign
    # git repo and the youtrack source entry are hidden
    assert set(body["sources"]) == {"org/own"}
    # only the principal's collections were queried, never the shared one
    assert config.COLLECTION not in [args[0] for args in store.calls]


# ---------------- ON mode: /health target -----------------------------------------

def test_health_tenant_on_checks_the_default_tenant_collection(client, store,
                                                               monkeypatch):
    monkeypatch.setattr(config, "TENANT_ISOLATION", True)
    target = tenant.tenant_collection(config.KB_DEFAULT)
    store.info = {target: {"result": {"points_count": 0, "indexed": True}}}
    r = client.get("/health")
    assert r.status_code == 200
    # one deterministic check, against the default tenant's collection
    assert store.calls_to("collection_info") == [(target,)]
    assert config.COLLECTION not in [args[0] for args in store.calls_to("collection_info")]


# ---------------- ON mode: lexical_channel per collection --------------------------

def test_lexical_channel_tenant_availability_is_per_collection(store, monkeypatch):
    monkeypatch.setattr(lexical_channel, "STORE", store)
    monkeypatch.setattr(settings, "LEX_ENABLED", True)
    monkeypatch.setattr(lexical_channel, "_lex_ok_by_collection", {})
    lex_config = {"result": {"config": {"params": {"sparse_vectors": (
        lexical.lex_collection_body()["sparse_vectors"])}}}}
    store.info = {"tenant_team-a_lex": lex_config}
    # the existing mirror passes the config check, the missing one does not
    assert lexical_channel.lex_available("tenant_team-a_lex") is True
    assert lexical_channel.lex_available("tenant_team-b_lex") is False
    # the verdict is cached per collection
    assert lexical_channel.lex_available("tenant_team-a_lex") is True


def test_lexical_hits_tenant_targets_the_given_collection(store, monkeypatch):
    monkeypatch.setattr(lexical_channel, "STORE", store)
    monkeypatch.setattr(settings, "LEX_ENABLED", True)
    store.sparse = {"tenant_team-a_lex": [
        {"id": "p1", "score": 2.5, "payload": {"text": "x"}}]}
    hits = lexical_channel.lexical_hits("config", None, 10, "tenant_team-a_lex")
    assert hits == [{"id": "p1", "lex_score": 2.5, "payload": {"text": "x"}}]
    assert store.calls_to("sparse_search") == [("tenant_team-a_lex",)]


def test_lexical_hits_mirror_error_disables_only_that_mirror(store, monkeypatch):
    monkeypatch.setattr(lexical_channel, "STORE", store)
    monkeypatch.setattr(settings, "LEX_ENABLED", True)
    monkeypatch.setattr(lexical_channel, "_lex_ok_by_collection", {})
    store.errors[("sparse_search", "tenant_team-b_lex")] = QdrantError(
        "POST", "/collections/tenant_team-b_lex/points/search", 503, "down")
    assert lexical_channel.lexical_hits("config", None, 10, "tenant_team-b_lex") == []
    # the failed mirror is marked unavailable; the others keep their verdicts
    assert lexical_channel._lex_ok_by_collection["tenant_team-b_lex"] is False


def test_lexical_hits_without_collection_keeps_the_shared_target(store, monkeypatch):
    # OFF-mode behaviour: the call targets config.LEX_COLLECTION
    monkeypatch.setattr(lexical_channel, "STORE", store)
    monkeypatch.setattr(settings, "LEX_ENABLED", True)
    store.sparse = {config.LEX_COLLECTION: [
        {"id": "p1", "score": 1.0, "payload": {"text": "x"}}]}
    hits = lexical_channel.lexical_hits("config", None, 10)
    assert [h["id"] for h in hits] == ["p1"]
    assert store.calls_to("sparse_search") == [(config.LEX_COLLECTION,)]


# ---------------- startup key source (ACL file satisfies the check) ----------------


def test_acl_file_satisfies_the_key_source_check():
    """A configured RAG_ACL_FILE is a valid key source on its own.

    With the isolation flag on the gate rejects every env key, so requiring
    RAG_API_KEYS/RAG_API_KEY at import time would make RAG_TENANT_ISOLATION=1
    impossible to run. The check runs at import time, so the test is isolated
    in a subprocess (conftest injects dummy env keys into the test process).
    """
    import os
    import subprocess

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    base_env = {k: v for k, v in os.environ.items()
                if k not in ("RAG_API_KEYS", "RAG_API_KEY")}
    base_env["PYTHONPATH"] = repo_root

    def import_settings(env):
        return subprocess.run(
            [sys.executable, "-c", "import rag.api.settings"],
            env=env, capture_output=True, cwd=repo_root)

    with_acl = dict(base_env, RAG_ACL_FILE="/repos/acl.json")
    assert import_settings(with_acl).returncode == 0

    without = dict(base_env)  # no env keys, no ACL file
    result = import_settings(without)
    assert result.returncode != 0
    assert b"not_configured" in result.stderr