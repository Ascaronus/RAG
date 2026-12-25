"""Multi-model search (plan item 34): RAG_EMBED_MODELS selection at the API edge.

In-process FastAPI over a fake store (the ``tests/test_tenant_api.py``
conventions): every request goes through the real routes, auth, filter
builder and search pipeline; only the store and embedding seams are faked.
The model plan is injected through the ``RAG_EMBED_MODELS`` environment
variable -- the same live read the indexer and the search validation
perform.

Covers:

- ``model`` routes the dense channel to the selected entry's collection and
  reports the selection additively (the default path stays byte-for-byte:
  no new keys, the historical collection, the plan never read);
- ``models`` fans the query out over several entries: hits merged by score
  (desc), deduped by point id (content-addressed chunk ids), global dense
  ranks, one ``embed_search`` journal event per entry;
- the validation matrix: both parameters at once, tenant isolation on,
  openai backend with a multi-entry plan, unknown names (400 before any
  I/O);
- the query cache: different selections never cross, the same selection
  serves from the cache;
- /status ``embed_models`` section: entries, default, best-effort points
  (null on a counting failure -- the status never breaks);
- ``deps.get_model``: the named plan resolution and the historical lazy
  default.
"""
import json
import types

import pytest
from fastapi.testclient import TestClient

from rag import config, control, events
from rag.api import deps, settings
from rag.api.main import app
from rag.api.services import freshness, lexical_channel, results
from rag.api.services import search as search_svc
from rag.indexer import graph_store
from rag.qdrant import QdrantError

# conftest.py sets RAG_API_KEYS to this value before any rag.* import
KEY = "test-key-do-not-use-123456"
HEADERS = {"x-api-key": KEY}

# A two-entry plan: minilm is the default, collections follow code_<name>.
PLAN = json.dumps([
    {"name": "minilm", "model": "m-mini", "dim": 384, "default": True},
    {"name": "bge", "model": "m-bge", "dim": 768},
])


# ---------------- fakes ----------------------------------------------------------

class FakeStore:
    """``VectorStore`` stand-in routing every call by collection name.

    ``errors`` maps ``(method, collection)`` to the exception the call
    raises -- the shape a per-collection outage takes.
    """

    def __init__(self):
        self.calls: list[tuple[str, tuple]] = []
        self.dense: dict[str, list] = {}
        self.info: dict[str, dict] = {}
        self.points: dict[str, dict] = {}
        self.errors: dict[tuple, Exception] = {}

    def _record(self, method, collection):
        # the call is recorded BEFORE the error is raised: an attempted call
        # that failed still counts as attempted
        self.calls.append((method, (collection,)))
        err = self.errors.get((method, collection))
        if err is not None:
            raise err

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
        return {"result": []}

    def get_points(self, collection, ids, with_payload=None):
        self._record("get_points", collection)
        table = self.points.get(collection, {})
        return {"result": [{"id": pid, "payload": table[pid]}
                           for pid in ids if pid in table]}

    def facet(self, collection, key, flt=None, exact=True, limit=20):
        self._record("facet", collection)
        return {"result": {"hits": []}}

    def count(self, collection, flt=None):
        self._record("count", collection)
        return {"result": {"count": 0}}

    def calls_to(self, method):
        return [args for m, args in self.calls if m == method]


class FakeModel:
    """Embedding stub: one deterministic vector per query, no download."""

    def embed(self, batch):
        return [[0.25] * 4 for _ in batch]


def _hit(pid: str, score: float) -> dict:
    """A dense_search hit in the Qdrant response shape."""
    return {"id": pid, "score": score, "payload": {
        "text": "chunk text for the budget\n", "path": f"src/{pid}.py",
        "repo": "org/repo", "source": "git", "kind": "code",
        "commit": "abc123", "url": f"https://example.com/{pid}",
        "title": pid, "chunk": 0, "token_count": 10}}


# ---------------- fixtures -------------------------------------------------------

@pytest.fixture
def env(tmp_path, monkeypatch):
    """The real app over the fake seams; ``model_calls`` records every
    ``deps.get_model`` name the pipeline asked for (None = the default)."""
    store = FakeStore()
    model_calls: list = []

    def fake_get_model(name=None):
        model_calls.append(name)
        return FakeModel()

    monkeypatch.setattr(deps, "STORE", store)
    # lexical_channel and results bind STORE by name at import time
    monkeypatch.setattr(lexical_channel, "STORE", store)
    monkeypatch.setattr(results, "STORE", store)
    monkeypatch.setattr(deps, "get_model", fake_get_model)
    # deterministic pipeline knobs (env values must not leak into the session)
    monkeypatch.setattr(settings, "LEX_ENABLED", False)
    monkeypatch.setattr(settings, "SEARCH_CACHE_TTL", 0.0)
    monkeypatch.setattr(settings, "RERANK_MODE", "none")
    monkeypatch.setattr(settings, "PATH_BONUS", 0.0)
    monkeypatch.setattr(settings, "JUNK_PATHS", [])
    monkeypatch.setattr(settings, "RAG_REPOS", [])
    monkeypatch.setattr(settings, "QUERY_EXPANSION", False)
    monkeypatch.setattr(config, "TENANT_ISOLATION", False)
    # side-effect directories into tmp_path
    monkeypatch.setattr(events, "EVENTS_DIR", tmp_path / "events")
    monkeypatch.setattr(control, "CONTROL_DIR", tmp_path / "control")
    monkeypatch.setattr(graph_store, "REPOS_DIR", tmp_path / "repos")
    monkeypatch.setattr(freshness, "STATE_PATH", tmp_path / "state.json")
    # the multi-model feature is OFF unless a test sets the plan
    monkeypatch.delenv("RAG_EMBED_MODELS", raising=False)
    monkeypatch.delenv("RAG_EMBED_PROVIDER", raising=False)
    # no cross-test state in the process caches
    search_svc.cache_clear()
    search_svc._reset_graph_cache()
    monkeypatch.setattr(lexical_channel, "_lex_ok", None)
    monkeypatch.setattr(lexical_channel, "_lex_ok_by_collection", {})
    return types.SimpleNamespace(client=TestClient(app), store=store,
                                 model_calls=model_calls)


# ---------------- default path: byte-for-byte unchanged ----------------

def test_search_default_path_unchanged(env):
    env.store.dense = {config.COLLECTION: [_hit("p1", 0.9), _hit("p2", 0.5)]}
    r = env.client.post("/search", json={"query": "config"}, headers=HEADERS)
    assert r.status_code == 200
    body = r.json()
    # exactly one dense query, against the shared collection
    assert env.store.calls_to("dense_search") == [(config.COLLECTION,)]
    assert [item["id"] for item in body["results"]] == ["p1", "p2"]
    # the response keeps the historical shape: no selection keys
    assert "model" not in body and "models" not in body
    # the default embedding path and its journal entry are unchanged
    assert env.model_calls == [None]
    embeds = [e for e in events.read_events("api") if e.get("type") == "embed_search"]
    assert len(embeds) == 1
    assert embeds[0]["model"] == config.EMBED_MODEL


def test_search_default_path_ignores_the_plan(env, monkeypatch):
    # a broken plan must not affect the default path: it never reads it
    monkeypatch.setenv("RAG_EMBED_MODELS", "[broken")
    env.store.dense = {config.COLLECTION: [_hit("p1", 0.9)]}
    r = env.client.post("/search", json={"query": "config"}, headers=HEADERS)
    assert r.status_code == 200
    assert env.store.calls_to("dense_search") == [(config.COLLECTION,)]
    body = r.json()
    assert "model" not in body and "models" not in body


def test_search_default_dimension_mismatch_is_409(env, monkeypatch):
    monkeypatch.setattr(config, "EMBED_DIM", 8)
    collection = config.COLLECTION
    env.store.errors[("dense_search", collection)] = QdrantError(
        "POST", f"/collections/{collection}/points/search", 400,
        "Wrong input: Vector dimension 4 doesn't match collection vector dimension 12")
    env.store.info[collection] = {"result": {"config": {"params": {
        "vectors": {"size": 12, "distance": "Cosine"}}}}}
    r = env.client.post("/search", json={"query": "config"}, headers=HEADERS)
    assert r.status_code == 409
    detail = r.json()["detail"]
    assert config.EMBED_MODEL in detail
    assert "query vector dimension=4" in detail
    assert "planned model dimension=8" in detail
    assert f"collection={collection}" in detail
    assert "actual collection dimension=12" in detail
    assert "rebuild commit" in detail
    assert "model plan" in detail
    assert "full rebuild" in detail
    # collection_info is diagnostic only on the failed dense call.
    assert env.store.calls_to("collection_info") == [(collection,)]


def test_search_default_qdrant_error_remains_502(env):
    collection = config.COLLECTION
    env.store.errors[("dense_search", collection)] = QdrantError(
        "POST", f"/collections/{collection}/points/search", 503, "down")
    r = env.client.post("/search", json={"query": "config"}, headers=HEADERS)
    assert r.status_code == 502
    assert r.json()["detail"] == "qdrant 503: down"
    assert env.store.calls_to("collection_info") == []


# ---------------- model routes to one entry ----------------

def test_search_model_routes_to_the_entry_collection(env, monkeypatch):
    monkeypatch.setenv("RAG_EMBED_MODELS", PLAN)
    env.store.dense = {"code_minilm": [_hit("p2", 0.95)],
                       "code_bge": [_hit("p1", 0.9)]}
    r = env.client.post("/search", json={"query": "config", "model": "bge"},
                        headers=HEADERS)
    assert r.status_code == 200
    body = r.json()
    # only the selected entry's collection was queried
    assert env.store.calls_to("dense_search") == [("code_bge",)]
    assert [item["id"] for item in body["results"]] == ["p1"]
    # the additive selection report
    assert body["model"] == "bge"
    assert "models" not in body
    # the embedding went through the entry's name and is journaled with the
    # entry's actual model string
    assert env.model_calls == ["bge"]
    embeds = [e for e in events.read_events("api") if e.get("type") == "embed_search"]
    assert len(embeds) == 1
    assert embeds[0]["model"] == "m-bge"


def test_search_unknown_model_is_400_with_known_names(env, monkeypatch):
    monkeypatch.setenv("RAG_EMBED_MODELS", PLAN)
    r = env.client.post("/search", json={"query": "config", "model": "nope"},
                        headers=HEADERS)
    assert r.status_code == 400
    detail = r.json()["detail"]
    assert "nope" in detail
    assert "minilm" in detail and "bge" in detail
    # the validation precedes any I/O
    assert env.model_calls == []
    assert env.store.calls == []


# ---------------- models fan-out ----------------

def test_search_models_fanout_merges_dedups_and_ranks(env, monkeypatch):
    monkeypatch.setenv("RAG_EMBED_MODELS", PLAN)
    env.store.dense = {
        "code_minilm": [_hit("p1", 0.9), _hit("p-shared", 0.5)],
        "code_bge": [_hit("p-shared", 0.95), _hit("p2", 0.8)],
    }
    r = env.client.post("/search", json={"query": "config", "top_k": 5,
                                         "models": ["minilm", "bge"]},
                        headers=HEADERS)
    assert r.status_code == 200
    body = r.json()
    # global dense order by score desc: p-shared (0.95), p1 (0.9), p2 (0.8)
    assert [item["id"] for item in body["results"]] == ["p-shared", "p1", "p2"]
    # dedup by id keeps the best occurrence
    assert body["results"][0]["score"] == 0.95
    assert body["results"][0]["dense_rank"] == 1
    assert body["results"][1]["dense_rank"] == 2
    assert body["results"][2]["dense_rank"] == 3
    assert body["dense_hits"] == 3  # the deduplicated global list
    # the additive selection report
    assert body["models"] == ["minilm", "bge"]
    assert "model" not in body
    # one dense query per entry, in the request order
    assert env.store.calls_to("dense_search") == [("code_minilm",), ("code_bge",)]
    assert env.model_calls == ["minilm", "bge"]
    # one embed_search journal event per entry, each with its own model
    embeds = [e for e in events.read_events("api") if e.get("type") == "embed_search"]
    assert [e["model"] for e in embeds] == ["m-mini", "m-bge"]


def test_search_models_dimension_mismatch_is_409_without_partial_results(env, monkeypatch):
    monkeypatch.setenv("RAG_EMBED_MODELS", PLAN)
    env.store.dense["code_minilm"] = [_hit("partial", 0.9)]
    env.store.errors[("dense_search", "code_bge")] = QdrantError(
        "POST", "/collections/code_bge/points/search", 400,
        "Wrong input: Vector dimension 4 doesn't match collection vector dimension 512")
    env.store.info["code_bge"] = {"result": {"config": {"params": {
        "vectors": {"size": 512, "distance": "Cosine"}}}}}
    r = env.client.post("/search", json={"query": "config",
                                         "models": ["minilm", "bge"]},
                        headers=HEADERS)
    assert r.status_code == 409
    body = r.json()
    assert "results" not in body
    detail = body["detail"]
    assert "bge" in detail and "m-bge" in detail
    assert "query vector dimension=4" in detail
    assert "planned model dimension=768" in detail
    assert "collection=code_bge" in detail
    assert "actual collection dimension=512" in detail
    assert "full rebuild" in detail
    # The first fan-out branch may have run, but its hits are not returned.
    assert env.store.calls_to("dense_search") == [("code_minilm",), ("code_bge",)]
    assert env.store.calls_to("collection_info") == [("code_bge",)]


def test_search_models_duplicates_collapse_keeping_order(env, monkeypatch):
    monkeypatch.setenv("RAG_EMBED_MODELS", PLAN)
    env.store.dense = {"code_minilm": [_hit("p1", 0.9)], "code_bge": []}
    r = env.client.post("/search", json={"query": "config",
                                         "models": ["bge", "minilm", "bge"]},
                        headers=HEADERS)
    assert r.status_code == 200
    body = r.json()
    assert body["models"] == ["bge", "minilm"]
    assert env.store.calls_to("dense_search") == [("code_bge",), ("code_minilm",)]


def test_search_tenant_dimension_mismatch_uses_tenant_collection(env, monkeypatch):
    monkeypatch.setattr(config, "TENANT_ISOLATION", True)
    monkeypatch.setattr(config, "EMBED_DIM", 8)
    monkeypatch.setattr(search_svc.tenant, "principal_collections",
                        lambda principal: [("tenant_team-a", "tenant_team-a_lex")])
    collection = "tenant_team-a"
    env.store.errors[("dense_search", collection)] = QdrantError(
        "POST", f"/collections/{collection}/points/search", 400,
        "Wrong input: Vector dimension 4 doesn't match collection vector dimension 12")
    env.store.info[collection] = {"result": {"config": {"params": {
        "vectors": {"size": 12, "distance": "Cosine"}}}}}
    r = env.client.post("/search", json={"query": "config", "hybrid": False},
                        headers=HEADERS)
    assert r.status_code == 409
    detail = r.json()["detail"]
    assert config.EMBED_MODEL in detail
    assert "planned model dimension=8" in detail
    assert f"collection={collection}" in detail
    assert "actual collection dimension=12" in detail
    assert env.store.calls_to("dense_search") == [(collection,)]
    assert env.store.calls_to("collection_info") == [(collection,)]


# ---------------- validation matrix ----------------

def test_search_both_params_is_400(env, monkeypatch):
    monkeypatch.setenv("RAG_EMBED_MODELS", PLAN)
    r = env.client.post("/search",
                        json={"query": "config", "model": "bge",
                              "models": ["minilm"]},
                        headers=HEADERS)
    assert r.status_code == 400
    # rejected before any embedding
    assert env.model_calls == []
    assert env.store.calls == []


def test_search_model_with_tenant_isolation_is_400(env, monkeypatch):
    monkeypatch.setattr(config, "TENANT_ISOLATION", True)
    r = env.client.post("/search", json={"query": "config", "model": "bge"},
                        headers=HEADERS)
    assert r.status_code == 400
    assert "tenant isolation" in r.json()["detail"]
    # the same for models
    r = env.client.post("/search", json={"query": "config", "models": ["bge"]},
                        headers=HEADERS)
    assert r.status_code == 400
    assert "tenant isolation" in r.json()["detail"]
    assert env.model_calls == []


def test_search_openai_multi_plan_is_400(env, monkeypatch):
    monkeypatch.setenv("RAG_EMBED_MODELS", PLAN)
    monkeypatch.setenv("RAG_EMBED_PROVIDER", "openai")
    r = env.client.post("/search", json={"query": "config", "model": "bge"},
                        headers=HEADERS)
    assert r.status_code == 400
    assert "fastembed" in r.json()["detail"]
    assert env.model_calls == []


def test_search_openai_single_plan_is_allowed(env, monkeypatch):
    # the restriction is the multi-entry plan: one entry works with any
    # backend (the openai provider serves its configured model)
    monkeypatch.setenv("RAG_EMBED_MODELS",
                       json.dumps([{"name": "solo", "model": "m-solo", "dim": 8}]))
    monkeypatch.setenv("RAG_EMBED_PROVIDER", "openai")
    env.store.dense = {"code_solo": [_hit("p1", 0.9)]}
    r = env.client.post("/search", json={"query": "config", "model": "solo"},
                        headers=HEADERS)
    assert r.status_code == 200
    assert r.json()["model"] == "solo"
    assert env.store.calls_to("dense_search") == [("code_solo",)]


# ---------------- query cache ----------------

def test_search_cache_isolated_per_model(env, monkeypatch):
    monkeypatch.setenv("RAG_EMBED_MODELS", PLAN)
    monkeypatch.setattr(settings, "SEARCH_CACHE_TTL", 300.0)
    env.store.dense = {
        "code_minilm": [_hit("p-mini", 0.9)],
        "code_bge": [_hit("p-bge", 0.9)],
    }
    r1 = env.client.post("/search", json={"query": "q", "model": "minilm"},
                         headers=HEADERS)
    assert r1.json()["results"][0]["id"] == "p-mini"
    r2 = env.client.post("/search", json={"query": "q", "model": "bge"},
                         headers=HEADERS)
    # no cross-talk: bge gets its own hits, not the cached minilm answer
    assert r2.json()["results"][0]["id"] == "p-bge"
    assert len(env.store.calls_to("dense_search")) == 2
    # minilm again: served from the cache (no third query), own result
    r3 = env.client.post("/search", json={"query": "q", "model": "minilm"},
                         headers=HEADERS)
    assert r3.json()["results"][0]["id"] == "p-mini"
    assert r3.json()["model"] == "minilm"
    assert len(env.store.calls_to("dense_search")) == 2


# ---------------- /status embed_models section ----------------

def test_status_embed_models_section(env, monkeypatch):
    monkeypatch.setenv("RAG_EMBED_MODELS", PLAN)
    env.store.info = {
        config.COLLECTION: {"result": {"points_count": 10, "indexed": True}},
        "code_minilm": {"result": {"points_count": 7, "indexed": True}},
        "code_bge": {"result": {"points_count": 3, "indexed": True}},
    }
    r = env.client.post("/status", headers=HEADERS)
    assert r.status_code == 200
    body = r.json()
    section = body["embed_models"]
    assert section["default"] == "minilm"
    by_name = {e["name"]: e for e in section["entries"]}
    assert by_name["minilm"] == {"name": "minilm", "model": "m-mini",
                                 "dim": 384, "collection": "code_minilm",
                                 "default": True, "points": 7}
    assert by_name["bge"] == {"name": "bge", "model": "m-bge", "dim": 768,
                              "collection": "code_bge", "default": False,
                              "points": 3}
    # existing fields keep their meaning
    assert body["collection"] == config.COLLECTION
    assert body["points"] == 10


def test_status_embed_models_survives_counting_failure(env, monkeypatch):
    monkeypatch.setenv("RAG_EMBED_MODELS", PLAN)
    env.store.info = {
        config.COLLECTION: {"result": {"points_count": 10, "indexed": True}},
        "code_minilm": {"result": {"points_count": 7, "indexed": True}},
        # code_bge is absent: collection_info raises -> points null
    }
    r = env.client.post("/status", headers=HEADERS)
    assert r.status_code == 200  # the section never breaks the status
    section = r.json()["embed_models"]
    by_name = {e["name"]: e for e in section["entries"]}
    assert by_name["bge"]["points"] is None  # a missing count is null, not zero
    assert by_name["minilm"]["points"] == 7


def test_status_embed_models_broken_plan_is_an_empty_section(env, monkeypatch):
    monkeypatch.setenv("RAG_EMBED_MODELS", "[broken")
    env.store.info = {config.COLLECTION: {"result": {"points_count": 1,
                                                     "indexed": True}}}
    r = env.client.post("/status", headers=HEADERS)
    assert r.status_code == 200
    assert r.json()["embed_models"] == {"default": None, "entries": []}


def test_status_embed_models_single_entry_is_the_default(env):
    # no RAG_EMBED_MODELS: the section reports the historical single entry
    env.store.info = {config.COLLECTION: {"result": {"points_count": 5,
                                                     "indexed": True}}}
    r = env.client.post("/status", headers=HEADERS)
    assert r.status_code == 200
    section = r.json()["embed_models"]
    assert section["default"] == "default"
    assert len(section["entries"]) == 1
    assert section["entries"][0]["collection"] == config.COLLECTION
    assert section["entries"][0]["points"] == 5


# ---------------- deps.get_model ----------------

def test_get_model_default_is_the_lazy_singleton(monkeypatch):
    calls: list = []

    def fake_provider(model_name=None, dim=None):
        calls.append((model_name, dim))
        return FakeModel()

    monkeypatch.setattr("rag.providers.get_embedding_provider", fake_provider)
    monkeypatch.setattr(deps, "_model", None)
    model = deps.get_model()
    # the same cached instance on every call, the provider created once
    assert model is deps.get_model()
    assert calls == [(None, None)]  # the provider resolves config.EMBED_MODEL itself


def test_get_model_named_resolves_the_plan_entry(monkeypatch):
    monkeypatch.setenv("RAG_EMBED_MODELS", PLAN)
    calls: list = []

    def fake_provider(model_name=None, dim=None):
        calls.append((model_name, dim))
        return FakeModel()

    monkeypatch.setattr("rag.providers.get_embedding_provider", fake_provider)
    deps.get_model("bge")
    # the entry's model string and dim go to the provider
    assert calls == [("m-bge", 768)]
    # an unknown name: a clear error listing the known names
    with pytest.raises(ValueError) as excinfo:
        deps.get_model("nope")
    message = str(excinfo.value)
    assert "nope" in message
    assert "minilm" in message and "bge" in message