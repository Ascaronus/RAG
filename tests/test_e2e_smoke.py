"""End-to-end integration smoke: the full HTTP stack over a fake store.

Every request goes through the real FastAPI app (``rag.api.main``), the real
route handlers, the real auth check, the real filter builder, the real RRF /
budget pipeline and the real journaling. Only the edges are faked:

- ``deps.STORE`` (and the name-bound copies in ``lexical_channel`` /
  ``results``) is a ``FakeStore`` that records calls and replays canned
  answers - no Qdrant, no network;
- ``deps.get_model`` returns a deterministic fake embedding model - no
  fastembed download;
- every side-effect directory (event journal, control plane, link graph,
  freshness state) is redirected into ``tmp_path``.

The tests are deterministic: no sleeps, no clocks beyond fixed ISO stamps in
the fake state files, no environment beyond the dummies conftest.py sets.
"""
import json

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


# ---------------- fakes ----------------------------------------------------------

class FakeStore:
    """``VectorStore`` stand-in: records every call, replays canned answers.

    ``errors`` maps a method name to an exception the method raises before
    recording the call - the shape a real Qdrant outage takes.
    """

    def __init__(self, hits=None, info=None, facets=None, count_response=None,
                 errors=None):
        self.calls: list[tuple[str, tuple]] = []
        self.hits = hits or []
        self.info = (info if info is not None
                     else {"result": {"points_count": 42, "indexed": True}})
        self.facets = facets or {}
        self.count_response = count_response or {"result": {"count": 0}}
        self.errors = errors or {}

    def _dispatch(self, name, *args):
        if name in self.errors:
            raise self.errors[name]
        self.calls.append((name, args))

    def collection_info(self, collection):
        self._dispatch("collection_info", collection)
        return self.info

    def dense_search(self, collection, vector, flt=None, limit=10, with_payload=True):
        self._dispatch("dense_search", collection, [float(x) for x in vector], flt, limit)
        return {"result": self.hits}

    def sparse_search(self, collection, vector, flt=None, limit=10, with_payload=True):
        self._dispatch("sparse_search", collection, flt, limit)
        return {"result": []}

    def get_points(self, collection, ids, with_payload=None):
        self._dispatch("get_points", collection, list(ids))
        return {"result": []}

    def facet(self, collection, key, flt=None, exact=True, limit=20):
        self._dispatch("facet", collection, key)
        return self.facets.get(key, {"result": {"hits": []}})

    def count(self, collection, flt=None):
        self._dispatch("count", collection)
        return self.count_response


class FakeModel:
    """Embedding stub: one deterministic vector per query, no download."""

    def embed(self, batch):
        return [[0.25] * 4 for _ in batch]


def _hit(pid="p1", path="src/app.py", repo="org/repo", text="def f():\n    return 1\n"):
    """A dense_search hit in the Qdrant response shape."""
    return {"id": pid, "score": 0.9, "payload": {
        "text": text, "path": path, "repo": repo, "source": "git",
        "kind": "code", "commit": "abc123", "url": "https://example.com/x",
        "title": "app", "chunk": 0, "token_count": 10}}


def _entry(attempt: str, result: str, documents=None) -> dict:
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


def _call(fake: FakeStore, name: str) -> tuple:
    """The recorded args of the last call to ``name``."""
    matches = [args for method, args in fake.calls if method == name]
    assert matches, f"no {name} call was recorded"
    return matches[-1]


# ---------------- fixtures -------------------------------------------------------

@pytest.fixture
def store():
    return FakeStore()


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
    # side-effect directories into tmp_path
    monkeypatch.setattr(events, "EVENTS_DIR", tmp_path / "events")
    monkeypatch.setattr(control, "CONTROL_DIR", tmp_path / "control")
    monkeypatch.setattr(graph_store, "REPOS_DIR", tmp_path / "repos")
    monkeypatch.setattr(freshness, "STATE_PATH", tmp_path / "state.json")
    # no cross-test state in the process caches
    search_svc.cache_clear()
    search_svc._reset_graph_cache()
    return TestClient(app)


# ---------------- GET /health ----------------------------------------------------

def test_health_ok_when_store_alive(client, store):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["qdrant"] == "ok"
    assert ("collection_info", (config.COLLECTION,)) in store.calls


def test_health_503_when_store_fails(client, store):
    store.errors["collection_info"] = QdrantError(
        "GET", f"/collections/{config.COLLECTION}", 503, "service unavailable")
    r = client.get("/health")
    assert r.status_code == 503
    assert "qdrant" in r.json()["detail"].lower()


# ---------------- POST /search ----------------------------------------------------

def test_search_returns_ranked_results(client, store):
    store.hits = [_hit("p1", "src/a.py"), _hit("p2", "src/b.py")]
    r = client.post("/search", json={"query": "config"}, headers=HEADERS)
    assert r.status_code == 200
    body = r.json()
    assert body["query"] == "config"
    assert len(body["results"]) == 2
    assert body["results"][0]["rank"] == 1
    assert body["results"][0]["id"] == "p1"
    assert body["results"][0]["path"] == "src/a.py"
    assert body["dense_hits"] == 2
    assert body["tokens"] > 0
    assert len(body["request_id"]) == 12


def test_search_empty_index_returns_200_with_empty_list(client, store):
    store.hits = []
    r = client.post("/search", json={"query": "config"}, headers=HEADERS)
    assert r.status_code == 200
    body = r.json()
    assert body["results"] == []
    assert body["tokens"] == 0


def test_search_source_filter_reaches_store(client, store):
    r = client.post("/search",
                    json={"query": "config", "filters": {"source": "git"}},
                    headers=HEADERS)
    assert r.status_code == 200
    _coll, _vec, flt, _limit = _call(store, "dense_search")
    assert flt == {"must": [{"key": "source", "match": {"any": ["git"]}}]}


def test_search_kind_and_repo_filters_reach_store(client, store):
    r = client.post("/search",
                    json={"query": "config",
                          "filters": {"kind": "issue", "repo": "org/repo"}},
                    headers=HEADERS)
    assert r.status_code == 200
    _coll, _vec, flt, _limit = _call(store, "dense_search")
    assert flt == {"must": [
        {"key": "repo", "match": {"any": ["org/repo"]}},
        {"key": "kind", "match": {"any": ["issue"]}},
    ]}


def test_search_kb_path_prefix_max_tokens_filters_reach_store(client, store):
    r = client.post("/search",
                    json={"query": "config",
                          "filters": {"kb": "team-a", "path_prefix": "src/",
                                      "max_tokens": 500}},
                    headers=HEADERS)
    assert r.status_code == 200
    _coll, _vec, flt, _limit = _call(store, "dense_search")
    assert flt == {"must": [
        {"key": "path", "match": {"text": "src/"}},
        {"key": "kb", "match": {"any": ["team-a"]}},
        {"key": "token_count", "range": {"lte": 500}},
    ]}


def test_search_repo_allowlist_applies_without_repo_filter(client, store, monkeypatch):
    monkeypatch.setattr(settings, "RAG_REPOS", ["org/allowed"])
    r = client.post("/search", json={"query": "config"}, headers=HEADERS)
    assert r.status_code == 200
    _coll, _vec, flt, _limit = _call(store, "dense_search")
    # the allow-list applies to git points only: external sources survive
    assert flt == {"must": [{"should": [
        {"key": "repo", "match": {"any": ["org/allowed"]}},
        {"must_not": {"key": "source", "match": {"value": "git"}}},
    ]}]}


def test_search_store_error_maps_to_502(client, store):
    store.errors["dense_search"] = QdrantError(
        "POST", f"/collections/{config.COLLECTION}/points/search", 503,
        "service unavailable")
    r = client.post("/search", json={"query": "config"}, headers=HEADERS)
    assert r.status_code == 502
    detail = r.json()["detail"]
    assert "qdrant" in detail.lower()
    assert "503" in detail


def test_search_embedding_failure_maps_to_500(client, monkeypatch):
    def boom():
        raise RuntimeError("model not available")
    monkeypatch.setattr(deps, "get_model", boom)
    r = client.post("/search", json={"query": "config"}, headers=HEADERS)
    assert r.status_code == 500
    assert r.json()["detail"] == "embedding failed"


def test_search_requires_api_key(client, store):
    assert client.post("/search", json={"query": "config"}).status_code == 401
    assert client.post("/search", json={"query": "config"},
                       headers={"x-api-key": "wrong"}).status_code == 401
    assert store.calls == []  # auth fails before any store I/O


def test_search_blank_query_is_400(client, store):
    r = client.post("/search", json={"query": "   "}, headers=HEADERS)
    assert r.status_code == 400
    assert r.json()["detail"] == "query is empty"
    assert store.calls == []  # the validation happens before any store I/O


# ---------------- POST /status -----------------------------------------------------

def test_status_shape_with_fake_facets_and_counts(client, store):
    store.facets = {
        "repo": {"result": {"hits": [{"value": "org/repo", "count": 5}]}},
        "source": {"result": {"hits": [{"value": "git", "count": 5},
                                       {"value": "youtrack", "count": 2}]}},
    }
    r = client.post("/status", headers=HEADERS)
    assert r.status_code == 200
    body = r.json()
    assert body["collection"] == config.COLLECTION
    assert body["points"] == 42
    assert body["by_repo"] == {"org/repo": 5}
    assert body["by_source"] == {"git": 5, "youtrack": 2}
    assert body["lexical"]["enabled"] is False
    assert body["search"]["rerank_mode"] == "none"
    # no state file in the isolated tmp_path: missing measurement, not zero
    assert body["sources"] is None


def test_status_facet_failure_degrades_to_null(client, store):
    store.errors["facet"] = QdrantError(
        "POST", f"/collections/{config.COLLECTION}/facet", 404, "bad request")
    r = client.post("/status", headers=HEADERS)
    assert r.status_code == 200  # facets are not critical: status must not fail
    body = r.json()
    assert body["by_repo"] is None
    assert body["points"] == 42


def test_status_store_error_maps_to_502(client, store):
    store.errors["collection_info"] = QdrantError(
        "GET", f"/collections/{config.COLLECTION}", 404, "not found")
    r = client.post("/status", headers=HEADERS)
    assert r.status_code == 502
    assert "qdrant" in r.json()["detail"].lower()


def test_status_sources_merges_per_worker_state(client, store, tmp_path):
    # the client fixture points freshness.STATE_PATH at tmp_path/state.json;
    # the per-worker file next to it is merged by sources_summary (plan 46)
    (tmp_path / "state.json").write_text(json.dumps(
        {"owner/repo": _entry("2026-12-10T10:00:00Z", "ok", documents=5)}),
        encoding="utf-8")
    (tmp_path / "state.w1.json").write_text(json.dumps({
        # later than state.json: this entry wins the shared key
        "owner/repo": _entry("2026-12-10T11:00:00Z", "ok", documents=7),
        "youtrack:host": _entry("2026-12-10T10:30:00Z", "partial"),
    }), encoding="utf-8")
    r = client.post("/status", headers=HEADERS)
    assert r.status_code == 200
    sources = r.json()["sources"]
    assert set(sources) == {"owner/repo", "youtrack:host"}
    assert sources["owner/repo"]["last_attempt_at"] == "2026-12-10T11:00:00Z"
    assert sources["owner/repo"]["documents"] == 7
    assert sources["youtrack:host"]["last_attempt_result"] == "partial"
    assert sources["youtrack:host"]["last_success_at"] is None