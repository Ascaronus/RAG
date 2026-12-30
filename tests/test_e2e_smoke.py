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

TB-59 phase 1 additions: scoped keys reach the store with their forced
kb/source/repo clauses, an explicit out-of-scope filter is a 403 before any
embedding, /status carries the acl section and scopes the facet calls, the
lexical channel receives the same scoped filter, the query cache is isolated
per principal, and history points outside the key scope are filtered out.
"""
import json

import pytest
from fastapi.testclient import TestClient

from rag import acl, config, control, events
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
    # TB-63: the default history scope clause (exclude history points) rides along
    assert flt == {"must": [
        {"key": "source", "match": {"any": ["git"]}},
        {"must_not": {"key": "is_history", "match": {"value": True}}},
    ]}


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
        {"must_not": {"key": "is_history", "match": {"value": True}}},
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
        {"must_not": {"key": "is_history", "match": {"value": True}}},
        {"key": "token_count", "range": {"lte": 500}},
    ]}


def test_search_repo_allowlist_applies_without_repo_filter(client, store, monkeypatch):
    monkeypatch.setattr(settings, "RAG_REPOS", ["org/allowed"])
    r = client.post("/search", json={"query": "config"}, headers=HEADERS)
    assert r.status_code == 200
    _coll, _vec, flt, _limit = _call(store, "dense_search")
    # the allow-list applies to git points only: external sources survive;
    # the TB-63 default history scope clause follows it
    assert flt == {"must": [{"should": [
        {"key": "repo", "match": {"any": ["org/allowed"]}},
        {"must_not": {"key": "source", "match": {"value": "git"}}},
    ]}, {"must_not": {"key": "is_history", "match": {"value": True}}}]}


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
        "kb": {"result": {"hits": [{"value": "team-a", "count": 4},
                                   {"value": "team-b", "count": 3}]}},
    }
    r = client.post("/status", headers=HEADERS)
    assert r.status_code == 200
    body = r.json()
    assert body["collection"] == config.COLLECTION
    assert body["points"] == 42
    assert body["by_repo"] == {"org/repo": 5}
    assert body["by_source"] == {"git": 5, "youtrack": 2}
    # additive kb facet section: the same name -> count shape as by_source
    assert body["by_kb"] == {"team-a": 4, "team-b": 3}
    # contract: by_kb sits right after by_source in the response
    keys = list(body)
    assert keys.index("by_kb") == keys.index("by_source") + 1
    assert body["lexical"]["enabled"] is False
    assert body["search"]["rerank_mode"] == "none"
    # no state file in the isolated tmp_path: missing measurement, not zero
    assert body["sources"] is None


def test_status_by_kb_without_kb_points_is_empty_not_null(client, store):
    """An old collection without kb values: the facet succeeds with zero hits,
    so the section is an empty dict -- never null (null means the facet failed)."""
    r = client.post("/status", headers=HEADERS)
    assert r.status_code == 200
    assert r.json()["by_kb"] == {}


def test_status_by_kb_filters_empty_values(client, store):
    """An empty kb value must never surface as a "" key in the section."""
    store.facets = {"kb": {"result": {"hits": [{"value": "", "count": 3},
                                               {"value": "team-a", "count": 2}]}}}
    r = client.post("/status", headers=HEADERS)
    assert r.status_code == 200
    assert r.json()["by_kb"] == {"team-a": 2}


def test_status_facet_failure_degrades_to_null(client, store):
    store.errors["facet"] = QdrantError(
        "POST", f"/collections/{config.COLLECTION}/facet", 404, "bad request")
    r = client.post("/status", headers=HEADERS)
    assert r.status_code == 200  # facets are not critical: status must not fail
    body = r.json()
    assert body["by_repo"] is None
    assert body["by_kb"] is None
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


# ---------------- TB-63: history filters at the HTTP edge --------------------------

HIST_OFF = {"must_not": {"key": "is_history", "match": {"value": True}}}
HIST_ON = {"key": "is_history", "match": {"value": True}}


def test_search_default_filter_excludes_history_points(client, store):
    """No filters at all: the store still receives the must_not is_history clause."""
    r = client.post("/search", json={"query": "config"}, headers=HEADERS)
    assert r.status_code == 200
    _coll, _vec, flt, _limit = _call(store, "dense_search")
    assert flt == {"must": [HIST_OFF]}


def test_search_history_scope_filters_reach_store(client, store):
    # "current" is the same as absent; "history" flips the clause to must;
    # "all" drops the history clause entirely
    r = client.post("/search",
                    json={"query": "q", "filters": {"history": "current"}},
                    headers=HEADERS)
    assert r.status_code == 200
    _coll, _vec, flt, _limit = _call(store, "dense_search")
    assert flt == {"must": [HIST_OFF]}

    r = client.post("/search",
                    json={"query": "q", "filters": {"history": "history"}},
                    headers=HEADERS)
    assert r.status_code == 200
    _coll, _vec, flt, _limit = _call(store, "dense_search")
    assert flt == {"must": [HIST_ON]}

    r = client.post("/search",
                    json={"query": "q", "filters": {"history": "all"}},
                    headers=HEADERS)
    assert r.status_code == 200
    _coll, _vec, flt, _limit = _call(store, "dense_search")
    assert flt is None or not any(
        c.get("key") == "is_history" or "must_not" in c for c in (flt.get("must") or []))


def test_search_commit_branch_date_filters_reach_store(client, store):
    r = client.post("/search", json={"query": "q", "filters": {
        "history": "history", "commit": "abc123", "branch": "main",
        "date_from": 100, "date_to": 200}}, headers=HEADERS)
    assert r.status_code == 200
    _coll, _vec, flt, _limit = _call(store, "dense_search")
    assert flt["must"] == [
        HIST_ON,
        {"key": "commit", "match": {"any": ["abc123"]}},
        {"key": "branch", "match": {"any": ["main"]}},
        {"key": "commit_ts", "range": {"gte": 100, "lte": 200}},
    ]


def test_search_invalid_history_value_is_400(client, store):
    r = client.post("/search",
                    json={"query": "q", "filters": {"history": "bogus"}},
                    headers=HEADERS)
    assert r.status_code == 400
    assert "history" in r.json()["detail"]
    assert store.calls == []  # validation happens before any store I/O


def test_search_invalid_date_bounds_are_400(client, store):
    r = client.post("/search",
                    json={"query": "q", "filters": {"date_from": "x"}},
                    headers=HEADERS)
    assert r.status_code == 400
    assert "date_from" in r.json()["detail"]
    r = client.post("/search",
                    json={"query": "q", "filters": {"date_to": "x"}},
                    headers=HEADERS)
    assert r.status_code == 400
    assert "date_to" in r.json()["detail"]
    r = client.post("/search",
                    json={"query": "q", "filters": {"updated_from": "x"}},
                    headers=HEADERS)
    assert r.status_code == 400
    assert "updated_from" in r.json()["detail"]
    r = client.post("/search",
                    json={"query": "q", "filters": {"updated_to": "x"}},
                    headers=HEADERS)
    assert r.status_code == 400
    assert "updated_to" in r.json()["detail"]
    assert store.calls == []


def test_search_new_filter_keys_reach_store(client, store):
    # space/title/url and the external update window ride the same build_filter
    r = client.post("/search", json={"query": "q", "filters": {
        "space": "PROJ", "title": "reset", "url": "https://x.example/y",
        "updated_from": 10, "updated_to": 20}}, headers=HEADERS)
    assert r.status_code == 200
    _coll, _vec, flt, _limit = _call(store, "dense_search")
    assert flt["must"] == [
        {"key": "space", "match": {"any": ["PROJ"]}},
        {"key": "title", "match": {"text": "reset"}},
        {"key": "url", "match": {"any": ["https://x.example/y"]}},
        HIST_OFF,
        {"key": "updated_ts", "range": {"gte": 10, "lte": 20}},
    ]


def test_search_hit_carries_branch_and_is_history(client, store):
    """Additive hit fields: a history point surfaces branch and is_history."""
    hit = _hit("h1")
    hit["payload"]["is_history"] = True
    hit["payload"]["branch"] = "main"
    hit["payload"]["commit_ts"] = 1600000000
    store.hits = [hit]
    r = client.post("/search", json={"query": "config", "filters": {"history": "history"}},
                    headers=HEADERS)
    assert r.status_code == 200
    item = r.json()["results"][0]
    assert item["is_history"] is True
    assert item["branch"] == "main"


def test_status_history_section(client, store, monkeypatch):
    """/status carries the additive history section: enabled flag + point count."""
    monkeypatch.setattr(settings, "HISTORY_ENABLED", True)
    store.count_response = {"result": {"count": 7}}
    r = client.post("/status", headers=HEADERS)
    assert r.status_code == 200
    body = r.json()
    assert "history" in body
    assert body["history"]["enabled"] is True
    assert body["history"]["points"] == 7


def test_status_history_points_null_on_count_failure(client, store, monkeypatch):
    """A counting failure degrades the section to null, the status stays 200."""
    monkeypatch.setattr(settings, "HISTORY_ENABLED", False)
    store.errors["count"] = QdrantError(
        "POST", f"/collections/{config.COLLECTION}/points/count", 503, "down")
    r = client.post("/status", headers=HEADERS)
    assert r.status_code == 200
    body = r.json()
    assert body["history"]["enabled"] is False
    assert body["history"]["points"] is None


# ---------------- TB-59: scoped keys at the HTTP edge -------------------------------

SCOPED_KEY = "scoped-key-alpha"
SCOPED_HEADERS = {"x-api-key": SCOPED_KEY}


def _acl_file(tmp_path, entries):
    """Write an ACL file with the given entries and return its path."""
    path = tmp_path / "acl.json"
    path.write_text(json.dumps({"version": 1, "keys": entries}), encoding="utf-8")
    return str(path)


def _wire_store(monkeypatch, fake):
    """Point every STORE binding at ``fake`` (the client fixture did it once)."""
    monkeypatch.setattr(deps, "STORE", fake)
    monkeypatch.setattr(lexical_channel, "STORE", fake)
    monkeypatch.setattr(results, "STORE", fake)


class CountingModel:
    """Embedding stub with a call counter: proves 403 happens before embedding."""

    def __init__(self):
        self.calls = 0

    def embed(self, batch):
        self.calls += 1
        return [[0.25] * 4 for _ in batch]


class FacetRecordingStore(FakeStore):
    """FakeStore that also records the flt argument of every facet call."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.facet_flts: list[tuple[str, dict | None]] = []

    def facet(self, collection, key, flt=None, exact=True, limit=20):
        self.facet_flts.append((key, flt))
        return super().facet(collection, key, flt, exact, limit)


class KbRoutingStore(FakeStore):
    """Returns hits that depend on the forced kb clause of the filter.

    Used to prove the query cache is isolated per principal: each scoped key
    must get its own hits back, never another key's cached result.
    """

    def dense_search(self, collection, vector, flt=None, limit=10, with_payload=True):
        self._dispatch("dense_search", collection, [float(x) for x in vector], flt, limit)
        kb = None
        for clause in (flt or {}).get("must", []):
            if clause.get("key") == "kb" and "match" in clause:
                kb = clause["match"]["any"][0]
        if kb is None:
            return {"result": [_hit("p-all", "src/all.py", "org/all")]}
        return {"result": [_hit(f"p-{kb}", f"src/{kb}.py", f"org/{kb}")]}


def _payload_matches(payload: dict, flt: dict | None) -> bool:
    """Minimal Qdrant-like evaluation of the must clauses build_filter emits."""
    for clause in (flt or {}).get("must", []):
        if "must_not" in clause:
            c = clause["must_not"]
            if payload.get(c["key"]) == c["match"]["value"]:
                return False
        elif "key" in clause:
            match = clause.get("match", {})
            if "any" in match and payload.get(clause["key"]) not in match["any"]:
                return False
            if "value" in match and payload.get(clause["key"]) != match["value"]:
                return False
    return True


class PayloadFilteringStore(FakeStore):
    """Applies the received filter to the canned points, like Qdrant would."""

    def dense_search(self, collection, vector, flt=None, limit=10, with_payload=True):
        self._dispatch("dense_search", collection, [float(x) for x in vector], flt, limit)
        return {"result": [h for h in self.hits if _payload_matches(h["payload"], flt)]}


def _hist_hit(pid: str, kb: str, is_history: bool) -> dict:
    """A point with the access fields the scope filter checks."""
    hit = _hit(pid, path=f"{'hist' if is_history else 'src'}/{pid}.py")
    hit["payload"]["kb"] = kb
    hit["payload"]["is_history"] = is_history
    return hit


def test_search_scoped_key_forces_scope_clauses_to_store(client, store, tmp_path, monkeypatch):
    path = _acl_file(tmp_path, [
        {"name": "alpha", "key": SCOPED_KEY, "kb": ["team-a"], "repo": ["org/repo"]},
    ])
    monkeypatch.setattr(deps, "ACL_STORE", acl.build_store({KEY}, path))
    store.hits = [_hit()]
    r = client.post("/search", json={"query": "config"}, headers=SCOPED_HEADERS)
    assert r.status_code == 200
    _coll, _vec, flt, _limit = _call(store, "dense_search")
    # the forced clauses come first (kb, then repo: source is unrestricted)
    assert flt == {"must": [
        {"key": "kb", "match": {"any": ["team-a"]}},
        {"key": "repo", "match": {"any": ["org/repo"]}},
        HIST_OFF,
    ]}


def test_search_out_of_scope_filter_is_403_before_embedding(client, store, tmp_path, monkeypatch):
    path = _acl_file(tmp_path, [
        {"name": "alpha", "key": SCOPED_KEY, "kb": ["team-a"]},
    ])
    monkeypatch.setattr(deps, "ACL_STORE", acl.build_store({KEY}, path))
    model = CountingModel()
    monkeypatch.setattr(deps, "get_model", lambda: model)
    r = client.post("/search",
                    json={"query": "config", "filters": {"kb": "team-b"}},
                    headers=SCOPED_HEADERS)
    assert r.status_code == 403
    assert "team-b" in r.json()["detail"]
    # the scope boundary is checked before any embedding and any store I/O
    assert model.calls == 0
    assert not any(method == "dense_search" for method, _ in store.calls)
    # the failure is journaled like any other search failure
    events_list = events.read_events("api")
    search_events = [e for e in events_list if e.get("type") == "search"]
    assert search_events and search_events[-1]["ok"] is False


@pytest.mark.parametrize("dim,value", [
    ("source", "youtrack"), ("repo", "org/other"),
])
def test_search_out_of_scope_list_filter_is_403(client, store, tmp_path, monkeypatch, dim, value):
    path = _acl_file(tmp_path, [
        {"name": "alpha", "key": SCOPED_KEY, "kb": ["team-a"],
         "source": ["git"], "repo": ["org/repo"]},
    ])
    monkeypatch.setattr(deps, "ACL_STORE", acl.build_store({KEY}, path))
    model = CountingModel()
    monkeypatch.setattr(deps, "get_model", lambda: model)
    r = client.post("/search",
                    json={"query": "config", "filters": {dim: [value]}},
                    headers=SCOPED_HEADERS)
    assert r.status_code == 403
    assert model.calls == 0


def test_search_unscoped_key_unchanged_with_acl_store_present(client, store, tmp_path, monkeypatch):
    # the env key keeps working exactly as before, even when a file is loaded
    path = _acl_file(tmp_path, [
        {"name": "alpha", "key": SCOPED_KEY, "kb": ["team-a"]},
    ])
    monkeypatch.setattr(deps, "ACL_STORE", acl.build_store({KEY}, path))
    r = client.post("/search",
                    json={"query": "config", "filters": {"kb": "team-b"}},
                    headers=HEADERS)
    assert r.status_code == 200
    _coll, _vec, flt, _limit = _call(store, "dense_search")
    # no forced clauses: only the user's own filter and the history scope
    assert flt == {"must": [
        {"key": "kb", "match": {"any": ["team-b"]}},
        HIST_OFF,
    ]}


def test_status_acl_section_env_only_store(client, store):
    """Without an ACL file: disabled, one env key, listed as unscoped."""
    r = client.post("/status", headers=HEADERS)
    assert r.status_code == 200
    body = r.json()
    assert body["acl"] == {
        "enabled": False,
        "keys": 1,
        "unscoped": [acl.env_principal_name(KEY)],
        "scoped": [],
    }


def test_status_acl_section_with_file_and_secrets_never_leak(client, store, tmp_path, monkeypatch):
    path = _acl_file(tmp_path, [
        {"name": "alpha", "key": SCOPED_KEY, "kb": ["team-a"]},
        {"name": "full", "key": "scoped-key-full"},
    ])
    monkeypatch.setattr(deps, "ACL_STORE", acl.build_store({KEY}, path))
    r = client.post("/status", headers=HEADERS)
    assert r.status_code == 200
    acl_section = r.json()["acl"]
    assert acl_section["enabled"] is True
    assert acl_section["keys"] == 3  # env key + two file entries
    # only names: the unscoped ones are the env key and the scope-less file key
    assert sorted(acl_section["unscoped"]) == sorted([
        acl.env_principal_name(KEY), "full"])
    text = r.text
    assert SCOPED_KEY not in text
    assert "scoped-key-full" not in text


def test_status_facets_receive_scope_filter_for_scoped_key(client, store, tmp_path, monkeypatch):
    fake = FacetRecordingStore()
    _wire_store(monkeypatch, fake)
    path = _acl_file(tmp_path, [
        {"name": "alpha", "key": SCOPED_KEY, "source": ["youtrack"]},
    ])
    monkeypatch.setattr(deps, "ACL_STORE", acl.build_store({KEY}, path))
    scope = {"must": [{"key": "source", "match": {"any": ["youtrack"]}}]}
    r = client.post("/status", headers=SCOPED_HEADERS)
    assert r.status_code == 200
    assert fake.facet_flts[:3] == [("repo", scope), ("source", scope), ("kb", scope)]
    # the unscoped env key still gets flt=None (the pre-TB-59 behaviour)
    r = client.post("/status", headers=HEADERS)
    assert r.status_code == 200
    assert fake.facet_flts[3:] == [("repo", None), ("source", None), ("kb", None)]


def test_search_lexical_channel_receives_same_scope_filter(client, store, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "LEX_ENABLED", True)
    monkeypatch.setattr(lexical_channel, "lex_available", lambda: True)
    path = _acl_file(tmp_path, [
        {"name": "alpha", "key": SCOPED_KEY, "kb": ["team-a"], "repo": ["org/repo"]},
    ])
    monkeypatch.setattr(deps, "ACL_STORE", acl.build_store({KEY}, path))
    r = client.post("/search",
                    json={"query": "config", "hybrid": True},
                    headers=SCOPED_HEADERS)
    assert r.status_code == 200
    _coll, lex_flt, _limit = _call(store, "sparse_search")
    _dcoll, _vec, dense_flt, _dlimit = _call(store, "dense_search")
    # one code path: the lexical channel gets the very same scoped filter
    assert lex_flt == dense_flt
    assert lex_flt == {"must": [
        {"key": "kb", "match": {"any": ["team-a"]}},
        {"key": "repo", "match": {"any": ["org/repo"]}},
        HIST_OFF,
    ]}


def test_search_cache_is_isolated_per_principal(client, store, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "SEARCH_CACHE_TTL", 300.0)
    fake = KbRoutingStore()
    _wire_store(monkeypatch, fake)
    path = _acl_file(tmp_path, [
        {"name": "alpha", "key": "key-alpha", "kb": ["alpha"]},
        {"name": "beta", "key": "key-beta", "kb": ["beta"]},
    ])
    monkeypatch.setattr(deps, "ACL_STORE", acl.build_store({KEY}, path))

    def dense_calls():
        return [m for m, _ in fake.calls if m == "dense_search"]

    r1 = client.post("/search", json={"query": "q"},
                     headers={"x-api-key": "key-alpha"})
    assert r1.status_code == 200
    assert r1.json()["results"][0]["id"] == "p-alpha"
    r2 = client.post("/search", json={"query": "q"},
                     headers={"x-api-key": "key-beta"})
    assert r2.status_code == 200
    # no cross-talk: beta gets its own hits, not alpha's cached result
    assert r2.json()["results"][0]["id"] == "p-beta"
    assert len(dense_calls()) == 2
    # alpha again: served from the cache (no third dense call), own result
    r3 = client.post("/search", json={"query": "q"},
                     headers={"x-api-key": "key-alpha"})
    assert r3.json()["results"][0]["id"] == "p-alpha"
    assert len(dense_calls()) == 2
    # the unscoped env key has its own cache entry: the full-corpus hit
    r4 = client.post("/search", json={"query": "q"}, headers=HEADERS)
    assert r4.json()["results"][0]["id"] == "p-all"
    assert len(dense_calls()) == 3


def test_search_history_points_outside_scope_are_filtered(client, store, tmp_path, monkeypatch):
    """TB-63 integration: history points carry the same access fields, so the
    scope filter drops the foreign ones without any special history logic."""
    fake = PayloadFilteringStore()
    fake.hits = [
        _hist_hit("h-own-history", "team-a", True),    # in scope, history
        _hist_hit("h-foreign-history", "team-b", True),  # foreign kb
        _hist_hit("h-own-current", "team-a", False),    # in scope, current
        _hist_hit("h-foreign-current", "team-b", False),  # foreign kb
    ]
    _wire_store(monkeypatch, fake)
    path = _acl_file(tmp_path, [
        {"name": "alpha", "key": SCOPED_KEY, "kb": ["team-a"]},
    ])
    monkeypatch.setattr(deps, "ACL_STORE", acl.build_store({KEY}, path))

    r = client.post("/search",
                    json={"query": "q", "filters": {"history": "history"}},
                    headers=SCOPED_HEADERS)
    assert r.status_code == 200
    _coll, _vec, flt, _limit = _call(fake, "dense_search")
    # the scope clause plus the history-only clause, no must_not is_history
    assert flt == {"must": [
        {"key": "kb", "match": {"any": ["team-a"]}},
        {"key": "is_history", "match": {"value": True}},
    ]}
    assert [item["id"] for item in r.json()["results"]] == ["h-own-history"]

    # "all" drops the history clause but keeps the scope: both own points
    r = client.post("/search",
                    json={"query": "q", "filters": {"history": "all"}},
                    headers=SCOPED_HEADERS)
    assert r.status_code == 200
    _coll, _vec, flt, _limit = _call(fake, "dense_search")
    assert flt == {"must": [{"key": "kb", "match": {"any": ["team-a"]}}]}
    assert sorted(item["id"] for item in r.json()["results"]) == [
        "h-own-current", "h-own-history"]