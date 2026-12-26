"""Multi-provider /search through the real HTTP stack (offline).

The full FastAPI app over a fake store (the ``test_e2e_smoke`` pattern) plus
a local stub engine for the external provider: the default path keeps the
historical response byte-for-byte, an explicit selection or a non-local
default plan routes through the orchestrator, and the response reports the
routing (``providers`` section, per-hit ``provider``/``sources``).

The external provider is a real ``http_json`` adapter talking to a
``ThreadingHTTPServer`` on 127.0.0.1 — the shared HTTP client, the deadline
and the evidence rule are exercised, not mocked.
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from fastapi.testclient import TestClient

from rag import acl, control, events
from rag.api import deps, settings
from rag.api.main import app
from rag.api.services import freshness, lexical_channel, results
from rag.api.services import search as search_svc
from rag.indexer import graph_store
from rag.qdrant import QdrantError
from rag.retrieval import stats
from rag.retrieval.config import reset_cache as reset_plan_cache

# conftest.py sets RAG_API_KEYS to this value before any rag.* import
KEY = "test-key-do-not-use-123456"
HEADERS = {"x-api-key": KEY}


# ---------------- fakes (the e2e_smoke pattern) --------------------------------

class FakeStore:
    """``VectorStore`` stand-in: records every call, replays canned answers."""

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


def _hit(pid="p1", path="src/app.py", repo="org/repo", text="def f():\n    return 1\n",
         url=""):
    # url defaults to empty: two hits with the SAME url are the same document
    # and the cross-provider merge collapses them (one result per document,
    # like the local pipeline's one-chunk-per-document invariant)
    return {"id": pid, "score": 0.9, "payload": {
        "text": text, "path": path, "repo": repo, "source": "git",
        "kind": "code", "commit": "abc123", "url": url,
        "title": "app", "chunk": 0, "token_count": 10}}


# ---------------- the stub external engine ------------------------------------

class _Engine:
    """A ThreadingHTTPServer replaying a scripted /search answer."""

    def __init__(self):
        self.script: list = [(200, [])]
        self.requests: list[dict] = []
        self.hits = 0
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                outer.hits += 1
                outer.requests.append({"path": self.path})
                entry = outer.script[min(outer.hits - 1, len(outer.script) - 1)]
                status, payload = entry
                body = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, fmt, *args):
                pass

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever,
                                        daemon=True)
        self._thread.start()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def set_script(self, script):
        self.script = script
        self.hits = 0

    def stop(self):
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def engine():
    e = _Engine()
    yield e
    e.stop()


@pytest.fixture
def store():
    return FakeStore(hits=[_hit("p1", "src/a.py"), _hit("p2", "src/b.py")])


@pytest.fixture
def client(store, tmp_path, monkeypatch, engine):
    """The real app wired to the fake store, a fresh orchestrator state and
    isolated side-effect dirs. The plan env is left to each test (no env =
    the local-only default plan)."""
    monkeypatch.setattr(deps, "STORE", store)
    monkeypatch.setattr(lexical_channel, "STORE", store)
    monkeypatch.setattr(results, "STORE", store)
    monkeypatch.setattr(deps, "get_model", lambda: FakeModel())
    monkeypatch.setattr(settings, "LEX_ENABLED", False)
    monkeypatch.setattr(settings, "SEARCH_CACHE_TTL", 0.0)
    monkeypatch.setattr(settings, "RERANK_MODE", "none")
    monkeypatch.setattr(settings, "PATH_BONUS", 0.0)
    monkeypatch.setattr(settings, "JUNK_PATHS", [])
    monkeypatch.setattr(settings, "RAG_REPOS", [])
    monkeypatch.setattr(settings, "QUERY_EXPANSION", False)
    monkeypatch.setattr(events, "EVENTS_DIR", tmp_path / "events")
    monkeypatch.setattr(control, "CONTROL_DIR", tmp_path / "control")
    monkeypatch.setattr(graph_store, "REPOS_DIR", tmp_path / "repos")
    monkeypatch.setattr(freshness, "STATE_PATH", tmp_path / "state.json")
    search_svc.cache_clear()
    search_svc._reset_graph_cache()
    stats.reset()
    reset_plan_cache()
    orch = search_svc._RETRIEVAL_ORCH
    with orch._lock:
        orch._breaker.clear()
        orch._instances.clear()
    yield TestClient(app)
    reset_plan_cache()
    stats.reset()


class _NoopEngine:
    """A stand-in base_url for plans that declare no external engine."""
    base_url = "http://127.0.0.1:1"


def _use_plan(monkeypatch, engine, ext=True, defaults=None):
    """Point RAG_RETRIEVAL_PROVIDERS at local (+ the stub engine)."""
    entries = [{"name": "local", "kind": "local"}]
    if ext:
        entries.append({"name": "ext", "kind": "http_json", "config": {
            "base_url": engine.base_url,
            "policy": {"allow_http": True, "allowed_hosts": ["127.0.0.1"],
                       "retry_backoff_sec": [0.01],
                       "max_retry_after_sec": 0.1, "max_attempts": 2},
        }})
    payload: dict = {"providers": entries}
    if defaults is not None:
        payload["defaults"] = {"providers": defaults}
    monkeypatch.setenv("RAG_RETRIEVAL_PROVIDERS", json.dumps(payload))
    reset_plan_cache()


# ---------------- the default path is untouched -------------------------------

def test_default_path_has_no_providers_section(client, store):
    # no plan env at all: the local-only default, the historical shape
    r = client.post("/search", json={"query": "config"}, headers=HEADERS)
    assert r.status_code == 200
    body = r.json()
    assert "providers" not in body
    assert len(body["results"]) == 2
    assert body["results"][0]["id"] == "p1"
    assert "provider" not in body["results"][0]


def test_default_path_local_only_plan_is_still_local(client, store, monkeypatch):
    # an explicit local-only default plan: still the historical path
    _use_plan(monkeypatch, _NoopEngine, ext=False, defaults=["local"])
    r = client.post("/search", json={"query": "config"}, headers=HEADERS)
    assert r.status_code == 200
    assert "providers" not in r.json()


# ---------------- explicit selection -------------------------------------------

def test_explicit_local_selection_reports_routing(client, store, monkeypatch):
    _use_plan(monkeypatch, _NoopEngine, ext=False)
    r = client.post("/search", json={"query": "config", "providers": ["local"]},
                    headers=HEADERS)
    assert r.status_code == 200
    body = r.json()
    section = body["providers"]
    assert section["requested"] == ["local"]
    assert section["used"] == ["local"]
    assert section["failures"] == []
    assert section["partial"] is False
    assert section["contract"] == 1
    assert body["results"][0]["provider"] == "local"
    assert body["results"][0]["sources"][0]["provider"] == "local"


def test_multi_selection_merges_engines(client, store, monkeypatch, engine):
    engine.set_script([(200, [
        {"id": "x1", "text": "external fragment one", "score": 0.8},
        {"id": "x2", "text": "external fragment two", "score": 0.6},
    ])])
    _use_plan(monkeypatch, engine)
    r = client.post("/search",
                    json={"query": "config", "providers": ["local", "ext"],
                          "top_k": 5},
                    headers=HEADERS)
    assert r.status_code == 200
    body = r.json()
    section = body["providers"]
    assert section["requested"] == ["local", "ext"]
    assert sorted(section["used"]) == ["ext", "local"]
    assert section["partial"] is False
    # 2 local + 2 external hits, no duplicates across engines (top_k=5)
    assert len(body["results"]) == 4
    providers = {h["provider"] for h in body["results"]}
    assert providers == {"local", "ext"}
    ranks = [h["rank"] for h in body["results"]]
    assert ranks == sorted(ranks) == [1, 2, 3, 4]
    # the score is the fused RRF, never an engine score
    for h in body["results"]:
        assert h["score"] == h["rrf"]
    # the query reached the engine
    assert "query=config" in engine.requests[0]["path"]


def test_multi_default_beyond_local_routes_through_merge(client, store,
                                                         monkeypatch, engine):
    # a default plan that includes an external engine: every search (no
    # explicit selection) routes through the orchestrator
    engine.set_script([(200, [{"id": "x1", "text": "ext", "score": 0.5}])])
    _use_plan(monkeypatch, engine, defaults=["local", "ext"])
    r = client.post("/search", json={"query": "config"}, headers=HEADERS)
    assert r.status_code == 200
    body = r.json()
    assert body["providers"]["used"] == ["local", "ext"]


def test_unknown_provider_is_400(client, store, monkeypatch):
    _use_plan(monkeypatch, _NoopEngine, ext=False)
    r = client.post("/search", json={"query": "c", "providers": ["nope"]},
                    headers=HEADERS)
    assert r.status_code == 400
    assert "unknown retrieval provider" in r.json()["detail"]


def test_empty_provider_list_is_400(client, store, monkeypatch):
    _use_plan(monkeypatch, _NoopEngine, ext=False)
    r = client.post("/search", json={"query": "c", "providers": []},
                    headers=HEADERS)
    assert r.status_code == 400
    assert "must not be empty" in r.json()["detail"]


def test_non_list_providers_is_422(client, store, monkeypatch):
    _use_plan(monkeypatch, _NoopEngine, ext=False)
    r = client.post("/search", json={"query": "c", "providers": "local"},
                    headers=HEADERS)
    assert r.status_code == 422


def test_all_providers_failed_is_502(client, store, monkeypatch, engine):
    # the local channel fails (store down) AND the engine fails: a total
    # provider failure is an erroneous 502, never an empty 200
    store.errors["dense_search"] = QdrantError(
        "POST", "/dense_search", 503, "service unavailable")
    engine.set_script([(503, {"detail": "down"})])
    _use_plan(monkeypatch, engine)
    r = client.post("/search", json={"query": "config", "providers": ["local", "ext"]},
                    headers=HEADERS)
    assert r.status_code == 502
    detail = r.json()["detail"]
    assert "retrieval providers failed" in detail
    assert "local" in detail
    assert "ext" in detail


def test_partial_failure_is_200_with_report(client, store, monkeypatch, engine):
    engine.set_script([(503, {"detail": "down"})])
    _use_plan(monkeypatch, engine)
    r = client.post("/search", json={"query": "config", "providers": ["local", "ext"]},
                    headers=HEADERS)
    assert r.status_code == 200
    body = r.json()
    section = body["providers"]
    assert section["partial"] is True
    assert section["used"] == ["local"]
    assert len(section["failures"]) == 1
    assert section["failures"][0]["provider"] == "ext"
    assert section["failures"][0]["kind"] == "status"
    assert len(body["results"]) == 2  # the local results survive


# ---------------- the ACL gate -------------------------------------------------

def test_scoped_principal_skips_external_before_call(client, store, tmp_path,
                                                     monkeypatch, engine):
    # a scoped key: the external engine cannot apply the principal's scope,
    # so it is excluded BEFORE any request leaves (no fallback around it)
    acl_path = tmp_path / "acl.json"
    acl_path.write_text(json.dumps({"version": 1, "keys": [
        {"name": "team-a", "key": "secret-a", "kb": ["team-a"]},
    ]}), encoding="utf-8")
    monkeypatch.setattr(deps, "ACL_STORE",
                        acl.build_store({KEY}, str(acl_path)))
    engine.set_script([(200, [{"id": "x1", "text": "ext", "score": 0.5}])])
    _use_plan(monkeypatch, engine)
    r = client.post("/search",
                    json={"query": "config", "providers": ["local", "ext"]},
                    headers={"x-api-key": "secret-a"})
    assert r.status_code == 200
    body = r.json()
    section = body["providers"]
    assert section["used"] == ["local"]
    assert {"provider": "ext", "reason": "acl"} in section["skipped"]
    assert engine.hits == 0  # the engine was never asked


def test_only_external_for_scoped_principal_is_403(client, store, tmp_path,
                                                   monkeypatch):
    # every selected provider excluded before the call: nothing leaves the
    # process, the answer is an explicit 403 (not an empty 200)
    acl_path = tmp_path / "acl.json"
    acl_path.write_text(json.dumps({"version": 1, "keys": [
        {"name": "team-a", "key": "secret-a", "kb": ["team-a"]},
    ]}), encoding="utf-8")
    monkeypatch.setattr(deps, "ACL_STORE",
                        acl.build_store({KEY}, str(acl_path)))
    monkeypatch.setenv("RAG_RETRIEVAL_PROVIDERS", json.dumps({
        "providers": [{"name": "ext", "kind": "http_json", "config": {
            "base_url": "http://127.0.0.1:1",
            "policy": {"allow_http": True, "allowed_hosts": ["127.0.0.1"]}}}],
        "defaults": {"providers": ["ext"]},
    }))
    reset_plan_cache()
    r = client.post("/search", json={"query": "config"},
                    headers={"x-api-key": "secret-a"})
    assert r.status_code == 403


# ---------------- options the providers cannot honour ---------------------------

def test_language_dropped_when_no_provider_supports_it(client, store, monkeypatch):
    _use_plan(monkeypatch, _NoopEngine, ext=False)
    r = client.post("/search",
                    json={"query": "config", "providers": ["local"],
                          "language": "sr"},
                    headers=HEADERS)
    assert r.status_code == 200
    body = r.json()
    assert body["providers"]["options_dropped"] == ["language"]
    assert len(body["results"]) == 2


# ---------------- GET /retrieval/providers --------------------------------------

def test_retrieval_providers_requires_key(client):
    assert client.get("/retrieval/providers").status_code == 401


def test_retrieval_providers_lists_plan_and_capabilities(client, store,
                                                          monkeypatch, engine):
    _use_plan(monkeypatch, engine, defaults=["local", "ext"])
    r = client.get("/retrieval/providers", headers=HEADERS)
    assert r.status_code == 200
    body = r.json()
    assert body["contract"] == 1
    names = {p["name"] for p in body["providers"]}
    assert names == {"local", "ext"}
    by_name = {p["name"]: p for p in body["providers"]}
    assert by_name["local"]["kind"] == "local"
    assert by_name["local"]["enforces_acl"] is True
    assert by_name["ext"]["capabilities"]["supports_filters"] is False
    assert "http_json" in body["kinds"]
    assert body["defaults"] == ["local", "ext"]


def test_retrieval_providers_check_probes_health(client, store, monkeypatch,
                                                 engine):
    _use_plan(monkeypatch, engine)
    r = client.get("/retrieval/providers?check=1", headers=HEADERS)
    assert r.status_code == 200
    body = r.json()
    by_name = {p["name"]: p for p in body["providers"]}
    # the engine has no health_path: assumed healthy; the probe data is there
    assert by_name["ext"]["health"]["healthy"] is True
    assert by_name["local"]["health"]["healthy"] is True


def test_retrieval_providers_tolerates_broken_entry(client, store, monkeypatch):
    # one broken config entry (a missing bearer env variable) is reported
    # per entry: the endpoint never 500s over a config typo
    monkeypatch.setenv("RAG_RETRIEVAL_PROVIDERS", json.dumps({
        "providers": [
            {"name": "local", "kind": "local"},
            {"name": "broken", "kind": "http_json", "config": {
                "base_url": "http://127.0.0.1:1",
                "auth": {"type": "bearer", "token_env": "NO_SUCH_ENV_XYZ"}}},
        ]}))
    reset_plan_cache()
    r = client.get("/retrieval/providers", headers=HEADERS)
    assert r.status_code == 200
    by_name = {p["name"]: p for p in r.json()["providers"]}
    assert "error" in by_name["broken"]
    assert by_name["local"].get("error") is None


# ---------------- the status section --------------------------------------------

def test_status_carries_retrieval_section(client, store, monkeypatch, engine):
    _use_plan(monkeypatch, engine, defaults=["local", "ext"])
    r = client.post("/status", json={}, headers=HEADERS)
    assert r.status_code == 200
    section = r.json()["retrieval"]
    assert section["source"] == "env"
    assert {p["name"] for p in section["providers"]} == {"local", "ext"}
    assert section["defaults"] == ["local", "ext"]
    assert section["last_error"] == ""


def test_status_retrieval_section_without_plan(client, store):
    r = client.post("/status", json={}, headers=HEADERS)
    assert r.status_code == 200
    section = r.json()["retrieval"]
    assert section["source"] == "default"
    assert [p["name"] for p in section["providers"]] == ["local"]


# ---------------- cache isolation by providers ----------------------------------

def test_cache_is_isolated_by_provider_selection(client, store, monkeypatch,
                                                 engine):
    monkeypatch.setattr(settings, "SEARCH_CACHE_TTL", 60.0)
    _use_plan(monkeypatch, engine)
    engine.set_script([(200, [{"id": "x1", "text": "ext", "score": 0.5}])])
    # first selection: local only
    r1 = client.post("/search", json={"query": "config", "providers": ["local"]},
                     headers=HEADERS)
    assert r1.status_code == 200
    dense_calls = sum(1 for name, _ in store.calls if name == "dense_search")
    # a different selection must NOT be served from the first result
    r2 = client.post("/search",
                     json={"query": "config", "providers": ["local", "ext"]},
                     headers=HEADERS)
    assert r2.status_code == 200
    assert "providers" in r2.json()
    dense_calls_2 = sum(1 for name, _ in store.calls if name == "dense_search")
    assert dense_calls_2 == dense_calls + 1  # the local channel ran again
    # the same selection IS served from the cache
    r3 = client.post("/search", json={"query": "config", "providers": ["local", "ext"]},
                     headers=HEADERS)
    assert r3.status_code == 200
    dense_calls_3 = sum(1 for name, _ in store.calls if name == "dense_search")
    assert dense_calls_3 == dense_calls_2
