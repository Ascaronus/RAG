"""The orchestrator and the JSON-over-HTTP adapter, fully offline.

Two levels:

- the orchestrator against a ``fake``-kind adapter (registered once here):
  routing, the ACL gate, the filter gate, the circuit breaker, the shared
  deadline, partial/all-failed outcomes and the determinism of the merge;
- the ``http_json`` adapter against a local ``ThreadingHTTPServer`` on
  127.0.0.1 (ephemeral port): request shaping, response mapping, the
  evidence rule, retries, status/deadline/blocked classification, bearer
  auth and the health probe.

The only network traffic is loopback to the per-test servers.
"""
import json
import threading
import time
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from rag import config as rag_config
from rag.retrieval import stats
from rag.retrieval.config import reset_cache as reset_plan_cache
from rag.retrieval.contract import (
    RETRIEVAL_CONTRACT_VERSION,
    ProviderCapabilities,
    ProviderHit,
    ProviderSearchError,
    ProviderSearchResult,
    RetrievalConfigError,
    RetrievalRequest,
)
from rag.retrieval.http_json import HttpJsonRetriever
from rag.retrieval.orchestrator import (
    get_orchestrator,
    reset_orchestrator,
)
from rag.retrieval.registry import register_retriever

# ---------------- the fake adapter -------------------------------------------

# per-provider call records, keyed by provider name (tests inspect these)
CALLS: dict[str, list] = {}


@register_retriever("fake")
class FakeRetriever:
    """Behavior driven by the plan config: mode ok|empty|error, hits count,
    supports_filters, health ok|dead. Records every search call."""

    kind = "fake"
    contract_version = RETRIEVAL_CONTRACT_VERSION

    def __init__(self, name: str, config: dict | None = None, context: dict | None = None):
        self.name = name
        self.config = dict(config or {})
        CALLS.setdefault(name, [])

    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            supports_filters=self.config.get("supports_filters", True),
            supports_language=self.config.get("supports_language", False),
            supports_availability=self.config.get("health", "ok") != "dead",
        )

    def search(self, req: RetrievalRequest) -> ProviderSearchResult:
        CALLS[self.name].append(req)
        mode = self.config.get("mode", "ok")
        if mode == "error":
            raise ProviderSearchError(self.config.get("error_kind", "status"),
                                      "fake failure",
                                      status=self.config.get("http_status"))
        if mode == "empty":
            return ProviderSearchResult(hits=[])
        hits = [ProviderHit(provider=self.name, doc_id=f"{self.name}-{i}",
                            text=f"fragment {i} of {self.name}",
                            rank=i + 1, score=1.0 / (i + 1))
                for i in range(self.config.get("hits", 2))]
        return ProviderSearchResult(hits=hits, detail={"mode": mode})

    def health(self) -> dict:
        if self.config.get("health", "ok") == "dead":
            return {"healthy": False, "detail": "down"}
        return {"healthy": True}


# ---------------- fixtures ----------------------------------------------------

@pytest.fixture
def orch(monkeypatch):
    """A fresh orchestrator, fresh counters, no plan env, tenant isolation off."""
    reset_orchestrator()
    reset_plan_cache()
    stats.reset()
    CALLS.clear()
    monkeypatch.delenv("RAG_RETRIEVAL_PROVIDERS", raising=False)
    monkeypatch.setattr(rag_config, "TENANT_ISOLATION", False, raising=False)
    yield get_orchestrator()
    reset_orchestrator()
    reset_plan_cache()
    stats.reset()


def _plan_env(monkeypatch, providers, defaults=None):
    payload: dict = {"providers": providers}
    if defaults is not None:
        payload["defaults"] = defaults
    monkeypatch.setenv("RAG_RETRIEVAL_PROVIDERS", json.dumps(payload))
    reset_plan_cache()


def _req(query="q", **kwargs) -> RetrievalRequest:
    return RetrievalRequest(query=query, **kwargs)


# ---------------- routing: plan() --------------------------------------------

def test_plan_default_selection(orch, monkeypatch):
    _plan_env(monkeypatch,
              [{"name": "local", "kind": "local"},
               {"name": "ext", "kind": "fake", "config": {}}],
              defaults={"providers": ["local", "ext"]})
    routing = orch.plan(None)
    assert routing.requested == ("local", "ext")
    assert [e.name for e in routing.selected] == ["local", "ext"]
    assert routing.skipped == ()


def test_plan_implicit_default_is_local_when_declared(orch, monkeypatch):
    # no explicit selection: the local pipeline is the default, externals
    # join only when asked by name (the historical behaviour stays default)
    _plan_env(monkeypatch,
              [{"name": "local", "kind": "local"},
               {"name": "ext", "kind": "fake", "config": {}}])
    routing = orch.plan(None)
    assert routing.requested == ("local",)


def test_plan_explicit_selection_orders_as_requested(orch, monkeypatch):
    _plan_env(monkeypatch,
              [{"name": "local", "kind": "local"},
               {"name": "a", "kind": "fake"},
               {"name": "b", "kind": "fake"}],
              defaults={"providers": ["local"]})
    routing = orch.plan(["b", "a"])
    assert [e.name for e in routing.selected] == ["b", "a"]


def test_plan_unknown_name_raises(orch, monkeypatch):
    _plan_env(monkeypatch, [{"name": "local", "kind": "local"}])
    with pytest.raises(RetrievalConfigError, match="unknown retrieval provider"):
        orch.plan(["nope"])


def test_plan_disabled_name_raises(orch, monkeypatch):
    _plan_env(monkeypatch,
              [{"name": "on", "kind": "fake"},
               {"name": "off", "kind": "fake", "enabled": False}],
              defaults={"providers": ["on"]})
    with pytest.raises(RetrievalConfigError, match="disabled"):
        orch.plan(["off"])


def test_plan_unknown_kind_raises(orch, monkeypatch):
    _plan_env(monkeypatch, [{"name": "x", "kind": "no_such_kind"}])
    with pytest.raises(RetrievalConfigError, match="unknown retrieval provider kind"):
        orch.plan(None)


def test_plan_acl_skip_scoped_principal(orch, monkeypatch):
    _plan_env(monkeypatch,
              [{"name": "local", "kind": "local"},
               {"name": "ext", "kind": "fake"}],
              defaults={"providers": ["local", "ext"]})
    scoped = SimpleNamespace(unscoped=False, name="team-a")
    routing = orch.plan(None, principal=scoped)
    assert [e.name for e in routing.selected] == ["local"]
    assert ("ext", "acl") in routing.skipped
    # the skipped provider is never even asked
    res = orch.run(routing, _req())
    assert CALLS.get("ext", []) == []
    # the local channel still ran (in process, through the pipeline)
    assert [o.provider for o in res.outcomes] == ["local"]


def test_plan_acl_tenant_isolation_skips_external(orch, monkeypatch):
    _plan_env(monkeypatch,
              [{"name": "local", "kind": "local"},
               {"name": "ext", "kind": "fake"}],
              defaults={"providers": ["local", "ext"]})
    monkeypatch.setattr(rag_config, "TENANT_ISOLATION", True)
    routing = orch.plan(None, principal=SimpleNamespace(unscoped=True))
    assert [e.name for e in routing.selected] == ["local"]
    assert ("ext", "acl") in routing.skipped


def test_plan_acl_enforcing_external_allowed(orch, monkeypatch):
    _plan_env(monkeypatch,
              [{"name": "ext", "kind": "fake", "enforces_acl": True}])
    scoped = SimpleNamespace(unscoped=False, name="team-a")
    routing = orch.plan(None, principal=scoped)
    assert [e.name for e in routing.selected] == ["ext"]
    assert routing.skipped == ()


def test_plan_filters_skip_unsupported(orch, monkeypatch):
    _plan_env(monkeypatch,
              [{"name": "filt", "kind": "fake"},
               {"name": "nofilt", "kind": "fake",
                "config": {"supports_filters": False}}],
              defaults={"providers": ["filt", "nofilt"]})
    routing = orch.plan(None, has_filters=True)
    assert [e.name for e in routing.selected] == ["filt"]
    assert ("nofilt", "filter_unsupported") in routing.skipped


def test_plan_filters_off_keeps_everyone(orch, monkeypatch):
    _plan_env(monkeypatch,
              [{"name": "nofilt", "kind": "fake",
                "config": {"supports_filters": False}}])
    routing = orch.plan(None, has_filters=False)
    assert [e.name for e in routing.selected] == ["nofilt"]


# ---------------- execution: run() -------------------------------------------

def test_run_merges_channels(orch, monkeypatch):
    _plan_env(monkeypatch,
              [{"name": "a", "kind": "fake", "config": {"hits": 2}},
               {"name": "b", "kind": "fake", "config": {"hits": 1}}],
              defaults={"providers": ["a", "b"]})
    routing = orch.plan(None)
    res = orch.run(routing, _req())
    assert sorted(res.used) == ["a", "b"]
    assert res.failures == []
    assert res.partial is False
    # 2 + 1 hits, no cross-provider duplicates -> 3 candidates, ranked
    assert len(res.candidates) == 3
    assert res.elapsed_ms >= 0


def test_run_partial_failure(orch, monkeypatch):
    _plan_env(monkeypatch,
              [{"name": "good", "kind": "fake"},
               {"name": "bad", "kind": "fake", "config": {"mode": "error"}}],
              defaults={"providers": ["good", "bad"]})
    routing = orch.plan(None)
    res = orch.run(routing, _req())
    assert res.used == ["good"]
    assert res.partial is True
    assert len(res.failures) == 1
    assert res.failures[0].provider == "bad"
    assert res.failures[0].kind == "status"


def test_run_all_failed(orch, monkeypatch):
    _plan_env(monkeypatch,
              [{"name": "bad1", "kind": "fake", "config": {"mode": "error"}},
               {"name": "bad2", "kind": "fake", "config": {"mode": "error"}}],
              defaults={"providers": ["bad1", "bad2"]})
    routing = orch.plan(None)
    res = orch.run(routing, _req())
    assert res.used == []
    assert res.candidates == []
    assert len(res.failures) == 2
    snap = stats.snapshot()
    assert snap["requests"]["all_failed"] == 1


def test_run_empty_is_distinct_from_error(orch, monkeypatch):
    _plan_env(monkeypatch,
              [{"name": "empty", "kind": "fake", "config": {"mode": "empty"}}])
    routing = orch.plan(None)
    res = orch.run(routing, _req())
    outcome = res.outcomes[0]
    assert outcome.status == "empty"
    assert outcome.failure is None
    assert res.used == ["empty"]  # a successful empty answer still "used" it
    assert res.partial is False


def test_run_deadline_is_shared_absolute(orch, monkeypatch):
    _plan_env(monkeypatch, [{"name": "a", "kind": "fake"}])
    routing = replace(orch.plan(None), deadline_sec=7.0)
    before = time.monotonic()
    res = orch.run(routing, _req())
    req = CALLS["a"][0]
    assert req.deadline is not None
    # the adapter saw the orchestrator's absolute deadline (start + 7s)
    assert before + 6.5 < req.deadline <= before + 7.5
    assert res.elapsed_ms >= 0


def test_run_language_dropped_when_unsupported(orch, monkeypatch):
    _plan_env(monkeypatch, [{"name": "a", "kind": "fake"}])
    routing = orch.plan(None)
    res = orch.run(routing, _req(language="sr"))
    assert res.options_dropped == ["language"]


def test_run_language_kept_when_supported(orch, monkeypatch):
    _plan_env(monkeypatch,
              [{"name": "a", "kind": "fake",
                "config": {"supports_language": True}}])
    routing = orch.plan(None)
    res = orch.run(routing, _req(language="sr"))
    assert res.options_dropped == []
    assert CALLS["a"][0].language == "sr"


# ---------------- circuit breaker --------------------------------------------

def test_breaker_opens_and_skips(orch, monkeypatch):
    _plan_env(monkeypatch,
              [{"name": "flaky", "kind": "fake", "config": {"mode": "error"}}],
              defaults={"breaker_failures": 2, "breaker_cooldown_sec": 60})
    routing = orch.plan(None)
    orch.run(routing, _req())
    orch.run(routing, _req())
    assert len(CALLS["flaky"]) == 2  # both attempts went out
    # the breaker is open: the third search is skipped WITHOUT a call
    routing2 = orch.plan(None)
    assert [e.name for e in routing2.selected] == []
    assert ("flaky", "breaker") in routing2.skipped
    res = orch.run(routing2, _req())
    assert len(CALLS["flaky"]) == 2
    snap = stats.snapshot()
    assert snap["providers"]["flaky"]["breaker_opened"] == 1


def test_breaker_restores_after_healthy_probe(orch, monkeypatch):
    _plan_env(monkeypatch,
              [{"name": "flaky", "kind": "fake", "config": {"mode": "ok"}}],
              defaults={"breaker_failures": 1, "breaker_cooldown_sec": 0.001})
    # force the breaker open directly, then let the probe restore it
    o = orch
    with o._lock:
        o._breaker.setdefault("flaky", {"failures": 0, "opened_at": None})["opened_at"] = (
            time.monotonic() - 1)  # cooldown (0.001) already elapsed
    routing = orch.plan(None)
    # plan() does not check the breaker for an already-elapsed cooldown; the
    # probe happens in _invoke: health ok -> restored -> search runs
    res = orch.run(routing, _req())
    assert res.used == ["flaky"]
    with o._lock:
        assert o._breaker["flaky"]["opened_at"] is None
    snap = stats.snapshot()
    assert snap["providers"]["flaky"]["breaker_restored"] == 1


def test_breaker_stays_open_when_probe_fails(orch, monkeypatch):
    _plan_env(monkeypatch,
              [{"name": "flaky", "kind": "fake",
                "config": {"mode": "error", "health": "dead"}}],
              defaults={"breaker_failures": 1, "breaker_cooldown_sec": 0.001})
    o = orch
    with o._lock:
        o._breaker.setdefault("flaky", {"failures": 0, "opened_at": None})["opened_at"] = (
            time.monotonic() - 1)
    routing = orch.plan(None)
    res = orch.run(routing, _req())
    # the probe failed: the cooldown restarts, the provider stays skipped
    assert len(res.outcomes) == 1
    assert res.outcomes[0].status == "skipped"
    assert res.outcomes[0].reason == "breaker"
    with o._lock:
        assert o._breaker["flaky"]["opened_at"] is not None
    assert CALLS.get("flaky", []) == []


# ---------------- the http_json adapter ---------------------------------------

class _StubEngine:
    """A ThreadingHTTPServer replaying a scripted /search (and /count).

    ``script`` is a list of ``(status, payload)`` tuples replayed in order;
    the last entry repeats. Every request is recorded."""

    def __init__(self, script):
        self.script = script
        self.requests: list[dict] = []
        self.hits = 0
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                outer._record("GET", self.path, b"", self.headers)
                self._serve()

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                outer._record("POST", self.path, self.rfile.read(length), self.headers)
                self._serve()

            def _serve(self):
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

    def _record(self, method, path, body, headers=None):
        self.hits += 1
        self.requests.append({
            "method": method, "path": path, "body": body,
            "headers": {name.lower(): value
                        for name, value in (headers or {}).items()},
        })

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def stop(self):
        self._server.shutdown()
        self._server.server_close()


@pytest.fixture
def stub():
    engine = _StubEngine([(200, [{"id": "d1", "text": "first", "score": 0.9},
                                 {"id": "d2", "text": "second", "score": 0.4}])])
    yield engine
    engine.stop()


def _adapter_config(stub, **overrides):
    config = {
        "base_url": stub.base_url,
        "search_path": "/search",
        "policy": {"allow_http": True, "allowed_hosts": ["127.0.0.1"],
                   "retry_backoff_sec": [0.01], "max_retry_after_sec": 0.1},
    }
    config.update(overrides)
    return config


def test_http_json_basic_get(stub):
    adapter = HttpJsonRetriever("ext", _adapter_config(stub))
    res = adapter.search(_req(top_k=2))
    assert [h.doc_id for h in res.hits] == ["d1", "d2"]
    assert [h.rank for h in res.hits] == [1, 2]
    assert res.hits[0].score == pytest.approx(0.9)
    assert res.hits[0].text == "first"
    assert res.detail["http_status"] == 200
    # the query and the limit rode the query string
    path = stub.requests[0]["path"]
    assert "query=q" in path
    assert "limit=2" in path


def test_http_json_results_path_envelope(stub):
    stub.script = [(200, {"results": [{"id": "x", "text": "t", "score": 0.5}]})]
    adapter = HttpJsonRetriever("ext", _adapter_config(stub, results_path="results"))
    res = adapter.search(_req())
    assert [h.doc_id for h in res.hits] == ["x"]


def test_http_json_missing_results_path_is_parse_error(stub):
    stub.script = [(200, {"hits": []})]
    adapter = HttpJsonRetriever("ext", _adapter_config(stub, results_path="results"))
    with pytest.raises(ProviderSearchError) as excinfo:
        adapter.search(_req())
    assert excinfo.value.kind == "parse"


def test_http_json_fragmentless_answer_is_not_evidence(stub):
    # generated text without source fragments must never surface as a result
    stub.script = [(200, [{"id": "d1", "score": 0.9}])]
    adapter = HttpJsonRetriever("ext", _adapter_config(stub))
    with pytest.raises(ProviderSearchError) as excinfo:
        adapter.search(_req())
    assert excinfo.value.kind == "parse"
    assert "not evidence" in excinfo.value.message


def test_http_json_fragmentless_entry_dropped_when_others_have_text(stub):
    stub.script = [(200, [{"id": "d1"},
                          {"id": "d2", "text": "kept", "score": 0.5}])]
    adapter = HttpJsonRetriever("ext", _adapter_config(stub))
    res = adapter.search(_req())
    assert [h.doc_id for h in res.hits] == ["d2"]


def test_http_json_retry_then_success(stub):
    stub.script = [(503, {"detail": "busy"}),
                   (200, [{"id": "d1", "text": "t", "score": 0.5}])]
    adapter = HttpJsonRetriever("ext", _adapter_config(stub))
    res = adapter.search(_req())
    assert res.hits[0].doc_id == "d1"
    assert res.detail["attempts"] == 2  # the retry happened inside one call
    assert stub.hits == 2


def test_http_json_status_exhausted(stub):
    stub.script = [(503, {"detail": "busy"})]
    adapter = HttpJsonRetriever("ext", _adapter_config(stub))
    with pytest.raises(ProviderSearchError) as excinfo:
        adapter.search(_req())
    assert excinfo.value.kind == "status"
    assert excinfo.value.status == 503


def test_http_json_post_method(stub):
    adapter = HttpJsonRetriever("ext", _adapter_config(stub, method="POST"))
    adapter.search(_req(top_k=5))
    req = stub.requests[0]
    assert req["method"] == "POST"
    body = json.loads(req["body"])
    assert body == {"query": "q", "limit": 5}


def test_http_json_language_param(stub):
    adapter = HttpJsonRetriever("ext", _adapter_config(stub, language_param="lang"))
    adapter.search(_req(language="sr"))
    assert "lang=sr" in stub.requests[0]["path"]
    assert adapter.capabilities().supports_language is True


def test_http_json_bearer_auth(stub, monkeypatch):
    monkeypatch.setenv("STUB_TOKEN", "secret-token-value")
    adapter = HttpJsonRetriever("ext", _adapter_config(
        stub, auth={"type": "bearer", "token_env": "STUB_TOKEN"}))
    adapter.search(_req())
    assert stub.requests[0]["headers"].get("authorization") == "Bearer secret-token-value"


def test_http_json_bearer_error_scrubs_token(stub, monkeypatch):
    # the token only ever lives in the client's secret list: even a failure
    # message that somehow echoed the body must not carry it
    monkeypatch.setenv("STUB_TOKEN", "secret-token-value")
    stub.script = [(503, {"detail": "secret-token-value"})]
    adapter = HttpJsonRetriever("ext", _adapter_config(
        stub, auth={"type": "bearer", "token_env": "STUB_TOKEN"}))
    with pytest.raises(ProviderSearchError) as excinfo:
        adapter.search(_req())
    assert excinfo.value.kind == "status"
    assert "secret-token-value" not in excinfo.value.message


def test_http_json_bearer_missing_env_is_config_error(monkeypatch):
    monkeypatch.delenv("NO_SUCH_TOKEN_ENV", raising=False)
    with pytest.raises(RetrievalConfigError, match="not set"):
        HttpJsonRetriever("ext", {"base_url": "http://127.0.0.1:1",
                                  "auth": {"type": "bearer",
                                           "token_env": "NO_SUCH_TOKEN_ENV"}})


def test_http_json_health_probe(stub):
    adapter = HttpJsonRetriever("ext", _adapter_config(stub, health_path="/count"))
    # /count is not in the script replay path: any 200 answers healthy
    assert adapter.health()["healthy"] is True


def test_http_json_health_dead_server():
    # nothing listens on this port: the probe is data, never an exception
    adapter = HttpJsonRetriever("ext", {
        "base_url": "http://127.0.0.1:1",
        "health_path": "/count",
        "policy": {"allow_http": True, "allowed_hosts": ["127.0.0.1"],
                   "connect_timeout_sec": 0.2, "read_timeout_sec": 0.3},
    })
    health = adapter.health()
    assert health["healthy"] is False


def test_http_json_no_health_path_assumed_healthy(stub):
    adapter = HttpJsonRetriever("ext", _adapter_config(stub))
    assert adapter.health()["healthy"] is True


def test_http_json_expired_deadline_never_calls(stub):
    adapter = HttpJsonRetriever("ext", _adapter_config(stub))
    req = _req(deadline=time.monotonic() - 1)
    with pytest.raises(ProviderSearchError) as excinfo:
        adapter.search(req)
    assert excinfo.value.kind == "timeout"
    assert stub.hits == 0  # the shared budget was already spent


def test_http_json_blocked_host(stub):
    # a private address outside the administrative allowlist never leaves
    # the process (a literal IP: no DNS involved, deterministic)
    adapter = HttpJsonRetriever("ext", {
        "base_url": "http://10.0.0.1:9",
        "policy": {"allow_http": True, "allowed_hosts": ["127.0.0.1"]},
    })
    with pytest.raises(ProviderSearchError) as excinfo:
        adapter.search(_req())
    assert excinfo.value.kind == "blocked"


def test_http_json_unknown_config_key(stub):
    with pytest.raises(RetrievalConfigError, match="unknown config key"):
        HttpJsonRetriever("ext", _adapter_config(stub, oops=1))


def test_http_json_bad_base_url():
    for url in ("", "ftp://x", "http://user:pw@host/", "https://host/?q=1"):
        with pytest.raises(RetrievalConfigError):
            HttpJsonRetriever("ext", {"base_url": url})


def test_http_json_capabilities():
    adapter = HttpJsonRetriever("ext", {
        "base_url": "http://127.0.0.1:1",
        "fields": {"url": "link", "version": "ver"},
    })
    caps = adapter.capabilities()
    assert caps.supports_filters is False
    assert caps.supports_url is True
    assert caps.supports_versions is True
    assert caps.supports_budget is False
