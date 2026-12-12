"""Quotas and limits (epic TB-64, item 4): unit tests for rag.quotas plus the
API-edge and indexer-write enforcement.

Conventions follow ``tests/test_tenant_api.py``: the real FastAPI app over a
fake store, the feature flags patched on ``rag.config`` (module attributes,
never ``os.environ``) and honored live. The clock seams of ``rag.quotas``
(``_now`` for the minute bucket / UTC day, ``_mono`` for the count cache TTL)
are patched the same way the search cache test patches its clock.

Covers:

- the rate-limit bucket: allowance up to the RPM, the over-limit rejection,
  the minute rollover, per-principal isolation, retry_after pointing at the
  bucket end, the off mode creating no state;
- the daily token quota: the pre-check, the post-response recording, the UTC
  day rollover, non-positive tokens ignored, the off mode creating no state;
- the tenant capacity: the isolation gate, the cap comparison, the TTL count
  cache (fake fetch), failures never cached, reset_state;
- the config int validation (fail-fast on invalid/negative values);
- the API integration: 429 + Retry-After on /search and /status, the token
  recording from the response body, the 401 shape unchanged for unknown
  keys, /health never limited, byte-for-byte off mode;
- the indexer write hook: the batch skip at the cap with the stdout line,
  the other kbs proceeding, no count call when the feature is off, the count
  cache within the TTL, fail-open on a count error.
"""
import json
import time

import pytest
from fastapi.testclient import TestClient

from rag import acl, chunking, config, control, events, lexical, quotas
from rag.api import deps, settings
from rag.api.main import app
from rag.api.services import freshness, lexical_channel, results
from rag.api.services import search as search_svc
from rag.indexer import graph_store
from rag.indexer import store as istore

# conftest.py sets RAG_API_KEYS to this value before any rag.* import
KEY = "test-key-do-not-use-123456"
HEADERS = {"x-api-key": KEY}

# the deterministic fake hit text: the response `tokens` field is the real
# BPE recount of it (services.budget), so the tests compute the same value
TEXT = "chunk text for the budget\n"
EXPECTED_TOKENS = len(chunking.get_encoding().encode_ordinary(TEXT))


# ---------------- fakes ----------------------------------------------------------

class QuotaStore:
    """``VectorStore`` stand-in: canned dense answers and counts, recorded calls."""

    def __init__(self):
        self.calls: list[tuple[str, tuple]] = []
        self.dense: dict[str, list] = {}
        self.info: dict[str, dict] = {}
        self.counts: dict[str, int] = {}
        self.fail_count = False

    def _record(self, method, collection):
        self.calls.append((method, (collection,)))

    def dense_search(self, collection, vector, flt=None, limit=10, with_payload=True):
        self._record("dense_search", collection)
        return {"result": self.dense.get(collection, [])}

    def sparse_search(self, collection, vector, flt=None, limit=10, with_payload=True):
        self._record("sparse_search", collection)
        return {"result": []}

    def get_points(self, collection, ids, with_payload=None):
        self._record("get_points", collection)
        return {"result": []}

    def facet(self, collection, key, flt=None, exact=True, limit=20):
        self._record("facet", collection)
        return {"result": {"hits": []}}

    def count(self, collection, flt=None):
        self._record("count", collection)
        if self.fail_count:
            raise RuntimeError("count down")
        return {"result": {"count": self.counts.get(collection, 0)}}

    def collection_info(self, collection):
        self._record("collection_info", collection)
        return self.info.get(
            collection, {"result": {"points_count": 0, "indexed": True}})

    def calls_to(self, method):
        return [args for m, args in self.calls if m == method]


class FakeModel:
    """Embedding stub: counts the calls (the quota pre-check must run before it)."""

    def __init__(self):
        self.calls = 0

    def embed(self, batch):
        self.calls += 1
        return [[0.25] * 4 for _ in batch]


class IndexerStore:
    """``rag.indexer.store.STORE`` stand-in: records writes, answers counts."""

    def __init__(self, counts=None):
        self.upserts: list[tuple[str, list[str]]] = []
        self.counts: dict[str, int] = dict(counts or {})
        self.count_calls: list[str] = []
        self.fail_count = False

    def upsert_points(self, collection, points):
        self.upserts.append((collection, [p["id"] for p in points]))

    def count(self, collection, flt=None):
        self.count_calls.append(collection)
        if self.fail_count:
            raise RuntimeError("count down")
        return {"result": {"count": self.counts.get(collection, 0)}}


class FakeQdrant:
    """``rag.indexer.store.qdrant`` stand-in: records the raw REST calls."""

    def __init__(self):
        self.calls: list[tuple[str, str, dict | None]] = []

    def __call__(self, path, method="GET", body=None):
        self.calls.append((path, method, body))
        return {"result": {}}


def _hit(pid: str, score: float, text: str = TEXT, token_count: int = 10) -> dict:
    """A dense_search hit in the Qdrant response shape (test_tenant_api style)."""
    return {"id": pid, "score": score, "payload": {
        "text": text, "path": f"src/{pid}.py", "repo": "org/repo", "source": "git",
        "kind": "code", "commit": "abc123", "url": f"https://example.com/{pid}",
        "title": pid, "chunk": 0, "token_count": token_count,
    }}


def _point(pid: str, kb: str) -> dict:
    """An indexer point in the write-path shape (test_tenant_indexer style)."""
    return {"id": pid, "vector": [0.1] * 4,
            "payload": {"kb": kb, "text": "alpha beta gamma token",
                        "repo": "org/repo", "source": "git", "path": "a.py",
                        "chunk": 0}}


# ---------------- fixtures -------------------------------------------------------

@pytest.fixture(autouse=True)
def _clean_quota_state():
    """No quota state crosses a test boundary (the process restart is the
    production equivalent; the state is never persisted)."""
    quotas.reset_state()
    yield
    quotas.reset_state()


@pytest.fixture
def store():
    return QuotaStore()


@pytest.fixture
def model():
    return FakeModel()


@pytest.fixture
def client(store, model, tmp_path, monkeypatch):
    """The real app wired to the fake store (test_tenant_api conventions)."""
    monkeypatch.setattr(deps, "STORE", store)
    # lexical_channel and results bind STORE by name at import time
    monkeypatch.setattr(lexical_channel, "STORE", store)
    monkeypatch.setattr(results, "STORE", store)
    monkeypatch.setattr(deps, "get_model", lambda: model)
    # deterministic pipeline knobs (env values must not leak into the session)
    monkeypatch.setattr(settings, "LEX_ENABLED", False)
    monkeypatch.setattr(settings, "SEARCH_CACHE_TTL", 0.0)
    monkeypatch.setattr(settings, "RERANK_MODE", "none")
    monkeypatch.setattr(settings, "PATH_BONUS", 0.0)
    monkeypatch.setattr(settings, "JUNK_PATHS", [])
    monkeypatch.setattr(settings, "RAG_REPOS", [])
    monkeypatch.setattr(settings, "QUERY_EXPANSION", False)
    monkeypatch.setattr(config, "TENANT_ISOLATION", False)
    # the quotas start OFF (the default); each quota test flips its setting
    monkeypatch.setattr(config, "RATE_LIMIT_RPM", 0)
    monkeypatch.setattr(config, "QUOTA_TOKENS_PER_DAY", 0)
    monkeypatch.setattr(config, "TENANT_MAX_POINTS", 0)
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


# ---------------- rate limit (unit) -----------------------------------------------

def test_rate_limit_off_allows_everything_without_state(monkeypatch):
    """Off (the default): every request allowed, no state created."""
    monkeypatch.setattr(config, "RATE_LIMIT_RPM", 0)
    for _ in range(10):
        allowed, retry_after = quotas.check_rate_limit("p1")
        assert allowed is True
        assert retry_after == 0
    assert quotas._rate_state == {}


def test_rate_limit_blocks_over_the_rpm(monkeypatch):
    monkeypatch.setattr(config, "RATE_LIMIT_RPM", 2)
    assert quotas.check_rate_limit("p1") == (True, 0)
    assert quotas.check_rate_limit("p1") == (True, 0)
    allowed, retry_after = quotas.check_rate_limit("p1")
    assert allowed is False
    assert 1 <= retry_after <= 60
    # the rejected request is not counted: the bucket stays at the limit
    assert quotas._rate_state["p1"][1] == 2


def test_rate_limit_is_per_principal(monkeypatch):
    monkeypatch.setattr(config, "RATE_LIMIT_RPM", 1)
    assert quotas.check_rate_limit("p1")[0] is True
    assert quotas.check_rate_limit("p1")[0] is False
    # a different principal has its own bucket
    assert quotas.check_rate_limit("p2")[0] is True


def test_rate_limit_minute_bucket_rollover(monkeypatch):
    monkeypatch.setattr(config, "RATE_LIMIT_RPM", 1)
    t = [1_700_000_000.0]
    monkeypatch.setattr(quotas, "_now", lambda: t[0])
    assert quotas.check_rate_limit("p1")[0] is True
    assert quotas.check_rate_limit("p1")[0] is False
    t[0] += 60  # the next minute: the counter restarts
    assert quotas.check_rate_limit("p1")[0] is True


def test_rate_limit_retry_after_points_to_the_bucket_end(monkeypatch):
    monkeypatch.setattr(config, "RATE_LIMIT_RPM", 1)
    # a fixed wall clock 30 seconds into a minute: 30 seconds left in the bucket
    minute_start = 1_700_000_000.0 - (1_700_000_000.0 % 60)
    t = [minute_start + 30.0]
    monkeypatch.setattr(quotas, "_now", lambda: t[0])
    quotas.check_rate_limit("p1")  # the allowed one fills the bucket
    allowed, retry_after = quotas.check_rate_limit("p1")
    assert allowed is False
    assert retry_after == 30


# ---------------- token quota (unit) -----------------------------------------------

def test_token_quota_off_never_exceeds_and_keeps_no_state(monkeypatch):
    monkeypatch.setattr(config, "QUOTA_TOKENS_PER_DAY", 0)
    quotas.record_tokens("p1", 10_000)
    assert quotas.token_quota_exceeded("p1") is False
    assert quotas._token_state == {}


def test_token_quota_exceeded_at_the_cap(monkeypatch):
    """The contract: exceeded when the consumption is already >= the quota."""
    monkeypatch.setattr(config, "QUOTA_TOKENS_PER_DAY", 100)
    quotas.record_tokens("p1", 60)
    assert quotas.token_quota_exceeded("p1") is False
    quotas.record_tokens("p1", 40)  # exactly at the cap
    assert quotas.token_quota_exceeded("p1") is True
    # a later record still lands (the caller may overshoot; the check is the gate)
    quotas.record_tokens("p1", 1)
    assert quotas._token_state["p1"][1] == 101


def test_token_quota_is_per_principal_and_resets_on_utc_day(monkeypatch):
    monkeypatch.setattr(config, "QUOTA_TOKENS_PER_DAY", 10)
    t = [86_400.0 * 3 + 3_600.0]  # a fixed UTC instant (day 3, 01:00)
    monkeypatch.setattr(quotas, "_now", lambda: t[0])
    quotas.record_tokens("p1", 10)
    assert quotas.token_quota_exceeded("p1") is True
    assert quotas.token_quota_exceeded("p2") is False  # own bucket
    t[0] += 86_400  # the next UTC day: the consumption resets
    assert quotas.token_quota_exceeded("p1") is False


def test_token_quota_ignores_non_positive_tokens(monkeypatch):
    monkeypatch.setattr(config, "QUOTA_TOKENS_PER_DAY", 10)
    quotas.record_tokens("p1", 0)
    quotas.record_tokens("p1", -5)
    assert quotas._token_state == {}


# ---------------- tenant capacity (unit) -------------------------------------------

def test_capacity_ignored_without_isolation(monkeypatch):
    """The contract: with isolation off the cap variable is ignored."""
    monkeypatch.setattr(config, "TENANT_ISOLATION", False)
    monkeypatch.setattr(config, "TENANT_MAX_POINTS", 10)
    assert quotas.tenant_capacity_reached("team-a", 10_000) is False


def test_capacity_off_when_cap_unset(monkeypatch):
    monkeypatch.setattr(config, "TENANT_ISOLATION", True)
    monkeypatch.setattr(config, "TENANT_MAX_POINTS", 0)
    assert quotas.tenant_capacity_reached("team-a", 10_000) is False


def test_capacity_reached_at_the_cap(monkeypatch):
    monkeypatch.setattr(config, "TENANT_ISOLATION", True)
    monkeypatch.setattr(config, "TENANT_MAX_POINTS", 100)
    assert quotas.tenant_capacity_reached("team-a", 99) is False
    assert quotas.tenant_capacity_reached("team-a", 100) is True
    assert quotas.tenant_capacity_reached("team-a", 150) is True


def test_count_cache_serves_within_ttl_and_refetches_after(monkeypatch):
    t = [1_000.0]
    monkeypatch.setattr(quotas, "_mono", lambda: t[0])
    calls: list[int] = []

    def fetch():
        calls.append(1)
        return 7

    assert quotas.tenant_count_cached("team-a", fetch) == 7
    assert quotas.tenant_count_cached("team-a", fetch) == 7
    assert len(calls) == 1  # served from the cache within the TTL
    t[0] += quotas.TENANT_COUNT_CACHE_TTL  # the TTL expired
    assert quotas.tenant_count_cached("team-a", fetch) == 7
    assert len(calls) == 2


def test_count_cache_does_not_cache_failures(monkeypatch):
    t = [1_000.0]
    monkeypatch.setattr(quotas, "_mono", lambda: t[0])
    calls: list[int] = []

    def fetch():
        calls.append(1)
        return None

    assert quotas.tenant_count_cached("team-a", fetch) is None
    assert quotas.tenant_count_cached("team-a", fetch) is None
    assert len(calls) == 2  # a failure is never cached: the next batch retries


def test_reset_state_clears_everything(monkeypatch):
    monkeypatch.setattr(config, "RATE_LIMIT_RPM", 1)
    monkeypatch.setattr(config, "QUOTA_TOKENS_PER_DAY", 10)
    quotas.check_rate_limit("p1")
    quotas.record_tokens("p1", 5)
    quotas.tenant_count_cached("team-a", lambda: 3)
    assert quotas._rate_state and quotas._token_state and quotas._tenant_counts
    quotas.reset_state()
    assert quotas._rate_state == {}
    assert quotas._token_state == {}
    assert quotas._tenant_counts == {}


# ---------------- config validation --------------------------------------------------

def test_config_int_validation(monkeypatch):
    """Invalid or negative values fail at startup (RuntimeError), 0 = off."""
    monkeypatch.setenv("RAG_RATE_LIMIT_RPM", "120")
    assert config._non_negative_int("RAG_RATE_LIMIT_RPM", "0") == 120
    monkeypatch.delenv("RAG_RATE_LIMIT_RPM", raising=False)
    assert config._non_negative_int("RAG_RATE_LIMIT_RPM", "0") == 0
    monkeypatch.setenv("RAG_RATE_LIMIT_RPM", "many")
    with pytest.raises(RuntimeError):
        config._non_negative_int("RAG_RATE_LIMIT_RPM", "0")
    monkeypatch.setenv("RAG_RATE_LIMIT_RPM", "-1")
    with pytest.raises(RuntimeError):
        config._non_negative_int("RAG_RATE_LIMIT_RPM", "0")


# ---------------- API integration: off mode ------------------------------------------

def test_search_off_mode_is_byte_for_byte(client, store):
    """All quotas off (the default): the historical answer, no quota state."""
    store.dense = {config.COLLECTION: [_hit("p1", 0.9)]}
    r = client.post("/search", json={"query": "config"}, headers=HEADERS)
    assert r.status_code == 200
    body = r.json()
    assert [item["id"] for item in body["results"]] == ["p1"]
    assert body["tokens"] == EXPECTED_TOKENS
    assert "retry-after" not in r.headers
    assert quotas._rate_state == {}
    assert quotas._token_state == {}


def test_off_mode_does_not_touch_the_quota_state_on_status(client, store):
    store.info = {config.COLLECTION: {"result": {"points_count": 3,
                                                  "indexed": True}}}
    r = client.post("/status", headers=HEADERS)
    assert r.status_code == 200
    assert quotas._rate_state == {}
    assert quotas._token_state == {}


# ---------------- API integration: rate limit ----------------------------------------

def test_search_rate_limit_429_with_retry_after(client, store, monkeypatch):
    monkeypatch.setattr(config, "RATE_LIMIT_RPM", 2)
    store.dense = {config.COLLECTION: [_hit("p1", 0.9)]}
    for _ in range(2):
        r = client.post("/search", json={"query": "config"}, headers=HEADERS)
        assert r.status_code == 200
    r = client.post("/search", json={"query": "config"}, headers=HEADERS)
    assert r.status_code == 429
    # the API's error style: a JSON body with the detail field
    assert r.json()["detail"]
    assert 1 <= int(r.headers["retry-after"]) <= 60
    # the blocked request never reached the store
    assert len(store.calls_to("dense_search")) == 2


def test_status_is_rate_limited_too(client, store, monkeypatch):
    monkeypatch.setattr(config, "RATE_LIMIT_RPM", 1)
    store.info = {config.COLLECTION: {"result": {"points_count": 3,
                                                  "indexed": True}}}
    assert client.post("/status", headers=HEADERS).status_code == 200
    r = client.post("/status", headers=HEADERS)
    assert r.status_code == 429
    assert r.json()["detail"]
    assert "retry-after" in r.headers


def test_rate_limit_is_per_principal_key(client, store, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "RATE_LIMIT_RPM", 1)
    acl_path = tmp_path / "acl.json"
    acl_path.write_text(json.dumps({"version": 1, "keys": [
        {"name": "alpha", "key": "key-alpha"},
        {"name": "beta", "key": "key-beta"},
    ]}), encoding="utf-8")
    monkeypatch.setattr(deps, "ACL_STORE", acl.build_store(set(), str(acl_path)))
    store.dense = {config.COLLECTION: [_hit("p1", 0.9)]}
    ha, hb = {"x-api-key": "key-alpha"}, {"x-api-key": "key-beta"}
    assert client.post("/search", json={"query": "q"}, headers=ha).status_code == 200
    # alpha is at its limit...
    assert client.post("/search", json={"query": "q"}, headers=ha).status_code == 429
    # ...beta still has its own bucket
    assert client.post("/search", json={"query": "q"}, headers=hb).status_code == 200


def test_invalid_key_keeps_401_with_quotas_on(client, store, monkeypatch):
    """The middleware must not change the 401 shape for an unknown key, and
    an unknown key consumes no rate-limit budget."""
    monkeypatch.setattr(config, "RATE_LIMIT_RPM", 1)
    r = client.post("/search", json={"query": "config"},
                    headers={"x-api-key": "wrong-key"})
    assert r.status_code == 401
    assert quotas._rate_state == {}


def test_health_is_never_limited(client, store, monkeypatch):
    """/health carries no key and is never rate-limited (the contract)."""
    monkeypatch.setattr(config, "RATE_LIMIT_RPM", 1)
    monkeypatch.setattr(config, "QUOTA_TOKENS_PER_DAY", 1)
    store.info = {config.COLLECTION: {"result": {"points_count": 0,
                                                  "indexed": True}}}
    for _ in range(5):
        assert client.get("/health").status_code == 200


# ---------------- API integration: token quota ---------------------------------------

def test_token_quota_records_the_answer_and_blocks_after(client, store, model,
                                                         monkeypatch):
    monkeypatch.setattr(config, "QUOTA_TOKENS_PER_DAY", EXPECTED_TOKENS)
    store.dense = {config.COLLECTION: [_hit("p1", 0.9)]}
    r1 = client.post("/search", json={"query": "config"}, headers=HEADERS)
    assert r1.status_code == 200
    assert r1.json()["tokens"] == EXPECTED_TOKENS
    # the delivered tokens landed in the principal's day consumption
    principal_name = acl.env_principal_name(KEY)
    day = int(time.time() // 86400)
    assert quotas._token_state[principal_name] == (day, EXPECTED_TOKENS)
    # the next request is rejected BEFORE the search runs
    r2 = client.post("/search", json={"query": "config"}, headers=HEADERS)
    assert r2.status_code == 429
    assert r2.json()["detail"]
    assert 1 <= int(r2.headers["retry-after"]) <= 86_400
    # no second embedding, no second store query for the blocked request
    assert model.calls == 1
    assert len(store.calls_to("dense_search")) == 1


def test_token_quota_below_the_cap_never_blocks(client, store, monkeypatch):
    monkeypatch.setattr(config, "QUOTA_TOKENS_PER_DAY", EXPECTED_TOKENS * 2 + 1)
    store.dense = {config.COLLECTION: [_hit("p1", 0.9)]}
    for _ in range(3):
        r = client.post("/search", json={"query": "config"}, headers=HEADERS)
        assert r.status_code == 200


def test_token_quota_on_search_does_not_touch_the_rate_state(client, store,
                                                             monkeypatch):
    """Only the token quota on: no rate-limit bucket is created."""
    monkeypatch.setattr(config, "QUOTA_TOKENS_PER_DAY", 10_000)
    store.dense = {config.COLLECTION: [_hit("p1", 0.9)]}
    r = client.post("/search", json={"query": "config"}, headers=HEADERS)
    assert r.status_code == 200
    assert quotas._rate_state == {}


# ---------------- indexer write hook ---------------------------------------------------

def _indexer_tenant_mode(monkeypatch, cap: int):
    """Isolation on with the given point cap; the flag reads live via config."""
    monkeypatch.setattr(config, "TENANT_ISOLATION", True)
    monkeypatch.setattr(config, "TENANT_MAX_POINTS", cap)


def _wire_indexer_store(monkeypatch, fake):
    monkeypatch.setattr(istore, "STORE", fake)
    monkeypatch.setattr(istore, "qdrant", FakeQdrant())
    monkeypatch.setattr(istore, "ensure_lex_collection", lambda name=None: True)


def test_indexer_cap_skips_a_full_tenant_batch(monkeypatch, capsys):
    """The tenant at the cap loses its batch (one stdout line); the other kb
    proceeds -- the skip must not stop the whole cycle."""
    _indexer_tenant_mode(monkeypatch, cap=2)
    fake = IndexerStore(counts={"tenant_team-a": 2, "tenant_team-b": 0})
    _wire_indexer_store(monkeypatch, fake)
    istore.upsert_points([_point("p1", "team-a"), _point("p2", "team-b")])
    out = capsys.readouterr().out
    assert "[quota] tenant team-a at cap 2, batch skipped" in out
    assert fake.upserts == [("tenant_team-b", ["p2"])]


def test_indexer_cap_allows_below_cap_and_caches_the_count(monkeypatch):
    _indexer_tenant_mode(monkeypatch, cap=10)
    fake = IndexerStore(counts={"tenant_team-a": 3})
    _wire_indexer_store(monkeypatch, fake)
    istore.upsert_points([_point("p1", "team-a")])
    assert fake.upserts == [("tenant_team-a", ["p1"])]
    assert fake.count_calls == ["tenant_team-a"]
    # the second batch within the TTL reuses the cached count: no second count
    istore.upsert_points([_point("p2", "team-a")])
    assert fake.upserts == [("tenant_team-a", ["p1"]), ("tenant_team-a", ["p2"])]
    assert fake.count_calls == ["tenant_team-a"]


def test_indexer_cap_unset_never_counts(monkeypatch):
    """Isolation on but the cap unset (0): the guard is a no-op, no count."""
    _indexer_tenant_mode(monkeypatch, cap=0)
    fake = IndexerStore()
    _wire_indexer_store(monkeypatch, fake)
    istore.upsert_points([_point("p1", "team-a")])
    assert fake.upserts == [("tenant_team-a", ["p1"])]
    assert fake.count_calls == []


def test_indexer_cap_off_never_counts(monkeypatch):
    """Isolation off: the cap variable is ignored, no count call, the
    historical single-pair write path."""
    monkeypatch.setattr(config, "TENANT_ISOLATION", False)
    monkeypatch.setattr(config, "TENANT_MAX_POINTS", 5)
    fake = IndexerStore()
    _wire_indexer_store(monkeypatch, fake)
    istore.upsert_points([_point("p1", "team-a")])
    assert fake.upserts == [(istore.COLLECTION, ["p1"])]
    assert fake.count_calls == []


def test_indexer_count_failure_does_not_block_the_write(monkeypatch):
    """A failed count must not block the write (the cap is a guard, not an
    accounting system) and is not cached: the next batch retries."""
    _indexer_tenant_mode(monkeypatch, cap=5)
    fake = IndexerStore()
    fake.fail_count = True
    _wire_indexer_store(monkeypatch, fake)
    istore.upsert_points([_point("p1", "team-a")])
    assert fake.upserts == [("tenant_team-a", ["p1"])]
    assert fake.count_calls == ["tenant_team-a"]