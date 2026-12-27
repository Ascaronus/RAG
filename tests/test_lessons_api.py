"""Agent Memory REST surface (ADR-0004): the five POST /lessons* endpoints.

In-process FastAPI over a fake vector store: every request goes through the
real routes, auth, services and the lessons JSON core (``rag.lessons``);
only the vector-store seam (``deps.STORE`` / ``deps.get_model``) is faked and
the side-effect directories (events journal) are isolated. The feature flag
is read at import time, so the settings+main modules are reloaded per test
(the tests/test_mcp_tools.py reload pattern); the teardown always reloads
with a clean env, so a lessons-enabled app can never leak into other tests.

Covers: the save contract (draft creation, empty-field 400, event_id
idempotency within a scope, content-hash duplicate, the possible_duplicates
hint, the scope completion rules), the hybrid search (confirmed-only default,
status filters, tags/min_confidence/TTL filters, the budget skip, the dense
degradation, stray dense hits, the response shape), the update/confirm/
invalidate lifecycle (revisions, immutability 409, ok:false/found:false),
the rights enforcement (read/write/confirm/revoke -> 403), the /status
lessons section, the quota-path registration, the startup fail-fast and the
byte-for-byte historical behaviour with the feature off.
"""
import importlib
import json
import types

import pytest
from fastapi.testclient import TestClient

from rag import acl, config, events, lessons, quotas
from rag.acl import AclError, Principal, RightError
from rag.api import deps, settings
from rag.api import main as main_mod
from rag.api.services import status as status_svc

# conftest.py sets RAG_API_KEYS to this value before any rag.* import
KEY = "test-key-do-not-use-123456"
HEADERS = {"x-api-key": KEY}

TEAM_A_KEY = "team-a-key-do-not-use"
TEAM_AB_KEY = "team-ab-key-do-not-use"
READER_KEY = "reader-key-do-not-use"

_LESSONS_ENV = ("RAG_LESSONS_ENABLED", "RAG_LESSONS_FILE",
                "RAG_LESSONS_COLLECTION", "RAG_LESSONS_SIM_THRESHOLD")


# ---------------- fakes ----------------------------------------------------------

class FakeStore:
    """``VectorStore`` stand-in for the lessons collection.

    Records every mutation and search call; ``results`` is the dense_search
    answer (Qdrant shape); ``error`` makes every method raise (the store
    outage the service must degrade through, never fail on).
    """

    def __init__(self, results=None, error=None):
        self.results = results if results is not None else {"result": []}
        self.error = error
        self.upserts: list[tuple] = []
        self.deletes: list[tuple] = []
        self.searches: list[dict] = []
        self.created: list[tuple] = []
        self.info_calls = 0

    def _check(self):
        if self.error is not None:
            raise self.error

    def collection_info(self, collection):
        self._check()
        self.info_calls += 1
        return {"result": {"status": "green", "points_count": 0}}

    def create_collection(self, collection, dim):
        self._check()
        self.created.append((collection, dim))
        return {"result": True}

    def upsert_points(self, collection, points):
        self._check()
        self.upserts.append((collection, points))
        return {"result": {"status": "completed"}}

    def delete_ids(self, collection, ids):
        self._check()
        self.deletes.append((collection, ids))
        return {"result": {}}

    def dense_search(self, collection, vector, flt=None, limit=10,
                     with_payload=True):
        self._check()
        self.searches.append({"collection": collection, "vector": vector,
                              "flt": flt, "limit": limit})
        return self.results


class FakeModel:
    """Embedding stand-in: deterministic vectors, the dimension is irrelevant
    (the fake store never compares vectors)."""

    def embed(self, texts):
        return [[0.1, 0.2, 0.3, 0.4] for _ in texts]


def _scoped_acl(monkeypatch, tmp_path, entries):
    """Install an ACL store parsed from a real file (the /documents pattern).

    The entries go through the production parser, so the scope and rights
    values carry the file normalization exactly like the service sees them.
    The env key stays in the store: the unscoped legacy full-access principal.
    RAG_ACL_FILE is unset so ``get_acl_store()`` serves the patched store.
    """
    monkeypatch.delenv("RAG_ACL_FILE", raising=False)
    path = tmp_path / "acl.json"
    path.write_text(json.dumps({"version": 1, "keys": entries}), encoding="utf-8")
    store = acl.build_store({KEY}, str(path))
    monkeypatch.setattr(deps, "ACL_STORE", store)
    return store


def _headers(key):
    return {"x-api-key": key}


# ---------------- fixtures --------------------------------------------------------

@pytest.fixture
def reload_app(monkeypatch, tmp_path):
    """Reload settings+main under a controlled env; yield the reload factory.

    ``RAG_LESSONS_ENABLED`` and friends are read once at module import, so
    every feature-on/off test must reload. The factory deletes the lessons
    env first, applies the given values, reloads settings then main (main
    reads the settings values at import) and returns the reloaded main
    module. The teardown reloads with a clean env, so the module state is
    the historical one for the tests that follow.
    """
    def _reload(env=None):
        for var in _LESSONS_ENV:
            monkeypatch.delenv(var, raising=False)
        for key, value in (env or {}).items():
            monkeypatch.setenv(key, value)
        importlib.reload(settings)
        importlib.reload(main_mod)
        return main_mod

    monkeypatch.delenv("RAG_ACL_FILE", raising=False)
    monkeypatch.setattr(events, "EVENTS_DIR", tmp_path / "events")
    yield _reload
    _reload()


def _env(tmp_path, **over):
    env = {
        "RAG_LESSONS_ENABLED": "1",
        "RAG_LESSONS_FILE": str(tmp_path / "lessons.json"),
        "RAG_LESSONS_COLLECTION": "lessons-test",
    }
    env.update(over)
    return env


@pytest.fixture
def app_env(reload_app, tmp_path, monkeypatch):
    """The feature-on app with the side-effect seams faked.

    Yields a namespace: ``main`` (the reloaded module), ``lessons_file``
    (the JSON store path), ``store`` (the fake vector store installed at
    ``deps.STORE``) and ``tmp_path``.
    """
    store = FakeStore()
    monkeypatch.setattr(deps, "STORE", store)
    monkeypatch.setattr(deps, "get_model", lambda *a, **k: FakeModel())
    main = reload_app(_env(tmp_path))
    return types.SimpleNamespace(
        main=main, store=store, tmp_path=tmp_path,
        lessons_file=tmp_path / "lessons.json")


def _client(app_env):
    return TestClient(app_env.main.app)


def _save(client, title="Retry the git fetch on stale lock",
          context="indexer sync failed with a lock error",
          solution="remove the stale lock and retry the sync",
          result="sync completed", **over):
    """One successful POST /lessons; the default content is unique enough
    that distinct calls never collide on the content hash."""
    payload = {"title": title, "context": context, "solution": solution,
               "result": result}
    payload.update(over)
    r = client.post("/lessons", json=payload, headers=HEADERS)
    assert r.status_code == 200, r.text
    return r.json()


def _confirm(client, rid):
    r = client.post("/lessons/confirm", json={"id": rid}, headers=HEADERS)
    assert r.status_code == 200, r.text
    return r.json()


def _journal(app_env, stream="api"):
    """Every journal event of one stream (the dir is isolated per test)."""
    out = []
    d = app_env.tmp_path / "events"
    for f in sorted(d.glob(f"{stream}-*.jsonl")) if d.exists() else []:
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                out.append(json.loads(line))
    return out


# ---------------- ACL rights: parsing and checking (unit) ------------------------

def test_rights_contract_tuple():
    assert acl.RIGHTS == ("read", "write", "confirm", "revoke")
    assert "rights" in acl._ENTRY_FIELDS


def test_parse_rights_absent_is_full_access():
    pairs = acl.parse_acl_file(json.dumps({"version": 1, "keys": [
        {"name": "a", "key": "k1"}]}), "acl.json")
    assert pairs[0][1].rights is None  # None = every right (legacy default)


def test_parse_rights_sorted_tuple():
    pairs = acl.parse_acl_file(json.dumps({"version": 1, "keys": [
        {"name": "a", "key": "k1", "rights": ["revoke", "read"]}]}), "acl.json")
    assert pairs[0][1].rights == ("read", "revoke")  # canonical order


def test_parse_rights_empty_list_rejected():
    with pytest.raises(AclError):
        acl.parse_acl_file(json.dumps({"version": 1, "keys": [
            {"name": "a", "key": "k1", "rights": []}]}), "acl.json")


def test_parse_rights_unknown_name_rejected():
    with pytest.raises(AclError):
        acl.parse_acl_file(json.dumps({"version": 1, "keys": [
            {"name": "a", "key": "k1", "rights": ["superuser"]}]}), "acl.json")


def test_parse_rights_not_a_list_rejected():
    with pytest.raises(AclError):
        acl.parse_acl_file(json.dumps({"version": 1, "keys": [
            {"name": "a", "key": "k1", "rights": "read"}]}), "acl.json")


def test_rights_part_of_the_scope_signature():
    one = Principal(name="a", rights=("read",))
    two = Principal(name="a", rights=("write",))
    none = Principal(name="a")
    assert one.scope_signature() != two.scope_signature()
    assert one.scope_signature() != none.scope_signature()


def test_check_right_none_holds_every_right():
    p = Principal(name="a")  # rights=None: the legacy full-access default
    for right in acl.RIGHTS:
        acl.check_right(p, right)  # must not raise


def test_check_right_missing_raises_a_scope_error():
    p = Principal(name="a", rights=("read",))
    with pytest.raises(RightError) as excinfo:
        acl.check_right(p, "write")
    assert isinstance(excinfo.value, acl.ScopeError)  # the 403 mapping holds
    assert "write" in str(excinfo.value)


# ---------------- POST /lessons: save ---------------------------------------------

def test_save_creates_a_draft(app_env):
    client = _client(app_env)
    body = _save(client, tags=["git"], author="agent-x", confidence=0.8)
    assert body["ok"] is True
    assert body["created"] is True
    assert body["duplicate"] is False
    assert body["status"] == "draft"
    assert body["revision"] == 1
    assert len(body["id"]) == 32  # uuid4 hex
    assert len(body["request_id"]) == 12
    store = lessons.load_store(str(app_env.lessons_file))
    rec = store[body["id"]]
    assert rec["status"] == "draft"
    assert rec["tags"] == ["git"]
    assert rec["confidence"] == 0.8


def test_save_empty_required_field_is_400(app_env):
    client = _client(app_env)
    r = client.post("/lessons", json={"title": "", "context": "c",
                                      "solution": "s"}, headers=HEADERS)
    assert r.status_code == 400


def test_save_401_without_a_key(app_env):
    r = _client(app_env).post("/lessons", json={"title": "t", "context": "c",
                                                "solution": "s"})
    assert r.status_code == 401


def test_save_event_id_idempotency(app_env):
    client = _client(app_env)
    first = _save(client, event_id="ev-1")
    second = _save(client, event_id="ev-1")
    assert first["created"] is True
    assert second["created"] is False
    assert second["duplicate"] is False  # idempotent re-delivery, not a dup
    assert second["id"] == first["id"]
    assert second["status"] == "draft"
    store = lessons.load_store(str(app_env.lessons_file))
    assert len(store) == 1


def test_save_idempotency_is_scoped(app_env):
    client = _client(app_env)
    a = _save(client, title="Lock retry note", context="lock error context",
              solution="remove lock then retry", event_id="ev-1")
    b = _save(client, title="Lock retry note", context="lock error context",
              solution="remove lock then retry", event_id="ev-1", kb="kb-x")
    # the same event id in a DIFFERENT access area is a different event
    assert b["created"] is True
    assert b["id"] != a["id"]


def test_save_same_content_is_a_duplicate(app_env):
    client = _client(app_env)
    first = _save(client)
    second = _save(client)  # same scope + same content hash
    assert second["created"] is False
    assert second["duplicate"] is True
    assert second["id"] == first["id"]
    store = lessons.load_store(str(app_env.lessons_file))
    assert len(store) == 1


def test_save_possible_duplicates_hint(app_env):
    client = _client(app_env)
    first = _save(client, title="Retry git fetch on stale lock",
                  context="indexer sync failed with lock error",
                  solution="remove stale lock then retry sync")
    second = _save(client, title="Retry git fetch with stale lock",
                   context="indexer sync failed with lock error now",
                   solution="remove the stale lock then retry the sync")
    assert second["created"] is True  # both records are kept
    assert second["duplicate"] is False  # different content hash
    dups = second["possible_duplicates"]
    assert [d["id"] for d in dups] == [first["id"]]
    assert set(dups[0]) == {"id", "title"}  # similarity stays internal
    rec = lessons.load_store(str(app_env.lessons_file))[second["id"]]
    assert rec["possible_duplicate"] is True


def test_save_scoped_key_single_value_completed(app_env, monkeypatch, tmp_path):
    _scoped_acl(monkeypatch, tmp_path, [
        {"name": "team-a", "key": TEAM_A_KEY, "kb": ["team-a"]},
    ])
    r = _client(app_env).post("/lessons", json={
        "title": "Scoped save", "context": "scope fill test",
        "solution": "the server completes the single allowed value"},
        headers=_headers(TEAM_A_KEY))
    assert r.status_code == 200, r.text
    rid = r.json()["id"]
    rec = lessons.load_store(str(app_env.lessons_file))[rid]
    assert rec["kb"] == "team-a"  # completed by the server


def test_save_scoped_key_multi_value_requires_explicit(app_env, monkeypatch,
                                                        tmp_path):
    _scoped_acl(monkeypatch, tmp_path, [
        {"name": "team-ab", "key": TEAM_AB_KEY, "kb": ["team-a", "team-b"]},
    ])
    r = _client(app_env).post("/lessons", json={
        "title": "Ambiguous scope", "context": "two allowed values",
        "solution": "no explicit kb given"}, headers=_headers(TEAM_AB_KEY))
    assert r.status_code == 400
    assert "explicit kb" in r.json()["detail"]


def test_save_explicit_out_of_scope_is_403(app_env, monkeypatch, tmp_path):
    _scoped_acl(monkeypatch, tmp_path, [
        {"name": "team-a", "key": TEAM_A_KEY, "kb": ["team-a"]},
    ])
    r = _client(app_env).post("/lessons", json={
        "title": "Foreign scope", "context": "kb team-b",
        "solution": "explicit out-of-scope value", "kb": "team-b"},
        headers=_headers(TEAM_A_KEY))
    assert r.status_code == 403


def test_save_requires_the_write_right(app_env, monkeypatch, tmp_path):
    _scoped_acl(monkeypatch, tmp_path, [
        {"name": "reader", "key": READER_KEY, "rights": ["read"]},
    ])
    r = _client(app_env).post("/lessons", json={
        "title": "Read only", "context": "no write right",
        "solution": "must be rejected"}, headers=_headers(READER_KEY))
    assert r.status_code == 403
    assert lessons.load_store(str(app_env.lessons_file)) == {}


def test_save_journals_metadata_only(app_env):
    client = _client(app_env)
    body = _save(client, title="Secret journal probe")
    r = client.post("/lessons/search", json={"query": "journal"},
                    headers={**HEADERS, "x-rag-channel": "MCP"})
    assert r.status_code == 200
    types_seen = [e.get("type") for e in _journal(app_env)]
    assert "lesson_save" in types_seen
    assert "lesson_search" in types_seen
    save_event = next(e for e in _journal(app_env)
                      if e.get("type") == "lesson_save")
    assert save_event["ok"] is True
    assert save_event["request_id"] == body["request_id"]
    assert save_event["principal"].startswith("legacy-")  # the env key name
    search_event = next(e for e in _journal(app_env)
                        if e.get("type") == "lesson_search")
    assert search_event["channel"] == "mcp"  # normalized, not verbatim
    assert search_event["query_preview"] == "journal"
    # the lesson CONTENT never reaches the journal
    dumped = json.dumps(_journal(app_env))
    assert "Secret journal probe" not in dumped


# ---------------- POST /lessons/search --------------------------------------------

def _confirmed(client, **over):
    body = _save(client, **over)
    assert _confirm(client, body["id"])["status"] == "confirmed"
    return body["id"]


def test_search_returns_confirmed_only(app_env):
    client = _client(app_env)
    confirmed = _confirmed(client, title="Confirmed lesson",
                           context="lock error resolved",
                           solution="remove stale lock retry")
    _save(client, title="Draft lesson", context="another draft context",
          solution="another draft solution")
    body = client.post("/lessons/search", json={"query": "stale lock"},
                       headers=HEADERS).json()
    ids = [h["id"] for h in body["results"]]
    assert confirmed in ids
    assert len(ids) == 1  # the draft is not issued by the default status
    hit = body["results"][0]
    assert hit["status"] == "confirmed"
    assert hit["rank"] == 1
    assert "tokens" in hit and hit["tokens"] > 0
    assert body["query"] == "stale lock"
    assert body["budget"] == config.MAX_CONTEXT_TOKENS
    assert body["tokens"] <= body["budget"]
    assert len(body["request_id"]) == 12


def test_search_empty_query_is_400_before_io(app_env):
    r = _client(app_env).post("/lessons/search", json={"query": "  "},
                              headers=HEADERS)
    assert r.status_code == 400
    assert app_env.store.searches == []  # no embedding, no store call


def test_search_status_list_debug(app_env):
    client = _client(app_env)
    draft = _save(client, title="Debug draft", context="draft for debug",
                  solution="debug list fetch")["id"]
    body = client.post("/lessons/search",
                       json={"query": "debug", "status": ["draft"]},
                       headers=HEADERS).json()
    assert [h["id"] for h in body["results"]] == [draft]
    assert app_env.store.searches == []  # the dense channel stays off


def test_search_unknown_status_is_400(app_env):
    r = _client(app_env).post("/lessons/search",
                              json={"query": "x", "status": ["bogus"]},
                              headers=HEADERS)
    assert r.status_code == 400


def test_search_hybrid_false_is_dense_only(app_env):
    client = _client(app_env)
    rid = _confirmed(client, title="Dense only lesson",
                     context="dense channel content",
                     solution="dense fetch answer")
    app_env.store.results = {"result": [{"id": rid, "score": 0.91}]}
    body = client.post("/lessons/search",
                       json={"query": "dense", "hybrid": False},
                       headers=HEADERS).json()
    assert body["hybrid"] is False
    assert body["lexical_hits"] == 0
    assert body["dense_hits"] == 1
    hit = body["results"][0]
    assert hit["id"] == rid
    assert hit["score"] == 0.91
    assert hit["dense_rank"] == 1
    assert hit["lex_rank"] == 0  # the lexical channel never ran


def test_search_dense_outage_degrades_to_lexical(app_env):
    client = _client(app_env)
    rid = _confirmed(client, title="Surviving lesson",
                     context="lexical only content",
                     solution="bm25 finds it anyway")
    app_env.store.error = RuntimeError("qdrant down")
    r = client.post("/lessons/search", json={"query": "lexical"},
                    headers=HEADERS)
    assert r.status_code == 200  # a store outage is never a 502 here
    body = r.json()
    assert body["dense_hits"] == 0
    assert [h["id"] for h in body["results"]] == [rid]
    assert body["hybrid"] is True
    warnings = [e for e in _journal(app_env)
                if e.get("type") == "error"
                and e.get("operation") == "lessons_dense"]
    assert warnings  # the degradation is journaled


def test_search_dense_only_with_outage_is_empty(app_env):
    client = _client(app_env)
    _confirmed(client, title="No lexical", context="hybrid off content",
               solution="dense down means nothing")
    app_env.store.error = RuntimeError("qdrant down")
    body = client.post("/lessons/search",
                       json={"query": "anything", "hybrid": False},
                       headers=HEADERS).json()
    assert body["results"] == []


def test_search_stray_dense_hit_is_dropped(app_env):
    client = _client(app_env)
    rid = _confirmed(client, title="Real lesson", context="real content",
                     solution="real solution text")
    app_env.store.results = {"result": [
        {"id": "stray-id", "score": 0.99},
        {"id": rid, "score": 0.80},
    ]}
    body = client.post("/lessons/search", json={"query": "real"},
                       headers=HEADERS).json()
    # the JSON file is the truth: a point without a record never surfaces
    assert [h["id"] for h in body["results"]] == [rid]
    assert body["dense_hits"] == 2  # the channel saw both, issued one


def test_search_filters_tags_confidence_ttl(app_env):
    client = _client(app_env)
    tagged = _confirmed(client, title="Tagged lesson", context="tag a",
                        solution="tags any semantics", tags=["alpha"],
                        confidence=0.9)
    other = _confirmed(client, title="Other lesson", context="tag b",
                       solution="different content here", tags=["beta"])
    low = _confirmed(client, title="Low confidence", context="low conf",
                     solution="filtered by confidence", confidence=0.2)
    plain = _confirmed(client, title="No confidence", context="no conf",
                       solution="strict min confidence filter",
                       tags=["alpha"])
    body = client.post("/lessons/search", json={
        "query": "lesson", "tags": ["alpha"], "min_confidence": 0.5},
        headers=HEADERS).json()
    ids = {h["id"] for h in body["results"]}
    assert tagged in ids
    # ANY semantics: "beta" does not intersect; 0.2 < 0.5; and the strict
    # min_confidence filter rejects a record WITHOUT a confidence field
    assert other not in ids and low not in ids and plain not in ids

    # TTL-expired records stay in the file but never surface
    store = lessons.load_store(str(app_env.lessons_file))
    store[tagged]["expires_at"] = "2020-01-01T00:00:00+00:00"
    lessons.save_store(store, str(app_env.lessons_file))
    body = client.post("/lessons/search", json={"query": "tagged"},
                       headers=HEADERS).json()
    assert tagged not in {h["id"] for h in body["results"]}


def test_search_kb_repo_narrowing(app_env):
    client = _client(app_env)
    kb1 = _confirmed(client, title="Kb one", context="kb one content",
                     solution="narrow one", kb="kb-1")
    _confirmed(client, title="Kb two", context="kb two content",
               solution="narrow two", kb="kb-2")
    body = client.post("/lessons/search",
                       json={"query": "narrow", "kb": "kb-1"},
                       headers=HEADERS).json()
    assert [h["id"] for h in body["results"]] == [kb1]


def test_search_top_k_clamped_to_one_minimum(app_env):
    client = _client(app_env)
    _confirmed(client, title="First of many", context="clamp context",
               solution="clamp solution a")
    _confirmed(client, title="Second of many", context="clamp context two",
               solution="clamp solution b")
    body = client.post("/lessons/search",
                       json={"query": "clamp", "top_k": 0},
                       headers=HEADERS).json()
    assert len(body["results"]) == 1  # top_k 0 clamps to 1


def test_search_budget_skips_oversized_hits(app_env):
    client = _client(app_env)
    _confirmed(client, title="Long lesson", context="budget context",
               solution="budget solution text that is fairly long")
    body = client.post("/lessons/search",
                       json={"query": "budget", "max_tokens": 4},
                       headers=HEADERS).json()
    # a hit that does not fit is SKIPPED (not truncated, not an error)
    assert body["results"] == []
    assert body["tokens"] == 0
    assert body["budget"] == 4
    # a larger max_tokens is clamped to the context cap, never above it
    body = client.post("/lessons/search",
                       json={"query": "budget", "max_tokens": 10**9},
                       headers=HEADERS).json()
    assert body["budget"] == config.MAX_CONTEXT_TOKENS
    assert len(body["results"]) == 1


def test_search_out_of_scope_filter_is_403_before_io(app_env, monkeypatch,
                                                     tmp_path):
    _scoped_acl(monkeypatch, tmp_path, [
        {"name": "team-a", "key": TEAM_A_KEY, "kb": ["team-a"]},
    ])
    r = _client(app_env).post("/lessons/search",
                              json={"query": "x", "kb": "team-b"},
                              headers=_headers(TEAM_A_KEY))
    assert r.status_code == 403
    assert app_env.store.searches == []  # decided before any storage read


def test_search_scoped_key_sees_only_its_own_records(app_env, monkeypatch,
                                                     tmp_path):
    client = _client(app_env)
    own = _confirmed(client, title="Own kb lesson", context="own content",
                     solution="visible to team a", kb="team-a")
    foreign = _confirmed(client, title="Foreign kb lesson",
                         context="foreign content",
                         solution="invisible to team a", kb="team-b")
    _scoped_acl(monkeypatch, tmp_path, [
        {"name": "team-a", "key": TEAM_A_KEY, "kb": ["team-a"]},
    ])
    body = client.post("/lessons/search", json={"query": "lesson"},
                       headers=_headers(TEAM_A_KEY)).json()
    ids = {h["id"] for h in body["results"]}
    assert own in ids
    assert foreign not in ids
    # a dense hit outside the corpus cannot smuggle the foreign record in
    app_env.store.results = {"result": [{"id": foreign, "score": 0.9}]}
    body = client.post("/lessons/search", json={"query": "lesson"},
                       headers=_headers(TEAM_A_KEY)).json()
    assert foreign not in {h["id"] for h in body["results"]}


def test_search_requires_the_read_right(app_env, monkeypatch, tmp_path):
    _scoped_acl(monkeypatch, tmp_path, [
        {"name": "writer", "key": "writer-key-do-not-use",
         "rights": ["write"]},
    ])
    r = _client(app_env).post("/lessons/search", json={"query": "x"},
                              headers=_headers("writer-key-do-not-use"))
    assert r.status_code == 403


# ---------------- POST /lessons/update --------------------------------------------

def test_update_bumps_the_revision_and_keeps_history(app_env):
    client = _client(app_env)
    rid = _save(client, title="Original title", context="original context",
                solution="original solution")["id"]
    r = client.post("/lessons/update", json={"id": rid, "title": "New title"},
                    headers=HEADERS)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["ok"] is True
    assert body["id"] == rid
    assert body["revision"] == 2
    rec = lessons.load_store(str(app_env.lessons_file))[rid]
    assert rec["title"] == "New title"
    assert rec["context"] == "original context"  # untouched fields survive
    assert len(rec["history"]) == 1  # the pre-change snapshot is kept


def test_update_confirmed_is_409(app_env):
    client = _client(app_env)
    rid = _save(client, title="Immutable", context="confirmed content",
                solution="cannot edit")["id"]
    _confirm(client, rid)
    r = client.post("/lessons/update", json={"id": rid, "title": "Nope"},
                    headers=HEADERS)
    assert r.status_code == 409


def test_update_revoked_is_409(app_env):
    client = _client(app_env)
    rid = _save(client, title="Withdrawn", context="revoked content",
                solution="cannot edit")["id"]
    r = client.post("/lessons/invalidate", json={"id": rid}, headers=HEADERS)
    assert r.status_code == 200
    r = client.post("/lessons/update", json={"id": rid, "title": "Nope"},
                    headers=HEADERS)
    assert r.status_code == 409


def test_update_unknown_id_is_found_false(app_env):
    r = _client(app_env).post("/lessons/update",
                              json={"id": "no-such-id", "title": "X"},
                              headers=HEADERS)
    assert r.status_code == 200
    body = r.json()
    assert body == {"ok": False, "found": False, "request_id": body["request_id"]}


def test_update_without_fields_is_400(app_env):
    client = _client(app_env)
    rid = _save(client, title="No changes", context="bare update",
                solution="nothing to change")["id"]
    r = client.post("/lessons/update", json={"id": rid}, headers=HEADERS)
    assert r.status_code == 400


def test_update_invisible_id_looks_unknown(app_env, monkeypatch, tmp_path):
    client = _client(app_env)
    foreign = _save(client, title="Foreign record", context="other kb",
                    solution="not yours", kb="team-b")["id"]
    _scoped_acl(monkeypatch, tmp_path, [
        {"name": "team-a", "key": TEAM_A_KEY, "kb": ["team-a"]},
    ])
    r = client.post("/lessons/update",
                    json={"id": foreign, "title": "Denied"},
                    headers=_headers(TEAM_A_KEY))
    # never a 404: an invisible record is indistinguishable from an unknown one
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is False
    assert body["found"] is False


def test_update_requires_the_write_right(app_env, monkeypatch, tmp_path):
    client = _client(app_env)
    rid = _save(client, title="Write required", context="rights check",
                solution="update as reader")["id"]
    _scoped_acl(monkeypatch, tmp_path, [
        {"name": "reader", "key": READER_KEY, "rights": ["read"]},
    ])
    r = client.post("/lessons/update",
                    json={"id": rid, "title": "Denied"},
                    headers=_headers(READER_KEY))
    assert r.status_code == 403


# ---------------- POST /lessons/confirm -------------------------------------------

def test_confirm_indexes_the_record(app_env):
    client = _client(app_env)
    rid = _save(client, title="Confirm me", context="indexing content",
                solution="point appears", kb="kb-c", repo="org/app")["id"]
    body = _confirm(client, rid)
    assert body["status"] == "confirmed"
    assert body["id"] == rid
    assert app_env.store.upserts  # the dense point was written
    collection, points = app_env.store.upserts[0]
    assert collection == "lessons-test"
    point = points[0]
    assert point["id"] == rid
    assert point["payload"] == {"kb": "kb-c", "repo": "org/app",
                                "status": "confirmed"}


def test_confirm_twice_is_a_noop(app_env):
    client = _client(app_env)
    rid = _save(client, title="Double confirm", context="no-op content",
                solution="status stays confirmed")["id"]
    _confirm(client, rid)
    body = _confirm(client, rid)
    assert body["status"] == "confirmed"
    rec = lessons.load_store(str(app_env.lessons_file))[rid]
    assert rec["revision"] == 1  # a no-op confirms nothing new


def test_confirm_revoked_is_409(app_env):
    client = _client(app_env)
    rid = _save(client, title="Revoked first", context="confirm conflict",
                solution="must be rejected")["id"]
    client.post("/lessons/invalidate", json={"id": rid}, headers=HEADERS)
    r = client.post("/lessons/confirm", json={"id": rid}, headers=HEADERS)
    assert r.status_code == 409


def test_confirm_unknown_id_is_found_false(app_env):
    r = _client(app_env).post("/lessons/confirm", json={"id": "nope"},
                              headers=HEADERS)
    assert r.status_code == 200
    assert r.json()["found"] is False


def test_confirm_requires_the_confirm_right(app_env, monkeypatch, tmp_path):
    client = _client(app_env)
    rid = _save(client, title="Confirm right", context="rights check",
                solution="confirm as writer")["id"]
    _scoped_acl(monkeypatch, tmp_path, [
        {"name": "writer", "key": "writer-key-do-not-use",
         "rights": ["write"]},
    ])
    r = client.post("/lessons/confirm", json={"id": rid},
                    headers=_headers("writer-key-do-not-use"))
    assert r.status_code == 403


# ---------------- POST /lessons/invalidate ----------------------------------------

def test_invalidate_default_revoked_deindexes(app_env):
    client = _client(app_env)
    rid = _confirmed(client, title="Withdraw me", context="deindex content",
                     solution="point removed")
    r = client.post("/lessons/invalidate", json={"id": rid}, headers=HEADERS)
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["ok"] is True
    assert body["status"] == "revoked"
    assert app_env.store.deletes == [("lessons-test", [rid])]


def test_invalidate_stale(app_env):
    client = _client(app_env)
    rid = _save(client, title="Age out", context="stale content",
                solution="mark stale")["id"]
    r = client.post("/lessons/invalidate",
                    json={"id": rid, "status": "stale",
                          "reason": "superseded"}, headers=HEADERS)
    assert r.status_code == 200, r.text
    assert r.json()["status"] == "stale"
    rec = lessons.load_store(str(app_env.lessons_file))[rid]
    assert rec["invalidated_reason"] == "superseded"


def test_invalidate_bad_status_is_400(app_env):
    client = _client(app_env)
    rid = _save(client, title="Bad status", context="validation content",
                solution="unknown name")["id"]
    r = client.post("/lessons/invalidate",
                    json={"id": rid, "status": "deleted"}, headers=HEADERS)
    assert r.status_code == 400


def test_invalidate_unknown_id_is_found_false(app_env):
    r = _client(app_env).post("/lessons/invalidate", json={"id": "nope"},
                              headers=HEADERS)
    assert r.status_code == 200
    assert r.json()["found"] is False


def test_invalidate_requires_the_revoke_right(app_env, monkeypatch, tmp_path):
    client = _client(app_env)
    rid = _save(client, title="Revoke right", context="rights check",
                solution="invalidate as confirmer")["id"]
    _scoped_acl(monkeypatch, tmp_path, [
        {"name": "confirmer", "key": "confirmer-key-do-not-use",
         "rights": ["confirm"]},
    ])
    r = client.post("/lessons/invalidate", json={"id": rid},
                    headers=_headers("confirmer-key-do-not-use"))
    assert r.status_code == 403


# ---------------- POST /status: the lessons section -------------------------------

def _stub_status(monkeypatch):
    monkeypatch.setattr(status_svc, "build_status",
                        lambda principal=None: {"collection": "code"})


def test_status_has_the_lessons_section(app_env, monkeypatch):
    client = _client(app_env)
    _save(client, title="Draft count", context="status draft",
          solution="draft count")
    _confirmed(client, title="Confirmed count", context="status confirmed",
               solution="confirmed count")
    _stub_status(monkeypatch)
    r = client.post("/status", headers=HEADERS)
    assert r.status_code == 200
    body = r.json()
    assert body["collection"] == "code"
    assert body["lessons"] == {
        "enabled": True,
        "records": 2,
        "by_status": {"draft": 1, "confirmed": 1, "stale": 0, "revoked": 0},
    }


def test_status_omits_the_section_on_a_broken_file(app_env, monkeypatch):
    _stub_status(monkeypatch)
    app_env.lessons_file.write_text("{ broken", encoding="utf-8")
    r = _client(app_env).post("/status", headers=HEADERS)
    assert r.status_code == 200  # best effort: never fails /status
    assert "lessons" not in r.json()


def test_status_without_the_feature_has_no_section(reload_app, monkeypatch):
    main = reload_app()  # no lessons env: the historical state
    _stub_status(monkeypatch)
    r = TestClient(main.app).post("/status", headers=HEADERS)
    assert r.status_code == 200
    assert "lessons" not in r.json()


# ---------------- quota middleware scope ------------------------------------------

def test_quota_paths_with_the_feature_on(app_env):
    assert {"/lessons", "/lessons/search", "/lessons/update",
            "/lessons/confirm", "/lessons/invalidate"} <= main_mod._QUOTA_PATHS
    assert "/lessons/search" in main_mod._TOKEN_PATHS


def test_quota_paths_without_the_feature_are_untouched(reload_app):
    reload_app()  # feature off: the historical scope, byte-for-byte
    assert not any(p.startswith("/lessons") for p in main_mod._QUOTA_PATHS)
    assert main_mod._TOKEN_PATHS == frozenset({"/search"})


def test_lessons_search_counts_towards_the_rate_limit(app_env, monkeypatch):
    monkeypatch.setattr(config, "RATE_LIMIT_RPM", 1)
    quotas.reset_state()
    client = _client(app_env)
    r1 = client.post("/lessons/search", json={"query": "rate"},
                     headers=HEADERS)
    r2 = client.post("/lessons/search", json={"query": "rate"},
                     headers=HEADERS)
    quotas.reset_state()
    assert r1.status_code == 200
    assert r2.status_code == 429  # the lessons paths share the scope


# ---------------- startup: fail-fast and best-effort accelerator ------------------

def test_startup_fails_fast_on_a_broken_store(reload_app, tmp_path,
                                               monkeypatch):
    lessons_file = tmp_path / "lessons.json"
    lessons_file.write_text("{ broken json", encoding="utf-8")
    reload_app(_env(tmp_path))
    monkeypatch.setattr(deps, "STORE", FakeStore())
    with pytest.raises(RuntimeError):
        main_mod._lessons_startup()


def test_startup_tolerates_a_store_outage(reload_app, tmp_path, monkeypatch):
    reload_app(_env(tmp_path))  # the lessons file is absent: an empty store
    monkeypatch.setattr(deps, "STORE",
                        FakeStore(error=RuntimeError("qdrant down")))
    main_mod._lessons_startup()  # best effort: must not raise


def test_startup_reconciles_confirmed_points(reload_app, tmp_path,
                                             monkeypatch):
    lessons_file = tmp_path / "lessons.json"
    rec = lessons.confirm_record(
        lessons.new_record(title="Reconcile me", context="startup content",
                           solution="reindexed at boot"))
    lessons.save_store({rec["id"]: rec}, str(lessons_file))
    reload_app(_env(tmp_path))
    store = FakeStore()
    monkeypatch.setattr(deps, "STORE", store)
    monkeypatch.setattr(deps, "get_model", lambda *a, **k: FakeModel())
    main_mod._lessons_startup()
    assert store.upserts and store.upserts[0][0] == "lessons-test"
    point = store.upserts[0][1][0]
    assert point["id"] == rec["id"]
    assert point["payload"]["status"] == "confirmed"


def test_startup_runs_the_hook_inside_the_app(app_env):
    with TestClient(app_env.main.app):
        pass
    assert app_env.store.info_calls >= 1  # ensure_ready ran at startup


# ---------------- the feature is off by default -----------------------------------

def test_feature_off_endpoints_are_absent(reload_app):
    main = reload_app()  # no lessons env: byte-for-byte historical behaviour
    client = TestClient(main.app)
    for path, payload in (("/lessons", {"title": "t", "context": "c",
                                        "solution": "s"}),
                          ("/lessons/search", {"query": "x"}),
                          ("/lessons/update", {"id": "x", "title": "y"}),
                          ("/lessons/confirm", {"id": "x"}),
                          ("/lessons/invalidate", {"id": "x"})):
        assert client.post(path, json=payload, headers=HEADERS).status_code \
            == 404, path
    assert not any(p.startswith("/lessons") for p in main._QUOTA_PATHS)
