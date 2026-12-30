"""SqliteStore contract and functional tests (plan item 47, step D2b).

The response shapes are asserted against what the CALLERS parse (the API
services, the indexer, the backfill), not against QdrantStore itself:

- ``collection_info()["result"]``: ``points_count`` / ``indexed`` /
  ``config.params.vectors.size`` (status.py, indexer's ensure_collection);
- search / get_points / scroll: ``{"result": [{"id", "payload", "version",
  ...}]}`` and ``{"result": {"points", "next_page_offset"}}``
  (search.py, results.py, backfill.py);
- ``count()["result"]["count"]`` and ``facet()["result"]["hits"]`` with
  ``value``/``count`` (status.py, lexical_channel.py);
- errors: ``"HTTP 404" in str(e)`` (the indexer's collection probes).

Filters go through the REAL ``build_filter`` of the API so the covered subset
is exactly the one the pipeline produces. The last section runs the document
surface (``services.documents``) against the REAL backend with scoped
principals: the forced kb/source/repo clauses decide what the service can
see, on the storage side.
"""
import threading

import pytest
from fastapi import HTTPException

from rag import lexical
from rag.acl import Principal
from rag.api import deps
from rag.api.services import documents as documents_svc
from rag.api.services.filters import build_filter
from rag.sqlite_store import SqliteStore, SqliteStoreError
from rag.store import QdrantStore, VectorStore, get_store, reset_stores


@pytest.fixture
def store(tmp_path):
    s = SqliteStore(str(tmp_path / "rag.sqlite"))
    yield s
    s.close()


@pytest.fixture(autouse=True)
def _reset_store_singleton():
    # the singleton is process-wide: never leak a sqlite backend into the
    # other test modules (test_store.py expects the qdrant default)
    reset_stores()
    yield
    reset_stores()


def _fts5_available():
    import sqlite3
    try:
        conn = sqlite3.connect(":memory:")
        conn.execute("CREATE VIRTUAL TABLE _probe USING fts5(x)")
        return True
    except Exception:
        return False
    finally:
        conn.close()


def _point(pid: str, vec: list[float], **payload) -> dict:
    return {"id": pid, "vector": vec, "payload": payload}


# --- protocol conformance ---------------------------------------------------------

def test_sqlite_store_implements_every_protocol_method():
    protocol_methods = {name for name in vars(VectorStore) if not name.startswith("_")}
    assert protocol_methods, "the protocol declares no methods"
    missing = protocol_methods - set(dir(SqliteStore))
    assert not missing, f"missing: {sorted(missing)}"


# --- collection management ----------------------------------------------------------

def test_create_collection_and_info_shape(store):
    store.create_collection("code", 4)
    info = store.collection_info("code")
    assert set(info.keys()) == {"result"}
    result = info["result"]
    # status.py reads points_count/indexed; the indexer's ensure_collection
    # reads config.params.vectors.size
    assert result["points_count"] == 0
    assert result["indexed"] is True
    assert result["config"]["params"]["vectors"]["size"] == 4
    assert result["config"]["params"]["vectors"]["distance"] == "Cosine"


def test_create_collection_same_dim_is_a_noop(store):
    store.create_collection("code", 4)
    assert store.create_collection("code", 4) == {"result": True}
    assert store.collection_info("code")["result"]["config"]["params"]["vectors"]["size"] == 4


def test_create_collection_other_dim_raises(store):
    store.create_collection("code", 4)
    with pytest.raises(SqliteStoreError) as excinfo:
        store.create_collection("code", 8)
    assert "HTTP 409" in str(excinfo.value)


def test_collection_info_missing_raises_the_404_shape(store):
    # the indexer's ensure_collection relies on "HTTP 404" in str(e)
    with pytest.raises(RuntimeError) as excinfo:
        store.collection_info("code")
    assert "HTTP 404" in str(excinfo.value)


def test_delete_collection_and_recreate(store):
    store.create_collection("code", 2)
    store.upsert_points("code", [_point("a", [1.0, 0.0], text="x")])
    assert store.delete_collection("code") == {"result": True}
    with pytest.raises(SqliteStoreError):
        store.collection_info("code")
    # the fresh collection is empty: the old points are gone
    store.create_collection("code", 2)
    assert store.collection_info("code")["result"]["points_count"] == 0


def test_put_payload_index_is_a_noop(store):
    store.create_collection("code", 2)
    assert store.put_payload_index("code", "kb", "keyword") == {"result": True}
    # unknown collections still 404 (Qdrant fidelity)
    with pytest.raises(SqliteStoreError):
        store.put_payload_index("nope", "kb", "keyword")


# --- points ---------------------------------------------------------------------------

def test_upsert_get_points_shapes(store):
    store.create_collection("code", 2)
    store.upsert_points("code", [
        _point("a", [1.0, 0.0], text="alpha", repo="o/r"),
        _point("b", [0.0, 1.0], text="beta", repo="o/r"),
    ])
    # upsert is an insert-or-replace: the same id overwrites
    store.upsert_points("code", [_point("a", [1.0, 0.0], text="alpha2", repo="o/r")])
    assert store.collection_info("code")["result"]["points_count"] == 2

    res = store.get_points("code", ["a", "b", "missing"])
    assert set(res.keys()) == {"result"}
    by_id = {p["id"]: p for p in res["result"]}
    assert set(by_id.keys()) == {"a", "b"}  # the missing id is skipped
    assert by_id["a"]["payload"]["text"] == "alpha2"
    assert "version" in by_id["a"]
    # with_payload as a field list: only the requested keys (results.hydrate_texts)
    res = store.get_points("code", ["a"], ["text", "repo"])
    assert set(res["result"][0]["payload"].keys()) == {"text", "repo"}
    # with_payload=False: no payload key at all
    res = store.get_points("code", ["a"], with_payload=False)
    assert "payload" not in res["result"][0]


def test_set_payload_merges_and_is_idempotent(store):
    # the backfill contract: stamping the same kb twice changes nothing
    store.create_collection("code", 2)
    store.upsert_points("code", [_point("a", [1.0, 0.0], text="x"),
                                 _point("b", [0.0, 1.0], text="y")])
    store.set_payload("code", {"kb": "team-a"}, ["a", "b"])
    store.set_payload("code", {"kb": "team-a"}, ["a", "b"])
    res = store.get_points("code", ["a", "b"], ["kb"])
    assert {p["payload"]["kb"] for p in res["result"]} == {"team-a"}
    # unknown ids are skipped, not an error
    store.set_payload("code", {"kb": "x"}, ["missing"])


def test_scroll_pagination_and_projection(store):
    store.create_collection("code", 2)
    store.upsert_points("code", [
        _point(f"p{i}", [1.0, float(i)], text=f"t{i}", repo="o/r", source="git")
        for i in range(5)
    ])
    # full pagination by the point-id offset (the backfill contract)
    seen, offset = [], None
    while True:
        res = store.scroll("code", limit=2, offset=offset)
        result = res["result"]
        assert set(result.keys()) == {"points", "next_page_offset"}
        for p in result["points"]:
            assert set(p.keys()) >= {"id", "payload", "version"}
            seen.append(p["id"])
        offset = result["next_page_offset"]
        if not offset:
            break
    assert seen == ["p0", "p1", "p2", "p3", "p4"]  # id order, every point once
    # with_payload=False: no payload; with_payload=[fields]: a subset
    res = store.scroll("code", limit=1, with_payload=False)
    assert "payload" not in res["result"]["points"][0]
    res = store.scroll("code", limit=1, with_payload=["source"])
    assert set(res["result"]["points"][0]["payload"].keys()) == {"source"}


def test_delete_ids(store):
    store.create_collection("code", 2)
    store.upsert_points("code", [_point("a", [1.0, 0.0], text="x"),
                                 _point("b", [0.0, 1.0], text="y")])
    assert store.delete_ids("code", ["a"]) == {"result": {}}
    assert store.collection_info("code")["result"]["points_count"] == 1
    assert store.get_points("code", ["a"])["result"] == []


# --- dense search -----------------------------------------------------------------------

def test_dense_search_ranking_on_small_vectors(store):
    store.create_collection("code", 3)
    store.upsert_points("code", [
        _point("same", [1.0, 0.0, 0.0], text="identical"),
        _point("orth", [0.0, 1.0, 0.0], text="orthogonal"),
    ])
    res = store.dense_search("code", [1.0, 0.0, 0.0], None, 10)
    assert set(res.keys()) == {"result"}
    hits = res["result"]
    assert [h["id"] for h in hits] == ["same", "orth"]  # sorted by score desc
    for h in hits:
        assert set(h.keys()) >= {"score", "id", "payload", "version"}
    assert hits[0]["score"] == pytest.approx(1.0)  # the identical vector
    assert hits[1]["score"] == pytest.approx(0.0)  # the orthogonal one
    # a zero-norm stored vector scores 0.0, never NaN
    store.upsert_points("code", [_point("zero", [0.0, 0.0, 0.0], text="z")])
    res = store.dense_search("code", [1.0, 0.0, 0.0], None, 10)
    zero = next(h for h in res["result"] if h["id"] == "zero")
    assert zero["score"] == 0.0
    # with_payload=False drops the payload
    res = store.dense_search("code", [1.0, 0.0, 0.0], None, 1, with_payload=False)
    assert "payload" not in res["result"][0]


def test_dense_search_filter_and_limit(store):
    store.create_collection("code", 2)
    for i in range(6):
        store.upsert_points("code", [_point(f"p{i}", [1.0, float(i)],
                                            text="x", source="git" if i % 2 else "kiwi")])
    res = store.dense_search("code", [1.0, 0.0], None, 3)
    assert len(res["result"]) == 3  # the limit caps the brute-force scan
    flt = {"must": [{"key": "source", "match": {"value": "kiwi"}}]}
    res = store.dense_search("code", [1.0, 0.0], flt, 10)
    assert {h["payload"]["source"] for h in res["result"]} == {"kiwi"}


# --- filters: the real build_filter output ------------------------------------------------

def _filter_store(store):
    store.create_collection("code", 2)
    store.upsert_points("code", [
        _point("g1", [1.0, 0.0], text="code one", source="git", repo="org/repo",
               kind="code", kb="default", path="src/app.py", token_count=10),
        _point("g2", [0.9, 0.1], text="code two", source="git", repo="other/repo",
               kind="code", kb="default", path="tests/test_app.py", token_count=20),
        _point("y1", [0.0, 1.0], text="a bug", source="youtrack", repo="youtrack.example.com",
               kind="issue", kb="default", path="TM-42", token_count=30),
    ])


def test_filter_source_kind_kb(store):
    _filter_store(store)
    for flt_in, expected in (
        ({"source": "git"}, {"g1", "g2"}),
        ({"kind": "issue"}, {"y1"}),
        ({"kb": "default"}, {"g1", "g2", "y1"}),
        ({"source": "git", "kind": "code"}, {"g1", "g2"}),
    ):
        flt = build_filter(flt_in, [])
        got = {h["id"] for h in store.dense_search("code", [1.0, 0.0], flt, 10)["result"]}
        assert got == expected, flt_in
        assert store.count("code", flt)["result"]["count"] == len(expected)
        assert {h["id"] for h in store.scroll("code", flt=flt, limit=10)["result"]["points"]} == expected


def test_filter_path_prefix(store):
    _filter_store(store)
    # build_filter encodes path_prefix as match(text); the store evaluates it
    # as a prefix (the contract documented in services/filters.py)
    flt = build_filter({"path_prefix": "tests/"}, [])
    got = {h["id"] for h in store.dense_search("code", [1.0, 0.0], flt, 10)["result"]}
    assert got == {"g2"}
    flt = build_filter({"path_prefix": "src/"}, [])
    got = {h["id"] for h in store.dense_search("code", [1.0, 0.0], flt, 10)["result"]}
    assert got == {"g1"}


def test_filter_max_tokens_range(store):
    _filter_store(store)
    flt = build_filter({"max_tokens": 25}, [])
    got = {h["id"] for h in store.dense_search("code", [1.0, 0.0], flt, 10)["result"]}
    assert got == {"g1", "g2"}  # token_count 10 and 20 pass, 30 does not


def test_filter_space_title_url_and_updated_window(store):
    # the external-source keys and the update window: space/url exact, title
    # a prefix (the match.text contract of path_prefix), updated_ts a range;
    # a point without the field never matches (the honest absent-field shape)
    store.create_collection("code", 2)
    store.upsert_points("code", [
        _point("d1", [1.0, 0.0], text="api guide", source="youtrack",
               repo="youtrack.example.com", kind="issue", kb="default",
               path="TM-1", space="PROJ", title="API guide",
               url="https://x.example/api", updated_ts=1000),
        _point("d2", [0.0, 1.0], text="faq", source="youtrack",
               repo="youtrack.example.com", kind="issue", kb="default",
               path="TM-2", space="SUPPORT", title="FAQ",
               url="https://x.example/faq", updated_ts=5000),
        _point("d3", [0.5, 0.5], text="nodate", source="git",
               repo="org/repo", kind="code", kb="default", path="src/a.py"),
    ])

    def ids(**flt_in):
        flt = build_filter(flt_in, [])
        got = {h["id"] for h in store.dense_search("code", [1.0, 0.0], flt, 10)["result"]}
        return got

    assert ids(space="PROJ") == {"d1"}
    assert ids(space=["PROJ", "SUPPORT"]) == {"d1", "d2"}
    assert ids(title="API") == {"d1"}  # prefix, like path_prefix
    assert ids(url="https://x.example/faq") == {"d2"}
    assert ids(updated_from=2000) == {"d2"}
    assert ids(updated_to=2000) == {"d1"}
    assert ids(updated_from=1000, updated_to=2000) == {"d1"}
    assert ids(space="PROJ", updated_from=2000) == set()
    # the count path evaluates the same constraints
    flt = build_filter({"space": "PROJ"}, [])
    assert store.count("code", flt)["result"]["count"] == 1


def test_filter_repo_allowlist_shape(store):
    _filter_store(store)
    # no explicit repo: the allow-list keeps the listed repos + non-git sources
    flt = build_filter({}, ["org/repo"])
    got = {h["id"] for h in store.dense_search("code", [1.0, 0.0], flt, 10)["result"]}
    assert got == {"g1", "y1"}  # g2 (other/repo, git) is dropped, y1 (youtrack) kept
    # an explicit repo is hard: external sources drop out
    flt = build_filter({"repo": "org/repo"}, [])
    got = {h["id"] for h in store.dense_search("code", [1.0, 0.0], flt, 10)["result"]}
    assert got == {"g1"}


# --- TB-63: the history filter shapes are evaluated by the sqlite backend ----------

def _history_store(store):
    store.create_collection("code", 2)
    store.upsert_points("code", [
        # a current point: no is_history key at all
        _point("cur", [1.0, 0.0], text="current", repo="o/r", source="git",
               kind="code", kb="default", path="src/app.py", token_count=10),
        # two history points on different branches and timestamps
        _point("h1", [0.0, 1.0], text="old one", repo="o/r", source="git",
               kind="code", kb="default", path="src/app.py", token_count=10,
               is_history=True, branch="main", commit_ts=1000),
        _point("h2", [0.0, 1.0], text="old two", repo="o/r", source="git",
               kind="code", kb="default", path="src/app.py", token_count=10,
               is_history=True, branch="dev", commit_ts=3000),
    ])


def test_filter_history_scope_shapes(store):
    _history_store(store)
    # absent and "current": the must_not clause hides the history points
    for flt_in in ({}, {"history": "current"}):
        flt = build_filter(flt_in, [])
        assert {"must_not": {"key": "is_history", "match": {"value": True}}} in flt["must"]
        got = {p["id"] for p in store.scroll("code", flt=flt, limit=10)["result"]["points"]}
        assert got == {"cur"}, flt_in
        got = {h["id"] for h in store.dense_search("code", [1.0, 0.0], flt, 10)["result"]}
        assert got == {"cur"}, flt_in
        assert store.count("code", flt)["result"]["count"] == 1
    # "history": the must clause selects only the history points
    flt = build_filter({"history": "history"}, [])
    got = {p["id"] for p in store.scroll("code", flt=flt, limit=10)["result"]["points"]}
    assert got == {"h1", "h2"}
    # "all": no history clause. Alone it collapses to None (no clause left),
    # so pair it with a repo filter to keep a non-None constraint and prove
    # the is_history clause is really absent while every point survives
    assert build_filter({"history": "all"}, []) is None
    flt = build_filter({"history": "all", "repo": "o/r"}, [])
    assert not any(c.get("key") == "is_history" for c in flt["must"])
    got = {p["id"] for p in store.scroll("code", flt=flt, limit=10)["result"]["points"]}
    assert got == {"cur", "h1", "h2"}


def test_filter_commit_ts_range_and_commit_branch(store):
    _history_store(store)
    # the date window is a range over the integer commit_ts payload index
    flt = build_filter({"history": "history", "date_from": 1500, "date_to": 3000}, [])
    assert {"key": "commit_ts", "range": {"gte": 1500, "lte": 3000}} in flt["must"]
    got = {p["id"] for p in store.scroll("code", flt=flt, limit=10)["result"]["points"]}
    assert got == {"h2"}  # h1 (ts 1000) is below the window
    # a point without commit_ts never passes a range constraint
    store.upsert_points("code", [_point("h3", [0.0, 1.0], text="no ts",
                                        repo="o/r", source="git", is_history=True,
                                        branch="main")])
    flt = build_filter({"history": "history", "date_from": 0}, [])
    got = {p["id"] for p in store.scroll("code", flt=flt, limit=10)["result"]["points"]}
    assert "h3" not in got
    # commit and branch are any-shape keyword matches
    flt = build_filter({"history": "history", "branch": "main"}, [])
    got = {p["id"] for p in store.scroll("code", flt=flt, limit=10)["result"]["points"]}
    assert got == {"h1", "h3"}
    flt = build_filter({"history": "history", "commit": ["abc"]}, [])
    assert {"key": "commit", "match": {"any": ["abc"]}} in flt["must"]


# --- sparse search (the lexical channel) ------------------------------------------------------

def test_sparse_search_shape_and_ranking(store):
    store.create_collection("code", 2)
    store.upsert_points("code", [
        _point("p1", [1.0, 0.0], text="rate limit login attempts"),
        _point("p2", [0.0, 1.0], text="payment checkout flow"),
        _point("p3", [0.5, 0.5], text="rate limiter configuration"),
    ])
    res = store.sparse_search("code", lexical.query_vector("rate limit"), None, 10)
    assert set(res.keys()) == {"result"}
    hits = res["result"]
    for h in hits:
        assert set(h.keys()) >= {"score", "id", "payload", "version"}
    ids = [h["id"] for h in hits]
    assert ids[0] == "p1"  # both query terms live in p1
    assert "p2" not in ids  # no shared term
    # the empty query vector: no hits, same shape
    assert store.sparse_search("code", {"indices": [], "values": []}, None, 5) == {"result": []}
    assert store.sparse_search("code", {}, None, 5) == {"result": []}


def test_sparse_search_lex_alias_and_payload(store):
    # the API calls the channel by the Qdrant collection name (code_lex):
    # the alias must resolve to the base collection both ways
    store.create_collection("code", 2)
    store.upsert_points("code", [_point("p1", [1.0, 0.0], text="rate limit login",
                                        repo="org/repo")])
    vec = lexical.query_vector("rate limit")
    via_base = store.sparse_search("code", vec, None, 5)
    via_alias = store.sparse_search("code_lex", vec, None, 5)
    assert [h["id"] for h in via_base["result"]] == [h["id"] for h in via_alias["result"]] == ["p1"]
    # count/collection_info accept the alias too (lexical_channel.lex_points_count)
    assert store.count("code_lex")["result"]["count"] == 1
    assert store.collection_info("code_lex")["result"]["points_count"] == 1
    # with_payload=False
    res = store.sparse_search("code", vec, None, 5, with_payload=False)
    assert "payload" not in res["result"][0]


def test_sparse_search_with_filter(store):
    store.create_collection("code", 2)
    store.upsert_points("code", [
        _point("p1", [1.0, 0.0], text="rate limit", repo="org/repo", source="git"),
        _point("p2", [0.0, 1.0], text="rate limit", repo="other", source="youtrack"),
    ])
    flt = build_filter({"source": "youtrack"}, [])
    res = store.sparse_search("code", lexical.query_vector("rate limit"), flt, 5)
    assert [h["id"] for h in res["result"]] == ["p2"]


def test_sparse_search_follows_set_payload_text(store):
    # the lex index tracks the payload text: backfill-style rewrites stay searchable
    store.create_collection("code", 2)
    store.upsert_points("code", [_point("p1", [1.0, 0.0], text="alpha beta")])
    assert [h["id"] for h in store.sparse_search("code", lexical.query_vector("beta"), None, 5)["result"]] == ["p1"]
    store.set_payload("code", {"text": "gamma delta"}, ["p1"])
    assert store.sparse_search("code", lexical.query_vector("beta"), None, 5)["result"] == []
    assert [h["id"] for h in store.sparse_search("code", lexical.query_vector("gamma"), None, 5)["result"]] == ["p1"]
    # deleted points leave the lex channel
    store.delete_ids("code", ["p1"])
    assert store.sparse_search("code", lexical.query_vector("gamma"), None, 5)["result"] == []


def test_sparse_search_matches_the_fts5_probe(store):
    # the store's own FTS5 probe must agree with an independent one
    assert store.lex_supported() == _fts5_available()


def test_lex_supported_is_a_bool(store):
    assert isinstance(store.lex_supported(), bool)


# --- stats ------------------------------------------------------------------------------------

def test_count_and_facet_shapes(store):
    store.create_collection("code", 2)
    store.upsert_points("code", [
        _point("p1", [1.0, 0.0], source="git", repo="o/r"),
        _point("p2", [0.0, 1.0], source="git", repo="o/r"),
        _point("p3", [0.5, 0.5], source="youtrack", repo="host"),
    ])
    # count: the status/facet contract
    assert store.count("code") == {"result": {"count": 3}}
    flt = build_filter({"source": "git"}, [])
    assert store.count("code", flt)["result"]["count"] == 2
    # facet: status.py reads result.hits[].value/.count
    res = store.facet("code", "source")
    assert set(res.keys()) == {"result"}
    hits = res["result"]["hits"]
    assert [h["value"] for h in hits] == ["git", "youtrack"]  # count desc
    assert [h["count"] for h in hits] == [2, 1]
    for h in hits:
        assert set(h.keys()) == {"value", "count"}
    # the facet respects the filter and the limit
    res = store.facet("code", "repo", flt=flt, limit=1)
    assert res["result"]["hits"] == [{"value": "o/r", "count": 2}]


# --- threading ----------------------------------------------------------------------------------

def test_concurrent_upsert_and_count(store):
    store.create_collection("code", 2)
    errors: list[Exception] = []

    def writer(start: int):
        try:
            for i in range(start, start + 20):
                store.upsert_points("code", [_point(f"p{i}", [1.0, float(i % 2)], text=f"t{i}")])
        except Exception as e:  # pragma: no cover - the lock must prevent this
            errors.append(e)

    threads = [threading.Thread(target=writer, args=(n * 20,)) for n in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert store.count("code")["result"]["count"] == 80


# --- factory integration ---------------------------------------------------------------------------

def test_get_store_selects_sqlite_and_reset_stores(monkeypatch, tmp_path):
    monkeypatch.setenv("RAG_VECTOR_BACKEND", "sqlite")
    monkeypatch.setenv("RAG_VECTOR_SQLITE_PATH", str(tmp_path / "x.sqlite"))
    first = get_store()
    assert isinstance(first, SqliteStore)
    assert get_store() is first  # the singleton caches the instance
    reset_stores()
    monkeypatch.setenv("RAG_VECTOR_BACKEND", "qdrant")
    assert isinstance(get_store(), QdrantStore)  # the default is untouched
    # the sqlite file was really created on the first call
    assert (tmp_path / "x.sqlite").exists()


def test_get_store_rejects_an_unknown_backend(monkeypatch):
    monkeypatch.setenv("RAG_VECTOR_BACKEND", "postgres")
    with pytest.raises(ValueError):
        get_store()


# --- indexer integration: the lex mirror is a no-op on the sqlite backend ----------------------

def test_indexer_lex_gate_is_off_on_sqlite(monkeypatch, store):
    from rag.indexer import store as istore
    monkeypatch.setattr(istore, "STORE", store)
    monkeypatch.setattr(istore, "LEX_BACKEND_ENABLED", False)
    # the sparse collection is never ensured; every lex entry point no-ops
    assert istore.ensure_lex_collection() is False
    assert istore._lex_state == "off"
    istore.lex_upsert([{"id": "p1", "payload": {"text": "x"}}])
    istore.lex_delete_ids(["p1"])
    istore.lex_reconcile()


def test_indexer_upsert_and_delete_work_on_sqlite(monkeypatch, store):
    from rag.indexer import store as istore
    monkeypatch.setattr(istore, "STORE", store)
    monkeypatch.setattr(istore, "LEX_BACKEND_ENABLED", False)
    store.create_collection(istore.COLLECTION, 2)
    istore.upsert_points([_point("p1", [1.0, 0.0], text="hello", source="git")])
    assert store.count(istore.COLLECTION)["result"]["count"] == 1
    istore.delete_ids(["p1"])
    assert store.count(istore.COLLECTION)["result"]["count"] == 0


def test_indexer_ensure_collection_on_sqlite(monkeypatch, store):
    from rag.indexer import store as istore
    monkeypatch.setattr(istore, "STORE", store)
    monkeypatch.setattr(istore, "LEX_BACKEND_ENABLED", False)
    istore.ensure_collection("code", 4)  # 404 probe -> create -> index no-ops
    info = store.collection_info("code")["result"]
    assert info["config"]["params"]["vectors"]["size"] == 4
    # the idempotent second call stays on the existing collection
    istore.ensure_collection("code", 4)
    assert store.collection_info("code")["result"]["points_count"] == 0


def test_indexer_qdrant_helper_translates_on_sqlite(monkeypatch, store):
    from rag.indexer import store as istore
    monkeypatch.setattr(istore, "STORE", store)
    monkeypatch.setattr(istore, "LEX_BACKEND_ENABLED", False)
    store.create_collection("code", 2)
    store.upsert_points("code", [_point("p1", [1.0, 0.0], text="x", repo="o/r")])
    # the payload-index PUT becomes the store no-op
    assert istore.qdrant("/collections/code/index", "PUT",
                         {"field_name": "kb", "field_type": "keyword"}) == {"result": True}
    # the sweep_orphans scroll becomes STORE.scroll (same response shape)
    res = istore.qdrant("/collections/code/points/scroll", "POST",
                        {"filter": {"must": [{"key": "repo", "match": {"value": "o/r"}}]},
                         "limit": 256, "with_payload": False})
    assert [p["id"] for p in res["result"]["points"]] == ["p1"]
    # anything else (e.g. the snapshot) has no sqlite counterpart
    with pytest.raises(RuntimeError):
        istore.qdrant("/collections/code/snapshots", "POST")


# --- the document surface ACL on the real sqlite backend ----------------------------
#
# The document service builds its scroll filter through ``_doc_filter`` (the
# forced key-scope clauses first, then the exact identity clauses); these
# tests run the REAL filter and the REAL service against a REAL SqliteStore,
# so the scope enforcement is proven on a backend that evaluates the
# clauses itself -- the foreign-kb and the kb-less points are dropped by the
# storage query, not by test-side bookkeeping.

def _doc_acl_points(store):
    """One identity over three kbs (a, b, none) plus a repo variant."""
    store.create_collection("code", 2)
    store.upsert_points("code", [
        _point("a1", [1.0, 0.0], text="a-text", chunk=0, source="git",
               repo="org/own", path="doc/a.py", kb="team-a", token_count=5),
        _point("a2", [0.0, 1.0], text="b-text", chunk=0, source="git",
               repo="org/own", path="doc/a.py", kb="team-b", token_count=7),
        # no kb payload field at all: a kb-scoped key must never see it
        _point("a3", [1.0, 1.0], text="nokb-text", chunk=0, source="git",
               repo="org/own", path="doc/a.py", token_count=3),
        _point("b1", [0.1, 0.9], text="other-repo", chunk=0, source="git",
               repo="other/x", path="doc/b.py", kb="team-a", token_count=2),
    ])


def test_sqlite_document_acl_filter_shape_and_scroll(store):
    # the exact filter the service sends (the forced scope clauses in SCOPES
    # order, then the identity clauses) -- and the real backend evaluates it:
    # only the in-scope point of the identity survives
    principal = Principal(name="team-a", kb=("team-a",), repo=("org/own",))
    flt = documents_svc._doc_filter("git", "doc/a.py", None, principal)
    assert flt == {"must": [
        {"key": "kb", "match": {"any": ["team-a"]}},
        {"key": "repo", "match": {"any": ["org/own"]}},
        {"key": "source", "match": {"value": "git"}},
        {"key": "path", "match": {"value": "doc/a.py"}},
    ]}
    _doc_acl_points(store)
    ids = {p["id"]
           for p in store.scroll("code", flt=flt, limit=256)["result"]["points"]}
    assert ids == {"a1"}  # the foreign kb and the kb-less point are out


def test_sqlite_document_run_under_a_scoped_principal(store, monkeypatch):
    # the whole service path against the REAL backend: the forced clauses
    # decide what run_document can see, on every scroll page
    _doc_acl_points(store)
    monkeypatch.setattr(deps, "STORE", store)
    res = documents_svc.run_document("git", "doc/a.py",
                                     principal=Principal(name="team-a",
                                                         kb=("team-a",)))
    assert res["found"] is True
    assert res["document"]["text"] == "a-text"
    assert res["document"]["chunk_count"] == 1
    # a kb-less legacy principal sees every point of the identity: the
    # historical full-access behaviour on the real backend
    legacy = documents_svc.run_document("git", "doc/a.py",
                                        principal=Principal(name="legacy"))
    assert legacy["found"] is True
    assert legacy["document"]["chunk_count"] == 3
    assert set(legacy["document"]["text"].split("\n")) == {
        "a-text", "b-text", "nokb-text"}


def test_sqlite_document_repo_scope_applies_without_request_repo(store,
                                                                  monkeypatch):
    # a repo-scoped key asked WITHOUT repo: the forced clause still applies
    # (the missing optional field never widens the access)
    _doc_acl_points(store)
    monkeypatch.setattr(deps, "STORE", store)
    res = documents_svc.run_document("git", "doc/b.py",
                                     principal=Principal(name="own-only",
                                                         repo=("org/own",)))
    assert res == {"found": False, "document": None}  # b1 lives in other/x
    res = documents_svc.run_document("git", "doc/b.py",
                                     principal=Principal(name="other-only",
                                                         repo=("other/x",)))
    assert res["found"] is True
    assert res["document"]["text"] == "other-repo"


def test_sqlite_document_out_of_scope_is_403_before_the_scroll(store,
                                                                monkeypatch):
    # an explicit out-of-scope value is a 403 decided before ANY storage
    # read: the scroll is booby-trapped, so a read would fail the test
    _doc_acl_points(store)
    monkeypatch.setattr(deps, "STORE", store)

    def boom(*args, **kwargs):
        raise AssertionError("the storage must not be read after a scope denial")

    monkeypatch.setattr(store, "scroll", boom)
    repo_scoped = Principal(name="own-only", repo=("org/own",))
    with pytest.raises(HTTPException) as exc:
        documents_svc.run_document("git", "doc/b.py", repo="other/x",
                                   principal=repo_scoped)
    assert exc.value.status_code == 403
    assert "repo" in exc.value.detail
    with pytest.raises(HTTPException) as exc:
        documents_svc.run_related("git", "doc/b.py", repo="other/x",
                                  principal=repo_scoped)
    assert exc.value.status_code == 403
    source_scoped = Principal(name="git-only", source=("git",))
    with pytest.raises(HTTPException) as exc:
        documents_svc.run_document("youtrack", "doc/b.py",
                                   principal=source_scoped)
    assert exc.value.status_code == 403
    assert "source" in exc.value.detail