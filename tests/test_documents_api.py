"""Document surface endpoints (POST /documents, POST /documents/list,
POST /documents/related).

In-process FastAPI over a fake store (the tests/test_multi_model_search.py
conventions): every request goes through the real routes, auth and services;
only the store seam is faked. The similar lookup of /documents/related is
driven through a monkeypatched ``run_search`` (the reuse seam), and the link
graph reads a temporary graph.json (the tests/test_graph.py pattern).

Covers: the found/not-found contract, chunk ordering and joining, the scroll
pagination (offset = the last seen id), the max_chars clamp and the truncated
flag, 502 on a Qdrant failure or a malformed page, 401 without a key, the
quota-path registration, the related graph edges (out/in, cap), the similar
grouping with the self exclusion and the limit, the fail-safe similar_error
and the non-git empty graph. The list surface (POST /documents/list) covers
the full inventory aggregation (chunks/tokens per identity), the offset/limit
paging, the build_filter keys (source/kind/path_prefix, the default history
exclusion and the invalid-value 400) and the empty corpus.

The last section covers the document surface under key scopes (the ACL
contract): the forced kb/source/repo clauses on every scroll page, the 403
on an explicit out-of-scope value decided before any storage read, the
identical empty answer for a foreign and an absent document, the graph
neighbour disclosure probes, the unscoped legacy byte-for-byte behaviour and
the tenant-collection fan-out with id dedup.
"""
import json

import pytest
from fastapi.testclient import TestClient

from rag import acl, config, events, tenant
from rag.acl import Principal
from rag.api import deps, settings
from rag.api.main import _QUOTA_PATHS, app
from rag.api.services import documents as documents_svc
from rag.api.services import search as search_svc
from rag.indexer import graph_store
from rag.qdrant import QdrantError

# conftest.py sets RAG_API_KEYS to this value before any rag.* import
KEY = "test-key-do-not-use-123456"
HEADERS = {"x-api-key": KEY}


# ---------------- fakes ----------------------------------------------------------

def _matches(point: dict, flt) -> bool:
    """The must-clauses the document service builds (value / any).

    ``match.value`` is the exact-match identity clause, ``match.any`` the
    forced key-scope clause (one allowed value per restricted dimension);
    a point whose payload lacks the field never matches either shape. Any
    other clause shape is treated as a non-match: the document surface
    only ever produces the two forms above.
    """
    for clause in (flt or {}).get("must", []):
        value = (point.get("payload") or {}).get(clause["key"])
        match = clause.get("match") or {}
        if "value" in match:
            if value != match["value"]:
                return False
        elif "any" in match:
            if value not in match["any"]:
                return False
        else:
            return False
    return True


def _field_ok_full(value, constraint: dict) -> bool:
    """One key/range/match constraint of the full build_filter subset.

    Mirrors the sqlite backend's evaluator (rag/sqlite_store.py::_field_ok):
    the range bounds, the value/any/text match shapes. The ``text`` shape is
    the path_prefix contract of services/filters.py (prefix match).
    """
    if "range" in constraint:
        rng = constraint["range"]
        try:
            num = float(value)
        except (TypeError, ValueError):
            return False
        if "gt" in rng and not num > float(rng["gt"]):
            return False
        if "gte" in rng and not num >= float(rng["gte"]):
            return False
        if "lt" in rng and not num < float(rng["lt"]):
            return False
        if "lte" in rng and not num <= float(rng["lte"]):
            return False
        return True
    match = constraint.get("match") or {}
    if value is None:
        return False
    if "value" in match:
        return value == match["value"]
    if "any" in match:
        return any(value == want for want in match["any"])
    if "text" in match:
        return isinstance(value, str) and value.startswith(str(match["text"]))
    return False


def _matches_full(point: dict, flt) -> bool:
    """The recursive build_filter subset (must/should/must_not/key) evaluator.

    The list surface (POST /documents/list) reuses the /search filter builder,
    so its tests need the full clause shapes: the default history exclusion is
    a must_not, path_prefix a match.text and the date/max_tokens bounds a
    range. The list fakes pass this matcher; the document-surface fakes keep
    the strict two-shape ``_matches`` (their filters never carry more).
    """
    def ok(payload: dict, constraint: dict) -> bool:
        if "must" in constraint:
            return all(ok(payload, c) for c in constraint["must"])
        if "should" in constraint:
            return any(ok(payload, c) for c in constraint["should"])
        if "must_not" in constraint:
            return not ok(payload, constraint["must_not"])
        if "key" in constraint:
            return _field_ok_full(payload.get(constraint["key"]), constraint)
        return True  # an unknown constraint shape: permissive, like no filter

    return ok(point.get("payload") or {}, flt or {})


def _page_points(points, flt, offset, pages, matcher=_matches):
    """One scroll page of a point list, the Qdrant contract (shared fake logic).

    Filter, then the exclusive last-seen-id offset, then the page cut; the
    next offset is the last seen point id and ``None`` when exhausted --
    exactly what the real backends report (the backfill/FakeStore contract).
    ``matcher`` evaluates one point against the filter (the list surface
    passes the full build_filter-subset evaluator).
    """
    matched = [p for p in points if matcher(p, flt)]
    start = 0
    if offset is not None:
        for i, p in enumerate(matched):
            if str(p["id"]) == str(offset):
                start = i + 1
                break
        else:
            start = len(matched)  # an unknown id: nothing is left
    page = matched[start:start + pages]
    more = start + len(page) < len(matched)
    return page, (str(page[-1]["id"]) if more and page else None)


class FakeStore:
    """``VectorStore`` stand-in serving scroll pages from a point list.

    ``pages`` is the page size the fake hands out per call (the service asks
    for 256; a smaller page size exercises the offset pagination). Offsets
    follow the Qdrant contract: exclusive, the last seen point id.
    ``matcher`` overrides the point/filter evaluator (the list tests pass
    ``_matches_full`` for the build_filter clause shapes).
    """

    def __init__(self, points, pages=256, error=None, matcher=None):
        self.points = points
        self.pages = pages
        self.error = error
        self.matcher = matcher or _matches
        self.scroll_calls: list[dict] = []

    def scroll(self, collection, flt=None, limit=10, with_payload=True, offset=None):
        self.scroll_calls.append({"collection": collection, "flt": flt,
                                  "limit": limit, "offset": offset,
                                  "with_payload": with_payload})
        if self.error is not None:
            raise self.error
        page, next_offset = _page_points(self.points, flt, offset, self.pages,
                                         self.matcher)
        return {"result": {"points": page, "next_page_offset": next_offset}}


class TenantFakeStore(FakeStore):
    """Collection-aware fake: every collection serves its own point list.

    ``points_by_coll`` maps a collection name to the points it holds (the
    tenant collections of the isolation mode). A scroll against a collection
    with no points answers an empty page; the recorded calls prove WHICH
    collections the fan-out really touched.
    """

    def __init__(self, points_by_coll, pages=256, matcher=None):
        self.points_by_coll = points_by_coll
        self.pages = pages
        self.error = None
        self.matcher = matcher or _matches
        self.scroll_calls: list[dict] = []

    def scroll(self, collection, flt=None, limit=10, with_payload=True, offset=None):
        self.scroll_calls.append({"collection": collection, "flt": flt,
                                  "limit": limit, "offset": offset,
                                  "with_payload": with_payload})
        if self.error is not None:
            raise self.error
        page, next_offset = _page_points(
            self.points_by_coll.get(collection, []), flt, offset, self.pages,
            self.matcher)
        return {"result": {"points": page, "next_page_offset": next_offset}}


class BrokenStore:
    """A store answering every scroll with a fixed (malformed) response."""

    def __init__(self, response):
        self.response = response

    def scroll(self, collection, flt=None, limit=10, with_payload=True, offset=None):
        return self.response


def _point(pid: str, path="src/a.py", repo="org/repo", source="git", kind="code",
           title=None, chunk=0, token_count=10, text=None, url=None, **extra):
    """One indexed chunk point in the Qdrant scroll shape."""
    payload = {
        "source": source, "repo": repo, "path": path, "kind": kind,
        "commit": "abc123", "url": url if url is not None else f"https://example.com/{path}",
        "title": title if title is not None else path,
        "chunk": chunk, "token_count": token_count,
        "text": text if text is not None else f"text of {path} chunk {chunk}",
    }
    payload.update(extra)
    return {"id": pid, "version": 1, "payload": payload}


@pytest.fixture
def client(tmp_path, monkeypatch):
    """The real app with the side-effect directories isolated."""
    # get_acl_store() reads RAG_ACL_FILE on every call: with the variable
    # unset it returns the module-level ACL_STORE, the seam the scope tests
    # patch (a host-level value must never divert the tests to a real file)
    monkeypatch.delenv("RAG_ACL_FILE", raising=False)
    monkeypatch.setattr(events, "EVENTS_DIR", tmp_path / "events")
    monkeypatch.setattr(graph_store, "REPOS_DIR", tmp_path / "repos")
    search_svc._reset_graph_cache()
    yield TestClient(app)
    search_svc._reset_graph_cache()


def _stub_search(monkeypatch, results=None, error=None):
    """Replace the search service's run_search; record every call."""
    calls: list[dict] = []

    def fake_run_search(req, channel="api", principal=None):
        calls.append({"req": req, "channel": channel, "principal": principal})
        if error is not None:
            raise error
        return {"results": results or []}

    monkeypatch.setattr(search_svc, "run_search", fake_run_search)
    return calls


# ---------------- POST /documents -------------------------------------------------

def test_document_found_assembles_chunks(client, monkeypatch):
    # the chunks arrive out of chunk order: the join must sort by payload.chunk
    store = FakeStore([
        _point("p2", chunk=2, text="third"),
        _point("p0", chunk=0, text="first"),
        _point("p1", chunk=1, text="second"),
    ])
    monkeypatch.setattr(deps, "STORE", store)
    r = client.post("/documents", json={"source": "git", "path": "src/a.py"},
                    headers=HEADERS)
    assert r.status_code == 200
    body = r.json()
    assert body["found"] is True
    doc = body["document"]
    assert set(doc) == {"source", "repo", "path", "kind", "title", "url",
                        "commit", "chunk_count", "tokens", "text", "text_chars",
                        "truncated", "meta"}
    assert doc["text"] == "first\nsecond\nthird"
    assert doc["text_chars"] == len("first\nsecond\nthird")
    assert doc["chunk_count"] == 3
    assert doc["tokens"] == 30  # 3 chunks x 10
    assert doc["truncated"] is False
    # identifiers echo the request; the rest comes from the first chunk
    assert doc["source"] == "git" and doc["path"] == "src/a.py"
    assert doc["repo"] == "org/repo" and doc["kind"] == "code"
    assert doc["commit"] == "abc123" and doc["url"] == "https://example.com/src/a.py"
    # the scroll ran against the default collection with the exact filter
    call = store.scroll_calls[0]
    assert call["collection"] == config.COLLECTION
    assert call["offset"] is None and call["limit"] == 256
    assert call["flt"] == {"must": [
        {"key": "source", "match": {"value": "git"}},
        {"key": "path", "match": {"value": "src/a.py"}},
    ]}


def test_document_repo_filter_is_exact_and_optional(client, monkeypatch):
    store = FakeStore([_point("p0", repo="org/repo")])
    monkeypatch.setattr(deps, "STORE", store)
    client.post("/documents",
                json={"source": "git", "path": "src/a.py", "repo": "org/repo"},
                headers=HEADERS)
    must = store.scroll_calls[0]["flt"]["must"]
    assert {"key": "repo", "match": {"value": "org/repo"}} in must
    # without repo: only the source + path clauses
    store.scroll_calls.clear()
    client.post("/documents", json={"source": "git", "path": "src/a.py"},
                headers=HEADERS)
    must = store.scroll_calls[0]["flt"]["must"]
    assert all(clause["key"] != "repo" for clause in must)


def test_document_not_found_is_empty_answer(client, monkeypatch):
    store = FakeStore([])
    monkeypatch.setattr(deps, "STORE", store)
    r = client.post("/documents", json={"source": "git", "path": "nope.py"},
                    headers=HEADERS)
    assert r.status_code == 200  # never a 404: the search-style empty answer
    assert r.json() == {"found": False, "document": None}
    # a wrong repo narrows the filter: the same document is not found
    store.scroll_calls.clear()
    r = client.post("/documents",
                    json={"source": "git", "path": "src/a.py", "repo": "other/x"},
                    headers=HEADERS)
    assert r.json() == {"found": False, "document": None}


def test_document_paginates_by_last_id(client, monkeypatch):
    points = [_point(f"p{i}", chunk=i, text=f"c{i}") for i in range(5)]
    store = FakeStore(points, pages=2)
    monkeypatch.setattr(deps, "STORE", store)
    r = client.post("/documents", json={"source": "git", "path": "src/a.py"},
                    headers=HEADERS)
    assert r.status_code == 200
    doc = r.json()["document"]
    assert doc["chunk_count"] == 5
    assert doc["text"] == "\n".join(f"c{i}" for i in range(5))
    # three pages: the offset is always the last seen point id
    assert [c["offset"] for c in store.scroll_calls] == [None, "p1", "p3"]
    assert all(c["limit"] == 256 for c in store.scroll_calls)


def test_document_meta_carries_the_extra_payload_fields(client, monkeypatch):
    store = FakeStore([_point("p0", chunk=0, kb="team-a", is_history=False,
                              commit_ts=1700000000)])
    monkeypatch.setattr(deps, "STORE", store)
    doc = client.post("/documents",
                      json={"source": "git", "path": "src/a.py"},
                      headers=HEADERS).json()["document"]
    assert doc["meta"] == {"kb": "team-a", "is_history": False,
                           "commit_ts": 1700000000}


@pytest.mark.parametrize("max_chars,cap,text_len,truncated", [
    # request value under the cap: the effective limit is the request's
    (10, 200000, 10, True),
    # request value over the cap: clamped down to the cap
    (50, 20, 20, True),
    # zero/negative request value: clamped up to 1
    (0, 200000, 1, True),
    # no request value: the cap itself is the limit; a small document stays whole
    (None, 200000, 60, False),
])
def test_document_max_chars_clamp_and_truncated(client, monkeypatch, max_chars,
                                                 cap, text_len, truncated):
    monkeypatch.setattr(settings, "DOCUMENT_MAX_CHARS", cap)
    store = FakeStore([_point("p0", text="x" * 60)])
    monkeypatch.setattr(deps, "STORE", store)
    body: dict = {"source": "git", "path": "src/a.py"}
    if max_chars is not None:
        body["max_chars"] = max_chars
    doc = client.post("/documents", json=body, headers=HEADERS).json()["document"]
    assert doc["text"] == "x" * text_len
    assert doc["text_chars"] == text_len
    assert doc["truncated"] is truncated
    assert doc["chunk_count"] == 1  # the tokens describe the fetched chunks


def test_document_cap_reached_marks_truncated(client, monkeypatch):
    # the cap stops the pagination exactly at the limit while the document
    # continues: the answer is truncated even though no character was cut
    monkeypatch.setattr(settings, "DOCUMENT_MAX_CHARS", 21)
    store = FakeStore([
        _point("p0", chunk=0, text="a" * 10, token_count=5),
        _point("p1", chunk=1, text="b" * 10, token_count=7),
        _point("p2", chunk=2, text="c" * 10),
    ], pages=2)
    monkeypatch.setattr(deps, "STORE", store)
    doc = client.post("/documents", json={"source": "git", "path": "src/a.py"},
                      headers=HEADERS).json()["document"]
    assert doc["text"] == "a" * 10 + "\n" + "b" * 10  # 21 chars == the cap
    assert doc["text_chars"] == 21
    assert doc["truncated"] is True
    assert doc["chunk_count"] == 2  # the third chunk was never fetched
    assert doc["tokens"] == 12


def test_document_qdrant_error_is_502(client, monkeypatch):
    store = FakeStore([], error=QdrantError("POST", "/collections/code/points/scroll",
                                            500, "boom"))
    monkeypatch.setattr(deps, "STORE", store)
    r = client.post("/documents", json={"source": "git", "path": "src/a.py"},
                    headers=HEADERS)
    assert r.status_code == 502
    assert "qdrant 500" in r.json()["detail"]
    # the same for the related probe
    r = client.post("/documents/related",
                    json={"source": "git", "path": "src/a.py"}, headers=HEADERS)
    assert r.status_code == 502


@pytest.mark.parametrize("response", [
    {},                                # no envelope at all
    {"result": {}},                    # no points key
    {"result": {"points": "nope"}},    # points is not a list
    {"result": {"points": ["x"]}},     # a point is not a dict
])
def test_document_malformed_page_is_502(client, monkeypatch, response):
    monkeypatch.setattr(deps, "STORE", BrokenStore(response))
    r = client.post("/documents", json={"source": "git", "path": "src/a.py"},
                    headers=HEADERS)
    assert r.status_code == 502
    assert "malformed" in r.json()["detail"]


@pytest.mark.parametrize("path", ["/documents", "/documents/related"])
def test_documents_require_key(client, path):
    body = {"source": "git", "path": "src/a.py"}
    assert client.post(path, json=body).status_code == 401
    assert client.post(path, json=body,
                       headers={"x-api-key": "wrong"}).status_code == 401


@pytest.mark.parametrize("path", ["/documents", "/documents/related"])
def test_documents_empty_source_or_path_is_400(client, path):
    for body in ({"source": "", "path": "src/a.py"},
                 {"source": "git", "path": "   "},
                 {"source": "  ", "path": "  "}):
        r = client.post(path, json=body, headers=HEADERS)
        assert r.status_code == 400
        assert r.json()["detail"] == "source and path are required"


def test_quota_paths_include_the_document_surface():
    assert {"/documents", "/documents/list",
            "/documents/related"} <= set(_QUOTA_PATHS)


# ---------------- POST /documents/related ------------------------------------------

def _write_graph(tmp_path, files, repo="org/repo", commit="abc123"):
    """A temporary graph.json in the repos volume (test_graph.py pattern)."""
    repos = tmp_path / "repos"
    repos.mkdir(exist_ok=True)
    (repos / "graph.json").write_text(json.dumps(
        {repo: {"commit": commit, "files": files}}), encoding="utf-8")


def test_related_graph_out_and_in(client, tmp_path, monkeypatch):
    _write_graph(tmp_path, {
        "src/a.py": ["src/b.py"],
        "src/c.py": ["src/a.py"],
        "src/d.py": [],
    })
    store = FakeStore([_point("p0", path="src/a.py", title="A")])
    monkeypatch.setattr(deps, "STORE", store)
    calls = _stub_search(monkeypatch, results=[])
    r = client.post("/documents/related",
                    json={"source": "git", "path": "src/a.py",
                          "repo": "org/repo"},
                    headers=HEADERS)
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"found", "graph", "similar", "similar_error"}
    assert body["found"] is True
    # sorted by (path, direction): b.py goes out, c.py comes in
    assert body["graph"] == [
        {"path": "src/b.py", "direction": "out"},
        {"path": "src/c.py", "direction": "in"},
    ]
    assert body["similar"] == [] and body["similar_error"] is None
    # the similar lookup went through the search pipeline
    assert len(calls) == 1
    req = calls[0]["req"]
    assert req.query == "A"  # the document title
    assert req.top_k == 16  # limit 8 * 2
    assert req.filters == {"source": "git", "repo": "org/repo"}
    assert req.hybrid is False and req.max_tokens is None
    assert calls[0]["principal"] is not None


def test_related_channel_header_reaches_the_search(client, monkeypatch):
    store = FakeStore([_point("p0")])
    monkeypatch.setattr(deps, "STORE", store)
    calls = _stub_search(monkeypatch, results=[])
    client.post("/documents/related",
                json={"source": "git", "path": "src/a.py"},
                headers={**HEADERS, "x-rag-channel": "mcp"})
    assert calls[0]["channel"] == "mcp"


def test_related_non_git_has_no_graph(client, tmp_path, monkeypatch):
    # even with a graph.json present, a non-git document gets no graph section
    _write_graph(tmp_path, {"src/a.py": ["src/b.py"]})
    store = FakeStore([_point("p0", path="src/a.py", source="youtrack",
                              repo="youtrack.example.com")])
    monkeypatch.setattr(deps, "STORE", store)
    _stub_search(monkeypatch, results=[])
    body = client.post("/documents/related",
                       json={"source": "youtrack", "path": "src/a.py"},
                       headers=HEADERS).json()
    assert body["found"] is True
    assert body["graph"] == []


def test_related_not_found_is_empty(client, monkeypatch):
    monkeypatch.setattr(deps, "STORE", FakeStore([]))
    calls = _stub_search(monkeypatch, results=[])
    body = client.post("/documents/related",
                       json={"source": "git", "path": "nope.py"},
                       headers=HEADERS).json()
    assert body == {"found": False, "graph": [], "similar": [],
                    "similar_error": None}
    assert calls == []  # no similar lookup without a document


def test_related_similar_groups_drops_self_and_limits(client, monkeypatch):
    store = FakeStore([_point("p0", path="src/a.py", repo="org/repo", title="A")])
    monkeypatch.setattr(deps, "STORE", store)
    _stub_search(monkeypatch, results=[
        # the document itself: same path AND same repo -> dropped
        {"path": "src/a.py", "repo": "org/repo", "title": "A", "source": "git",
         "kind": "code", "url": "", "score": 0.95},
        # the same path in another repo: not the self, kept
        {"path": "src/a.py", "repo": "other/x", "title": "A2", "source": "git",
         "kind": "code", "url": "https://example.com/a2", "score": 0.8},
        # two chunks of one document: grouped by path keeping the best score
        {"path": "src/b.py", "repo": "org/repo", "title": "B", "source": "git",
         "kind": "code", "url": "", "score": 0.5},
        {"path": "src/b.py", "repo": "org/repo", "title": "B", "source": "git",
         "kind": "code", "url": "", "score": 0.7},
        {"path": "src/c.py", "repo": "org/repo", "title": "C", "source": "git",
         "kind": "code", "url": "", "score": 0.6},
    ])
    body = client.post("/documents/related",
                       json={"source": "git", "path": "src/a.py",
                             "repo": "org/repo", "limit": 2},
                       headers=HEADERS).json()
    # the self hit is gone; the groups rank by the best score; limit=2 cuts
    assert [(s["path"], s["score"]) for s in body["similar"]] == [
        ("src/a.py", 0.8), ("src/b.py", 0.7)]
    assert body["similar"][0]["title"] == "A2"
    assert body["similar"][0]["url"] == "https://example.com/a2"


def test_related_similar_query_falls_back_to_text(client, monkeypatch):
    store = FakeStore([_point("p0", title="", text="x" * 600)])
    monkeypatch.setattr(deps, "STORE", store)
    calls = _stub_search(monkeypatch, results=[])
    client.post("/documents/related",
                json={"source": "git", "path": "src/a.py"}, headers=HEADERS)
    assert calls[0]["req"].query == "x" * 500  # the first 500 characters


def test_related_blank_query_skips_the_search(client, monkeypatch):
    store = FakeStore([_point("p0", title="", text="   ")])
    monkeypatch.setattr(deps, "STORE", store)
    calls = _stub_search(monkeypatch, results=[])
    body = client.post("/documents/related",
                       json={"source": "git", "path": "src/a.py"},
                       headers=HEADERS).json()
    assert body["found"] is True
    assert body["similar"] == [] and body["similar_error"] is None
    assert calls == []  # nothing to search with: no call, no error


def test_related_similar_error_is_fail_safe(client, tmp_path, monkeypatch):
    # a failing search must not break the answer: the graph section survives
    _write_graph(tmp_path, {"src/a.py": ["src/b.py"]})
    store = FakeStore([_point("p0", path="src/a.py", title="A")])
    monkeypatch.setattr(deps, "STORE", store)
    _stub_search(monkeypatch, error=RuntimeError("qdrant 502: boom"))
    body = client.post("/documents/related",
                       json={"source": "git", "path": "src/a.py",
                             "repo": "org/repo"},
                       headers=HEADERS).json()
    assert body["found"] is True
    assert body["graph"] == [{"path": "src/b.py", "direction": "out"}]
    assert body["similar"] == []
    assert body["similar_error"] == "qdrant 502: boom"


@pytest.mark.parametrize("limit,expected_top_k", [(0, 2), (3, 6), (999, 100)])
def test_related_limit_is_clamped(client, monkeypatch, limit, expected_top_k):
    store = FakeStore([_point("p0")])
    monkeypatch.setattr(deps, "STORE", store)
    calls = _stub_search(monkeypatch, results=[])
    client.post("/documents/related",
                json={"source": "git", "path": "src/a.py", "limit": limit},
                headers=HEADERS)
    # [1, DOCUMENT_RELATED_LIMIT_MAX] on the service side, top_k = limit * 2
    assert calls[0]["req"].top_k == expected_top_k


def test_related_graph_is_capped(client, tmp_path, monkeypatch):
    links = [f"src/f{i:03d}.py" for i in range(60)]
    _write_graph(tmp_path, {"src/a.py": links})
    store = FakeStore([_point("p0", path="src/a.py", title="A")])
    monkeypatch.setattr(deps, "STORE", store)
    _stub_search(monkeypatch, results=[])
    body = client.post("/documents/related",
                       json={"source": "git", "path": "src/a.py",
                             "repo": "org/repo"},
                       headers=HEADERS).json()
    assert len(body["graph"]) == settings.DOCUMENT_RELATED_LIMIT_MAX == 50
    paths = [edge["path"] for edge in body["graph"]]
    assert paths == sorted(paths)  # deterministic order


# ---------------- the document surface under key scopes (ACL) --------------------
#
# The key scope is the security boundary of this surface: the ACL store is
# installed from a real file (the production parser, so the scope values are
# the normalized ones), the scoped keys authenticate through the real
# route, and every assertion below must FAIL on the pre-ACL document
# service (no scope clauses, no 403, no tenant fan-out, no neighbour probes).

TEAM_A_KEY = "team-a-key-do-not-use"
TEAM_B_KEY = "team-b-key-do-not-use"
FULL_KEY = "full-scope-key-do-not-use"


def _scoped_acl(monkeypatch, tmp_path, entries):
    """Install an ACL store parsed from a real file (the /status pattern).

    The entries go through the production parser, so the scope values carry
    the file normalization (strip) exactly like the service sees them. The
    env key stays in the store: it is the unscoped legacy principal the
    backward-compatibility checks keep using. RAG_ACL_FILE is unset so
    ``get_acl_store()`` serves the patched module-level store.
    """
    monkeypatch.delenv("RAG_ACL_FILE", raising=False)
    path = tmp_path / "acl.json"
    path.write_text(json.dumps({"version": 1, "keys": entries}), encoding="utf-8")
    store = acl.build_store({KEY}, str(path))
    monkeypatch.setattr(deps, "ACL_STORE", store)
    return store


def _headers(key):
    """The auth headers for one API key."""
    return {"x-api-key": key}


# --- the scope is enforced on the storage query (criteria 1-2) ----------------------

def test_document_scoped_key_reads_only_its_own_kb(client, tmp_path, monkeypatch):
    # the same source/path/repo identity in two knowledge bases: only the
    # payload kb field tells the points apart, and only team-a's may come back
    _scoped_acl(monkeypatch, tmp_path, [
        {"name": "team-a", "key": TEAM_A_KEY, "kb": ["team-a"]},
        {"name": "team-b", "key": TEAM_B_KEY, "kb": ["team-b"]},
    ])
    store = FakeStore([
        _point("p-a", path="src/a.py", kb="team-a", text="a-text",
               secret_a="yes"),
        _point("p-b", path="src/a.py", kb="team-b", text="b-text",
               secret_b="yes"),
    ])
    monkeypatch.setattr(deps, "STORE", store)
    body = client.post("/documents",
                       json={"source": "git", "path": "src/a.py"},
                       headers=_headers(TEAM_A_KEY)).json()
    assert body["found"] is True
    doc = body["document"]
    assert doc["text"] == "a-text"  # the foreign chunk never joins
    assert doc["chunk_count"] == 1
    assert doc["meta"].get("secret_a") == "yes"
    assert "secret_b" not in doc["meta"]  # no foreign meta either
    # the scope is part of the storage query: a forced kb clause on the scroll
    must = store.scroll_calls[0]["flt"]["must"]
    assert {"key": "kb", "match": {"any": ["team-a"]}} in must


def test_document_foreign_and_absent_are_identical_empty_answers(
        client, tmp_path, monkeypatch):
    # a document that exists in team-b's kb and one that does not exist at
    # all are the SAME answer for team-a: 200, found:false, null document --
    # the client cannot tell a policy denial from a missing document
    _scoped_acl(monkeypatch, tmp_path, [
        {"name": "team-a", "key": TEAM_A_KEY, "kb": ["team-a"]},
        {"name": "team-b", "key": TEAM_B_KEY, "kb": ["team-b"]},
    ])
    store = FakeStore([
        _point("p-b", path="src/a.py", kb="team-b", text="b-text"),
    ])
    monkeypatch.setattr(deps, "STORE", store)
    headers = _headers(TEAM_A_KEY)
    r_foreign = client.post("/documents",
                            json={"source": "git", "path": "src/a.py"},
                            headers=headers)
    r_absent = client.post("/documents",
                           json={"source": "git", "path": "nope.py"},
                           headers=headers)
    assert r_foreign.status_code == 200
    assert r_absent.status_code == 200
    assert r_foreign.json() == r_absent.json() == {"found": False,
                                                    "document": None}
    assert "b-text" not in json.dumps(r_foreign.json())


def test_document_scope_filter_is_forced_before_the_identity_clauses(
        client, tmp_path, monkeypatch):
    # one key with all three dimensions: the forced scope clauses come
    # first (SCOPES order kb/source/repo), then the exact identity clauses
    _scoped_acl(monkeypatch, tmp_path, [
        {"name": "full", "key": FULL_KEY, "kb": ["team-a"],
         "source": ["git"], "repo": ["org/own"]},
    ])
    store = FakeStore([_point("p0", repo="org/own", kb="team-a")])
    monkeypatch.setattr(deps, "STORE", store)
    r = client.post("/documents",
                    json={"source": "git", "path": "src/a.py",
                          "repo": "org/own"},
                    headers=_headers(FULL_KEY))
    assert r.status_code == 200
    assert r.json()["found"] is True
    assert store.scroll_calls[0]["flt"] == {"must": [
        {"key": "kb", "match": {"any": ["team-a"]}},
        {"key": "source", "match": {"any": ["git"]}},
        {"key": "repo", "match": {"any": ["org/own"]}},
        {"key": "source", "match": {"value": "git"}},
        {"key": "path", "match": {"value": "src/a.py"}},
        {"key": "repo", "match": {"value": "org/own"}},
    ]}


def test_document_source_scope_excludes_a_foreign_source_point(
        client, tmp_path, monkeypatch):
    # a git-only key: a youtrack point with the same path stays out even
    # though the identity clauses alone would match it
    _scoped_acl(monkeypatch, tmp_path, [
        {"name": "git-only", "key": TEAM_B_KEY, "source": ["git"]},
    ])
    store = FakeStore([
        _point("p-y", path="src/a.py", source="youtrack",
               repo="youtrack.example.com"),
    ])
    monkeypatch.setattr(deps, "STORE", store)
    body = client.post("/documents",
                       json={"source": "git", "path": "src/a.py"},
                       headers=_headers(TEAM_B_KEY)).json()
    assert body == {"found": False, "document": None}


def test_document_scope_covers_external_sources(client, tmp_path, monkeypatch):
    # external sources (jira/confluence/slack/drive) are ordinary points:
    # the kb scope applies to them exactly like to git, and a source-scoped
    # key is limited to its own source -- synthetic points only, no real
    # connector and no foreign data involved
    _scoped_acl(monkeypatch, tmp_path, [
        {"name": "jira-reader", "key": TEAM_B_KEY, "source": ["jira"],
         "kb": ["team-a"]},
    ])
    store = FakeStore([
        _point("p-jira", path="TB-42", source="jira", repo="jira.example.com",
               kind="issue", kb="team-a", text="a bug"),
        _point("p-git", path="src/a.py", source="git", kb="team-a"),
    ])
    monkeypatch.setattr(deps, "STORE", store)
    body = client.post("/documents",
                       json={"source": "jira", "path": "TB-42"},
                       headers=_headers(TEAM_B_KEY)).json()
    assert body["found"] is True
    assert body["document"]["text"] == "a bug"
    # the git document is outside the key's source scope: 403 before any
    # storage read, exactly like the repo dimension
    r = client.post("/documents",
                    json={"source": "git", "path": "src/a.py"},
                    headers=_headers(TEAM_B_KEY))
    assert r.status_code == 403
    assert "source" in r.json()["detail"]


def test_document_repo_scope_applies_without_request_repo(
        client, tmp_path, monkeypatch):
    # a key restricted to one repo, asked WITHOUT repo: the missing optional
    # field never disables the repo ACL -- the forced clause still applies
    _scoped_acl(monkeypatch, tmp_path, [
        {"name": "own-repo", "key": TEAM_A_KEY, "repo": ["org/own"]},
    ])
    store = FakeStore([
        _point("p-own", path="src/a.py", repo="org/own"),
        _point("p-other", path="src/a.py", repo="other/x"),
    ])
    monkeypatch.setattr(deps, "STORE", store)
    body = client.post("/documents",
                       json={"source": "git", "path": "src/a.py"},
                       headers=_headers(TEAM_A_KEY)).json()
    assert body["found"] is True
    assert body["document"]["repo"] == "org/own"  # the foreign repo is invisible
    must = store.scroll_calls[0]["flt"]["must"]
    assert {"key": "repo", "match": {"any": ["org/own"]}} in must


def test_document_acl_values_are_whitespace_normalized(client, tmp_path,
                                                        monkeypatch):
    # the parser strips the ACL file values, the service strips the request
    # values: " team-a " and " team-a " are the same scope value, and the
    # identity clauses carry the stripped strings
    _scoped_acl(monkeypatch, tmp_path, [
        {"name": "team-a", "key": TEAM_A_KEY, "kb": [" team-a "],
         "repo": [" org/own "]},
    ])
    store = FakeStore([_point("p0", path="src/a.py", kb="team-a",
                              repo="org/own")])
    monkeypatch.setattr(deps, "STORE", store)
    r = client.post("/documents",
                    json={"source": "  git  ", "path": "  src/a.py  ",
                          "repo": "  org/own  "},
                    headers=_headers(TEAM_A_KEY))
    assert r.status_code == 200
    assert r.json()["found"] is True
    must = store.scroll_calls[0]["flt"]["must"]
    assert {"key": "kb", "match": {"any": ["team-a"]}} in must
    assert {"key": "repo", "match": {"any": ["org/own"]}} in must
    assert {"key": "source", "match": {"value": "git"}} in must
    assert {"key": "path", "match": {"value": "src/a.py"}} in must
    assert {"key": "repo", "match": {"value": "org/own"}} in must


def test_document_scope_accepts_several_allowed_values(client, tmp_path,
                                                        monkeypatch):
    # a key allowed over two kbs reads documents of both; a third kb stays out
    _scoped_acl(monkeypatch, tmp_path, [
        {"name": "both", "key": TEAM_A_KEY, "kb": ["team-a", "team-b"]},
    ])
    store = FakeStore([
        _point("p-a", path="src/a.py", kb="team-a"),
        _point("p-b", path="src/b.py", kb="team-b"),
        _point("p-c", path="src/c.py", kb="team-c"),
    ])
    monkeypatch.setattr(deps, "STORE", store)
    for path in ("src/a.py", "src/b.py"):
        body = client.post("/documents",
                           json={"source": "git", "path": path},
                           headers=_headers(TEAM_A_KEY)).json()
        assert body["found"] is True
    body = client.post("/documents",
                       json={"source": "git", "path": "src/c.py"},
                       headers=_headers(TEAM_A_KEY)).json()
    assert body == {"found": False, "document": None}
    must = store.scroll_calls[0]["flt"]["must"]
    assert {"key": "kb", "match": {"any": ["team-a", "team-b"]}} in must


def test_document_point_without_the_scope_field_is_excluded(client, tmp_path,
                                                             monkeypatch):
    # a point with no kb payload at all cannot match a kb-scoped key: the
    # storage query drops it (the same rule the real backends apply)
    _scoped_acl(monkeypatch, tmp_path, [
        {"name": "team-a", "key": TEAM_A_KEY, "kb": ["team-a"]},
    ])
    store = FakeStore([_point("p0", path="src/a.py")])  # no kb in the payload
    monkeypatch.setattr(deps, "STORE", store)
    body = client.post("/documents",
                       json={"source": "git", "path": "src/a.py"},
                       headers=_headers(TEAM_A_KEY)).json()
    assert body == {"found": False, "document": None}


# --- the 403 / 401 / 400 contract of a scoped key (criterion 3) -------------------

@pytest.mark.parametrize("path", ["/documents", "/documents/related"])
def test_scoped_key_out_of_scope_repo_is_403_before_any_storage_read(
        client, tmp_path, monkeypatch, path):
    # an explicit out-of-scope repo is a 403 decided BEFORE the scroll, and
    # the decision does not depend on the document existing
    _scoped_acl(monkeypatch, tmp_path, [
        {"name": "own", "key": TEAM_A_KEY, "repo": ["org/own"]},
    ])
    store = FakeStore([_point("p0", path="src/a.py", repo="other/x")])
    monkeypatch.setattr(deps, "STORE", store)
    body = {"source": "git", "path": "src/a.py", "repo": "other/x"}
    r = client.post(path, json=body, headers=_headers(TEAM_A_KEY))
    assert r.status_code == 403
    assert "repo" in r.json()["detail"]
    assert store.scroll_calls == []  # the storage was never touched
    # the same 403 when the document does not exist at all
    store.points = []
    store.scroll_calls.clear()
    r = client.post(path, json=body, headers=_headers(TEAM_A_KEY))
    assert r.status_code == 403
    assert store.scroll_calls == []


def test_scoped_key_out_of_scope_source_is_403(client, tmp_path, monkeypatch):
    _scoped_acl(monkeypatch, tmp_path, [
        {"name": "git-only", "key": TEAM_B_KEY, "source": ["git"]},
    ])
    store = FakeStore([])
    monkeypatch.setattr(deps, "STORE", store)
    r = client.post("/documents",
                    json={"source": "youtrack", "path": "src/a.py"},
                    headers=_headers(TEAM_B_KEY))
    assert r.status_code == 403
    assert "source" in r.json()["detail"]
    assert store.scroll_calls == []


def test_documents_with_scoped_acl_still_require_a_known_key(client, tmp_path,
                                                              monkeypatch):
    # the ACL file does not change the auth contract: an unknown key and a
    # missing key are 401 even next to scoped principals
    _scoped_acl(monkeypatch, tmp_path, [
        {"name": "team-a", "key": TEAM_A_KEY, "kb": ["team-a"]},
    ])
    monkeypatch.setattr(deps, "STORE", FakeStore([]))
    body = {"source": "git", "path": "src/a.py"}
    assert client.post("/documents", json=body,
                       headers=_headers("nope")).status_code == 401
    assert client.post("/documents", json=body).status_code == 401
    assert client.post("/documents/related", json=body,
                       headers=_headers("nope")).status_code == 401


@pytest.mark.parametrize("path", ["/documents", "/documents/related"])
def test_scoped_key_blank_params_are_400_not_403(client, tmp_path, monkeypatch,
                                                  path):
    # the required-param check comes FIRST: a blank source is a 400 even for
    # a scoped key -- it never reaches the scope decision
    _scoped_acl(monkeypatch, tmp_path, [
        {"name": "team-a", "key": TEAM_A_KEY, "kb": ["team-a"]},
    ])
    store = FakeStore([])
    monkeypatch.setattr(deps, "STORE", store)
    r = client.post(path, json={"source": "  ", "path": "src/a.py"},
                    headers=_headers(TEAM_A_KEY))
    assert r.status_code == 400
    assert r.json()["detail"] == "source and path are required"
    assert store.scroll_calls == []


def test_unscoped_legacy_key_keeps_the_historical_filter(client, tmp_path,
                                                          monkeypatch):
    # with an ACL file loaded, the env key stays the full-access legacy
    # principal: byte-identical filter (no scope clauses) and it reads the
    # foreign-kb point exactly like before the scope existed
    _scoped_acl(monkeypatch, tmp_path, [
        {"name": "team-a", "key": TEAM_A_KEY, "kb": ["team-a"]},
    ])
    store = FakeStore([_point("p0", path="src/a.py", kb="team-b")])
    monkeypatch.setattr(deps, "STORE", store)
    r = client.post("/documents",
                    json={"source": "git", "path": "src/a.py"},
                    headers=HEADERS)
    assert r.status_code == 200
    assert r.json()["found"] is True
    assert store.scroll_calls[0]["flt"] == {"must": [
        {"key": "source", "match": {"value": "git"}},
        {"key": "path", "match": {"value": "src/a.py"}},
    ]}


# --- pagination and the cap under a scoped key (criterion 4) ----------------------

def test_document_scoped_pagination_keeps_the_acl_on_every_page(
        client, tmp_path, monkeypatch):
    _scoped_acl(monkeypatch, tmp_path, [
        {"name": "team-a", "key": TEAM_A_KEY, "kb": ["team-a"],
         "repo": ["org/repo"]},
    ])
    points = [_point(f"p{i}", chunk=i, text=f"c{i}", kb="team-a")
              for i in range(5)]
    store = FakeStore(points, pages=2)
    monkeypatch.setattr(deps, "STORE", store)
    r = client.post("/documents",
                    json={"source": "git", "path": "src/a.py",
                          "repo": "org/repo"},
                    headers=_headers(TEAM_A_KEY))
    assert r.status_code == 200
    doc = r.json()["document"]
    assert doc["chunk_count"] == 5
    assert doc["text"] == "\n".join(f"c{i}" for i in range(5))
    assert doc["truncated"] is False
    # every page of the scroll carries the forced scope clauses AND the
    # exact identity conditions (the offset stays the last seen id)
    assert [c["offset"] for c in store.scroll_calls] == [None, "p1", "p3"]
    for call in store.scroll_calls:
        must = call["flt"]["must"]
        assert {"key": "kb", "match": {"any": ["team-a"]}} in must
        assert {"key": "repo", "match": {"any": ["org/repo"]}} in must
        assert {"key": "source", "match": {"value": "git"}} in must
        assert {"key": "path", "match": {"value": "src/a.py"}} in must
        assert {"key": "repo", "match": {"value": "org/repo"}} in must


def test_document_scoped_max_chars_clamp_is_unchanged(client, tmp_path,
                                                       monkeypatch):
    # the clamp contract of the unscoped path holds for a scoped key too
    _scoped_acl(monkeypatch, tmp_path, [
        {"name": "team-a", "key": TEAM_A_KEY, "kb": ["team-a"]},
    ])
    monkeypatch.setattr(settings, "DOCUMENT_MAX_CHARS", 20)
    store = FakeStore([_point("p0", text="x" * 60, kb="team-a")])
    monkeypatch.setattr(deps, "STORE", store)
    doc = client.post("/documents",
                      json={"source": "git", "path": "src/a.py",
                            "max_chars": 50},
                      headers=_headers(TEAM_A_KEY)).json()["document"]
    assert doc["text"] == "x" * 20  # clamped down to the cap
    assert doc["text_chars"] == 20
    assert doc["truncated"] is True


# --- /documents/related under a scoped key (criterion 5) --------------------------

def test_related_scoped_key_foreign_document_is_empty(client, tmp_path,
                                                       monkeypatch):
    # the source document lives in team-b's kb: for team-a it does not
    # exist -- empty sections, similar_error null, nothing launched
    _scoped_acl(monkeypatch, tmp_path, [
        {"name": "team-a", "key": TEAM_A_KEY, "kb": ["team-a"]},
    ])
    _write_graph(tmp_path, {"src/a.py": ["src/b.py"]})
    store = FakeStore([_point("p0", path="src/a.py", kb="team-b", title="A")])
    monkeypatch.setattr(deps, "STORE", store)
    calls = _stub_search(monkeypatch, results=[])
    r = client.post("/documents/related",
                    json={"source": "git", "path": "src/a.py",
                          "repo": "org/repo"},
                    headers=_headers(TEAM_A_KEY))
    assert r.status_code == 200
    assert r.json() == {"found": False, "graph": [], "similar": [],
                        "similar_error": None}
    assert calls == []  # the similar lookup never launched


def test_related_scoped_key_hides_foreign_graph_neighbours(client, tmp_path,
                                                            monkeypatch):
    # one repo, two knowledge bases (and one graph neighbour with no point
    # at all): team-a sees only the neighbour its own scope proves
    _scoped_acl(monkeypatch, tmp_path, [
        {"name": "team-a", "key": TEAM_A_KEY, "kb": ["team-a"]},
    ])
    _write_graph(tmp_path, {
        "src/a.py": ["src/b.py", "src/c.py", "src/ghost.py"],  # out links
        "src/d.py": ["src/a.py"],  # in link
    })
    store = FakeStore([
        _point("p-a", path="src/a.py", kb="team-a", title="A"),
        _point("p-c", path="src/c.py", kb="team-a"),
        _point("p-b", path="src/b.py", kb="team-b"),
        _point("p-d", path="src/d.py", kb="team-b"),
        # src/ghost.py has no point in any kb: unprovable, must stay hidden
    ])
    monkeypatch.setattr(deps, "STORE", store)
    _stub_search(monkeypatch, results=[])
    body = client.post("/documents/related",
                       json={"source": "git", "path": "src/a.py",
                             "repo": "org/repo"},
                       headers=_headers(TEAM_A_KEY)).json()
    assert body["found"] is True
    assert body["graph"] == [{"path": "src/c.py", "direction": "out"}]
    # the document probe (with payload) ran first, then one availability
    # probe per capped neighbour: single point, no payload, scoped filter
    probes = [c for c in store.scroll_calls if c["with_payload"] is False]

    def _probe_path(call):
        return next(cl["match"]["value"] for cl in call["flt"]["must"]
                    if cl["key"] == "path")

    # the probes follow the (path, direction) edge order
    assert [_probe_path(c) for c in probes] == [
        "src/b.py", "src/c.py", "src/d.py", "src/ghost.py"]
    for call in probes:
        assert call["limit"] == 1
        must = call["flt"]["must"]
        assert {"key": "kb", "match": {"any": ["team-a"]}} in must
        assert {"key": "source", "match": {"value": "git"}} in must
        assert {"key": "repo", "match": {"value": "org/repo"}} in must
    assert store.scroll_calls[0]["with_payload"] is True  # the document probe


def test_related_unscoped_key_sees_the_full_graph_without_probes(
        client, tmp_path, monkeypatch):
    # the legacy key: the graph stays complete (graph.json only, even for a
    # foreign kb and a ghost neighbour) and no probe ever runs -- the
    # historical behaviour byte-for-byte
    _write_graph(tmp_path, {
        "src/a.py": ["src/b.py", "src/c.py", "src/ghost.py"],
        "src/d.py": ["src/a.py"],
    })
    store = FakeStore([
        _point("p-a", path="src/a.py", kb="team-a", title="A"),
        _point("p-c", path="src/c.py", kb="team-a"),
        _point("p-b", path="src/b.py", kb="team-b"),
        _point("p-d", path="src/d.py", kb="team-b"),
    ])
    monkeypatch.setattr(deps, "STORE", store)
    _stub_search(monkeypatch, results=[])
    body = client.post("/documents/related",
                       json={"source": "git", "path": "src/a.py",
                             "repo": "org/repo"},
                       headers=HEADERS).json()
    assert body["found"] is True
    assert body["graph"] == [
        {"path": "src/b.py", "direction": "out"},
        {"path": "src/c.py", "direction": "out"},
        {"path": "src/d.py", "direction": "in"},
        {"path": "src/ghost.py", "direction": "out"},
    ]
    # the single document probe is the only scroll: no neighbour probes
    assert len(store.scroll_calls) == 1
    assert store.scroll_calls[0]["with_payload"] is True


class _ProbeFailStore(FakeStore):
    """FakeStore where every payload-less scroll (the neighbour probe) fails.

    The document probe (with payload) still answers, so the test can prove
    the fail-safe policy: a failing probe proves nothing and hides the
    neighbour instead of disclosing it.
    """

    def scroll(self, collection, flt=None, limit=10, with_payload=True,
               offset=None):
        if not with_payload:
            raise QdrantError("POST", "/collections/code/points/scroll",
                              500, "boom")
        return super().scroll(collection, flt, limit, with_payload, offset)


def test_related_scoped_probe_failure_hides_the_neighbour(client, tmp_path,
                                                           monkeypatch):
    _scoped_acl(monkeypatch, tmp_path, [
        {"name": "team-a", "key": TEAM_A_KEY, "kb": ["team-a"]},
    ])
    _write_graph(tmp_path, {"src/a.py": ["src/b.py"]})
    store = _ProbeFailStore([
        _point("p-a", path="src/a.py", kb="team-a", title="A"),
        _point("p-b", path="src/b.py", kb="team-a"),
    ])
    monkeypatch.setattr(deps, "STORE", store)
    _stub_search(monkeypatch, results=[])
    body = client.post("/documents/related",
                       json={"source": "git", "path": "src/a.py",
                             "repo": "org/repo"},
                       headers=_headers(TEAM_A_KEY)).json()
    assert body["found"] is True  # the document itself probed fine
    assert body["graph"] == []  # the neighbour stays hidden: the probe failed
    assert body["similar_error"] is None


# --- the tenant isolation mode (criterion 7, tenant part) -------------------------

def test_document_tenant_reads_only_the_keys_collections(client, tmp_path,
                                                          monkeypatch):
    monkeypatch.setattr(config, "TENANT_ISOLATION", True)
    _scoped_acl(monkeypatch, tmp_path, [
        {"name": "alpha", "key": TEAM_A_KEY, "kb": ["team-a"]},
    ])
    store = TenantFakeStore({
        tenant.tenant_collection("team-a"): [
            _point("p-a", path="src/a.py", kb="team-a", text="a-text")],
        tenant.tenant_collection("team-b"): [
            _point("p-b", path="src/a.py", kb="team-b", text="b-text")],
        config.COLLECTION: [
            _point("p-s", path="src/a.py", kb="team-a", text="shared-text")],
    })
    monkeypatch.setattr(deps, "STORE", store)
    body = client.post("/documents",
                       json={"source": "git", "path": "src/a.py"},
                       headers=_headers(TEAM_A_KEY)).json()
    assert body["found"] is True
    assert body["document"]["text"] == "a-text"
    # the fan-out touched exactly the key's tenant collection: neither the
    # foreign tenant nor the shared one was scrolled
    assert [c["collection"] for c in store.scroll_calls] == [
        tenant.tenant_collection("team-a")]
    must = store.scroll_calls[0]["flt"]["must"]
    assert {"key": "kb", "match": {"any": ["team-a"]}} in must


def test_document_tenant_fanout_dedups_the_same_id(client, tmp_path,
                                                    monkeypatch):
    # a two-kb key fans out over both tenant collections; the same point id
    # (content-addressed chunks) dedups: the first collection wins
    monkeypatch.setattr(config, "TENANT_ISOLATION", True)
    _scoped_acl(monkeypatch, tmp_path, [
        {"name": "alpha", "key": TEAM_A_KEY, "kb": ["team-a", "team-b"]},
    ])
    store = TenantFakeStore({
        tenant.tenant_collection("team-a"): [
            _point("p1", path="src/a.py", kb="team-a", chunk=0,
                   text="a-copy")],
        tenant.tenant_collection("team-b"): [
            _point("p1", path="src/a.py", kb="team-b", chunk=0,
                   text="b-copy")],
    })
    monkeypatch.setattr(deps, "STORE", store)
    body = client.post("/documents",
                       json={"source": "git", "path": "src/a.py"},
                       headers=_headers(TEAM_A_KEY)).json()
    assert body["found"] is True
    doc = body["document"]
    assert doc["chunk_count"] == 1  # the second occurrence dedups
    assert doc["text"] == "a-copy"  # the first collection wins
    assert [c["collection"] for c in store.scroll_calls] == [
        tenant.tenant_collection("team-a"),
        tenant.tenant_collection("team-b")]


def test_related_tenant_probe_and_neighbours_stay_in_scope(client, tmp_path,
                                                            monkeypatch):
    monkeypatch.setattr(config, "TENANT_ISOLATION", True)
    _scoped_acl(monkeypatch, tmp_path, [
        {"name": "alpha", "key": TEAM_A_KEY, "kb": ["team-a"]},
    ])
    _write_graph(tmp_path, {"src/a.py": ["src/b.py", "src/c.py"]})
    store = TenantFakeStore({
        tenant.tenant_collection("team-a"): [
            _point("p-a", path="src/a.py", kb="team-a", title="A"),
            _point("p-c", path="src/c.py", kb="team-a")],
        tenant.tenant_collection("team-b"): [
            _point("p-b", path="src/b.py", kb="team-b")],
    })
    monkeypatch.setattr(deps, "STORE", store)
    _stub_search(monkeypatch, results=[])
    body = client.post("/documents/related",
                       json={"source": "git", "path": "src/a.py",
                             "repo": "org/repo"},
                       headers=_headers(TEAM_A_KEY)).json()
    assert body["found"] is True
    # the foreign tenant neighbour is hidden, the own one is disclosed
    assert body["graph"] == [{"path": "src/c.py", "direction": "out"}]
    # every call (the document probe and the neighbour probes) stayed
    # inside the key's tenant collection
    assert {c["collection"] for c in store.scroll_calls} == {
        tenant.tenant_collection("team-a")}


def test_doc_collections_tenant_mode_requires_a_kb_scope(monkeypatch):
    # the startup gate keeps kb-less keys out of the running service; if one
    # ever reached the surface, the collection resolution fails loudly
    # instead of reading a foreign collection (the booby-trapped store makes
    # "read first" impossible: any scroll would fail the test)
    monkeypatch.setattr(config, "TENANT_ISOLATION", True)
    store = FakeStore([])
    monkeypatch.setattr(deps, "STORE", store)
    with pytest.raises(acl.AclError):
        documents_svc.run_document("git", "src/a.py",
                                   principal=Principal(name="kb-less"))
    with pytest.raises(acl.AclError):
        documents_svc._doc_collections(None)
    assert store.scroll_calls == []


def test_doc_collections_isolation_off_is_the_shared_collection(monkeypatch):
    # off (the default): one collection for every principal, including the
    # scoped ones -- the historical single-collection behaviour
    monkeypatch.setattr(config, "TENANT_ISOLATION", False)
    assert documents_svc._doc_collections(None) == [config.COLLECTION]
    scoped = Principal(name="team-a", kb=("team-a",))
    assert documents_svc._doc_collections(scoped) == [config.COLLECTION]


# ---------------- POST /documents/list ------------------------------------------

def test_list_documents_full_inventory(client, monkeypatch):
    # the inventory question: every document of every source, with the chunk
    # count and the summed token counters per identity -- and no chunk text
    store = FakeStore([
        _point("p1", path="src/b.py", chunk=0, token_count=5),
        _point("p2", path="src/b.py", chunk=1, token_count=7),
        _point("p3", path="src/a.py", chunk=0, token_count=3,
               source="youtrack", repo="youtrack.tamir.rs", kind="issue",
               title="RAG-1"),
    ], matcher=_matches_full)
    monkeypatch.setattr(deps, "STORE", store)
    r = client.post("/documents/list", json={}, headers=HEADERS)
    assert r.status_code == 200
    body = r.json()
    # p1 + p2 are the two chunks of ONE document: three points, two identities
    assert body["total"] == 2
    assert body["scanned_points"] == 3
    assert body["next_offset"] is None
    assert body["limit"] == 100 and body["offset"] == 0  # the defaults echo
    # the deterministic order: (source, repo, path)
    keys = [(d["source"], d["repo"], d["path"]) for d in body["documents"]]
    assert keys == [("git", "org/repo", "src/b.py"),
                    ("youtrack", "youtrack.tamir.rs", "src/a.py")]
    b = body["documents"][0]
    assert b["chunks"] == 2 and b["tokens"] == 12  # 5 + 7
    assert b["kind"] == "code" and b["title"] == "src/b.py"
    assert "text" not in b  # the inventory never carries the chunk text
    # the scan reads the payload field selection, not the full payloads
    assert store.scroll_calls[0]["with_payload"] == documents_svc._LIST_FIELDS


def test_list_documents_pagination_walks_the_whole_list(client, monkeypatch):
    # five documents, a two-item page window and a two-point scroll page:
    # walking next_offset must cover the whole list once, in order
    points = [_point(f"p{i}", path=f"src/{i}.py", chunk=0, token_count=1)
              for i in range(5)]
    store = FakeStore(points, pages=2, matcher=_matches_full)
    monkeypatch.setattr(deps, "STORE", store)
    seen: list[str] = []
    offset = 0
    rounds = 0
    while True:
        body = client.post("/documents/list",
                           json={"limit": 2, "offset": offset},
                           headers=HEADERS).json()
        seen.extend(d["path"] for d in body["documents"])
        assert body["total"] == 5  # the total is the whole inventory, always
        rounds += 1
        if body["next_offset"] is None:
            break
        offset = body["next_offset"]
        assert rounds < 10
    assert seen == [f"src/{i}.py" for i in range(5)]
    # an offset beyond the end is an honest empty window
    body = client.post("/documents/list",
                       json={"limit": 2, "offset": 99}, headers=HEADERS).json()
    assert body["documents"] == [] and body["next_offset"] is None


def test_list_documents_filters_and_invalid_value_400(client, monkeypatch):
    store = FakeStore([
        _point("p1", path="docs/API.md", kind="code"),
        _point("p2", path="docs/INDEXING.md", kind="code"),
        _point("p3", path="rag-x.py", kind="code"),
        _point("p4", path="RAG-1", source="youtrack",
               repo="youtrack.tamir.rs", kind="issue", title="RAG-1"),
    ], matcher=_matches_full)
    monkeypatch.setattr(deps, "STORE", store)

    def total(**filters):
        r = client.post("/documents/list", json={"filters": filters},
                        headers=HEADERS)
        assert r.status_code == 200
        return r.json()["total"]

    assert total() == 4  # no filters: the whole inventory
    assert total(source="youtrack") == 1
    assert total(kind="issue") == 1
    assert total(path_prefix="docs/") == 2  # the prefix match, like /search
    assert total(source="git", path_prefix="docs/") == 2
    # an invalid filter value is a 400 (the /search pattern), before the scan
    r = client.post("/documents/list",
                    json={"filters": {"history": "nope"}}, headers=HEADERS)
    assert r.status_code == 400
    assert "history" in r.json()["detail"]


def test_list_documents_space_title_url_and_updated_window(client, monkeypatch):
    # the new filter keys narrow the inventory through the same matcher:
    # space/title/url exact-or-prefix shapes and the updated_ts window
    store = FakeStore([
        _point("p1", path="docs/API.md", kind="code", title="API guide",
               url="https://x.example/docs/api", space="DOCS"),
        _point("p2", path="docs/FAQ.md", kind="code", title="FAQ",
               url="https://x.example/docs/faq", space="DOCS"),
        _point("p3", path="TM-1", source="youtrack",
               repo="youtrack.tamir.rs", kind="issue", title="Login fails",
               url="https://youtrack.tamir.rs/TM-1", space="TM",
               updated_ts=1000),
        _point("p4", path="TM-2", source="youtrack",
               repo="youtrack.tamir.rs", kind="issue", title="API guide",
               space="TM", updated_ts=5000),
        # a date-less document: the window filters drop it, like any
        # absent-field constraint
        _point("p5", path="TM-3", source="youtrack",
               repo="youtrack.tamir.rs", kind="issue", title="No date here"),
    ], matcher=_matches_full)
    monkeypatch.setattr(deps, "STORE", store)

    def total(**filters):
        r = client.post("/documents/list", json={"filters": filters},
                        headers=HEADERS)
        assert r.status_code == 200
        return r.json()["total"]

    assert total() == 5
    assert total(space="DOCS") == 2
    assert total(space="TM") == 2
    assert total(title="API") == 2  # the prefix contract: API guide + API
    assert total(url="https://x.example/docs/api") == 1
    assert total(updated_from=2000) == 1  # only TM-2 carries a stamp in range
    assert total(updated_to=2000) == 1  # only TM-1
    assert total(source="youtrack", updated_from=2000) == 1
    # an invalid window bound is a 400 before the scan, like /search
    r = client.post("/documents/list",
                    json={"filters": {"updated_from": "x"}}, headers=HEADERS)
    assert r.status_code == 400
    assert "updated_from" in r.json()["detail"]


def test_list_documents_history_points_need_explicit_scope(client, monkeypatch):
    # the default history scope excludes history points (the /search default)
    store = FakeStore([
        _point("p1", path="src/a.py", chunk=0),
        _point("p2", path="src/a.py", chunk=0, is_history=True, branch="old"),
        _point("p3", path="src/b.py", chunk=0, is_history=True),
    ], matcher=_matches_full)
    monkeypatch.setattr(deps, "STORE", store)
    body = client.post("/documents/list", json={}, headers=HEADERS).json()
    assert body["total"] == 1
    assert body["scanned_points"] == 1
    assert body["documents"][0]["chunks"] == 1
    # history=all includes them: the same identity merges, the counts sum
    body = client.post("/documents/list",
                       json={"filters": {"history": "all"}},
                       headers=HEADERS).json()
    assert body["total"] == 2
    assert body["scanned_points"] == 3
    a = next(d for d in body["documents"] if d["path"] == "src/a.py")
    assert a["chunks"] == 2


def test_list_documents_scoped_key_sees_only_its_own_kb(client, tmp_path,
                                                        monkeypatch):
    _scoped_acl(monkeypatch, tmp_path, [
        {"name": "team-a", "key": TEAM_A_KEY, "kb": ["team-a"]},
    ])
    store = FakeStore([
        _point("p-a", path="src/a.py", kb="team-a"),
        _point("p-b", path="src/b.py", kb="team-b"),
    ], matcher=_matches_full)
    monkeypatch.setattr(deps, "STORE", store)
    body = client.post("/documents/list", json={},
                       headers=_headers(TEAM_A_KEY)).json()
    assert body["total"] == 1
    assert body["documents"][0]["path"] == "src/a.py"
    # the forced kb clause rode the scroll (the /search scope pattern)
    must = store.scroll_calls[0]["flt"]["must"]
    assert {"key": "kb", "match": {"any": ["team-a"]}} in must


def test_list_documents_explicit_out_of_scope_filter_is_403(client, tmp_path,
                                                            monkeypatch):
    _scoped_acl(monkeypatch, tmp_path, [
        {"name": "git-only", "key": TEAM_B_KEY, "source": ["git"]},
    ])
    store = FakeStore([], matcher=_matches_full)
    monkeypatch.setattr(deps, "STORE", store)
    r = client.post("/documents/list",
                    json={"filters": {"source": "youtrack"}},
                    headers=_headers(TEAM_B_KEY))
    assert r.status_code == 403
    assert "source" in r.json()["detail"]
    assert store.scroll_calls == []  # decided before any storage read


def test_list_documents_empty_corpus_is_an_empty_list(client, monkeypatch):
    monkeypatch.setattr(deps, "STORE", FakeStore([], matcher=_matches_full))
    r = client.post("/documents/list", json={}, headers=HEADERS)
    assert r.status_code == 200  # never an error
    body = r.json()
    assert body["documents"] == [] and body["total"] == 0
    assert body["next_offset"] is None and body["scanned_points"] == 0


def test_list_documents_require_key(client):
    assert client.post("/documents/list", json={}).status_code == 401
    assert client.post("/documents/list", json={},
                       headers={"x-api-key": "wrong"}).status_code == 401


def test_list_documents_store_failure_is_502(client, monkeypatch):
    store = FakeStore([], error=QdrantError("POST",
                                            "/collections/code/points/scroll",
                                            500, "boom"),
                      matcher=_matches_full)
    monkeypatch.setattr(deps, "STORE", store)
    r = client.post("/documents/list", json={}, headers=HEADERS)
    assert r.status_code == 502
    assert "qdrant 500" in r.json()["detail"]


def test_list_documents_malformed_page_is_502(client, monkeypatch):
    monkeypatch.setattr(deps, "STORE",
                        BrokenStore({"result": {"points": "nope"}}))
    r = client.post("/documents/list", json={}, headers=HEADERS)
    assert r.status_code == 502
    assert "malformed" in r.json()["detail"]


def test_list_documents_clamps_limit_and_offset(client, monkeypatch):
    monkeypatch.setattr(deps, "STORE", FakeStore([], matcher=_matches_full))
    body = client.post("/documents/list", json={"limit": 0, "offset": -5},
                       headers=HEADERS).json()
    assert body["limit"] == 1 and body["offset"] == 0
    body = client.post("/documents/list", json={"limit": 99999},
                       headers=HEADERS).json()
    assert body["limit"] == settings.DOCUMENT_LIST_LIMIT_MAX


def test_list_documents_tenant_fanout_merges_identities(client, tmp_path,
                                                        monkeypatch):
    # a two-kb key fans out over both tenant collections; one identity in
    # both merges into one entry with the summed chunk counts, and the same
    # point id (content-addressed) dedups
    monkeypatch.setattr(config, "TENANT_ISOLATION", True)
    _scoped_acl(monkeypatch, tmp_path, [
        {"name": "alpha", "key": TEAM_A_KEY, "kb": ["team-a", "team-b"]},
    ])
    store = TenantFakeStore({
        tenant.tenant_collection("team-a"): [
            _point("p1", path="src/a.py", kb="team-a", token_count=4),
            _point("p2", path="src/a.py", kb="team-a", token_count=6)],
        tenant.tenant_collection("team-b"): [
            _point("p1", path="src/a.py", kb="team-b", token_count=4),
            _point("p3", path="src/c.py", kb="team-b", token_count=1)],
        tenant.tenant_collection("team-z"): [
            _point("p-x", path="src/z.py", kb="team-z", token_count=9)],
    }, matcher=_matches_full)
    monkeypatch.setattr(deps, "STORE", store)
    body = client.post("/documents/list", json={},
                       headers=_headers(TEAM_A_KEY)).json()
    assert body["total"] == 2  # src/a.py + src/c.py; the foreign kb is absent
    a = next(d for d in body["documents"] if d["path"] == "src/a.py")
    # p1 dedups by its content-addressed id across the collections (the same
    # chunk text): the identity counts the UNIQUE chunks p1 + p2, tokens 4 + 6
    assert a["chunks"] == 2 and a["tokens"] == 10
    assert [c["collection"] for c in store.scroll_calls] == [
        tenant.tenant_collection("team-a"),
        tenant.tenant_collection("team-b")]
