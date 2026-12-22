"""Document surface endpoints (POST /documents, POST /documents/related).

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
and the non-git empty graph.
"""
import json

import pytest
from fastapi.testclient import TestClient

from rag import config, events
from rag.api import deps, settings
from rag.api.main import _QUOTA_PATHS, app
from rag.api.services import search as search_svc
from rag.indexer import graph_store
from rag.qdrant import QdrantError

# conftest.py sets RAG_API_KEYS to this value before any rag.* import
KEY = "test-key-do-not-use-123456"
HEADERS = {"x-api-key": KEY}


# ---------------- fakes ----------------------------------------------------------

def _matches(point: dict, flt) -> bool:
    """The exact-match must-clauses the document service builds."""
    for clause in (flt or {}).get("must", []):
        value = (point.get("payload") or {}).get(clause["key"])
        if value != clause["match"]["value"]:
            return False
    return True


class FakeStore:
    """``VectorStore`` stand-in serving scroll pages from a point list.

    ``pages`` is the page size the fake hands out per call (the service asks
    for 256; a smaller page size exercises the offset pagination). Offsets
    follow the Qdrant contract: exclusive, the last seen point id.
    """

    def __init__(self, points, pages=256, error=None):
        self.points = points
        self.pages = pages
        self.error = error
        self.scroll_calls: list[dict] = []

    def scroll(self, collection, flt=None, limit=10, with_payload=True, offset=None):
        self.scroll_calls.append({"collection": collection, "flt": flt,
                                  "limit": limit, "offset": offset})
        if self.error is not None:
            raise self.error
        matched = [p for p in self.points if _matches(p, flt)]
        start = 0
        if offset is not None:
            for i, p in enumerate(matched):
                if str(p["id"]) == str(offset):
                    start = i + 1
                    break
            else:
                start = len(matched)  # an unknown id: nothing is left
        page = matched[start:start + self.pages]
        # the real backends always carry the key (null when exhausted)
        more = start + len(page) < len(matched)
        result = {"points": page,
                  "next_page_offset": str(page[-1]["id"]) if more and page else None}
        return {"result": result}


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
    assert {"/documents", "/documents/related"} <= set(_QUOTA_PATHS)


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
