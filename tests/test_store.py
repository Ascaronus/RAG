"""QdrantStore contract (step D2a): every protocol method is one REST call.

The transport is faked at the ``Qdrant.request`` level: the tests assert the
exact paths, methods and bodies the facade sends (byte-identical to the
pre-facade call sites), the key order of the request bodies, and that backend
errors (``QdrantError``) propagate unchanged so the ``"HTTP 404" in str(e)``
checks in the indexer keep working. The scroll tests also cover the document
surface ACL filter: the forced scope clauses built by ``_doc_filter`` must
reach the transport body unchanged.
"""
import pytest

from rag.acl import Principal
from rag.api.services import documents as documents_svc
from rag.qdrant import QdrantError
from rag.store import QdrantStore, VectorStore, get_store

COLLECTION = "code"
LEX = "code_lex"


class FakeTransport:
    """Stand-in for ``rag.qdrant.Qdrant``: records calls, replays answers.

    ``responses`` and ``errors`` map ``(method, path_prefix)`` to the canned
    answer / the exception to raise; a request with no match fails the test.
    """

    def __init__(self, responses=None, errors=None):
        self.calls: list[tuple[str, str, dict | None]] = []
        self.responses = responses or {}
        self.errors = errors or {}

    def request(self, path, method="GET", body=None):
        self.calls.append((method, path, body))
        for (m, prefix), exc in self.errors.items():
            if method == m and path.startswith(prefix):
                raise exc
        for (m, prefix), answer in self.responses.items():
            if method == m and path.startswith(prefix):
                return answer
        raise AssertionError(f"unexpected call: {method} {path}")


def _store(transport) -> QdrantStore:
    return QdrantStore(client=transport)


# --- protocol conformance ---------------------------------------------------------

def test_qdrant_store_implements_every_protocol_method():
    # derived from the protocol itself: every declared method exists on QdrantStore
    protocol_methods = {name for name in vars(VectorStore) if not name.startswith("_")}
    assert protocol_methods, "the protocol declares no methods"
    missing = protocol_methods - set(dir(QdrantStore))
    assert not missing, f"missing: {sorted(missing)}"


def test_get_store_is_a_qdrant_singleton():
    first = get_store()
    second = get_store()
    assert first is second
    assert isinstance(first, QdrantStore)


# --- collection management --------------------------------------------------------

def test_collection_info_is_a_bare_get():
    transport = FakeTransport(responses={("GET", f"/collections/{COLLECTION}"):
                                         {"result": {"points_count": 7}}})
    assert _store(transport).collection_info(COLLECTION) == {"result": {"points_count": 7}}
    assert transport.calls == [("GET", f"/collections/{COLLECTION}", None)]


def test_create_collection_puts_the_vectors_config():
    transport = FakeTransport(responses={("PUT", f"/collections/{COLLECTION}"):
                                         {"result": True}})
    _store(transport).create_collection(COLLECTION, 384)
    assert transport.calls == [
        ("PUT", f"/collections/{COLLECTION}",
         {"vectors": {"size": 384, "distance": "Cosine"}})]


def test_delete_collection():
    transport = FakeTransport(responses={("DELETE", f"/collections/{COLLECTION}"):
                                         {"result": True}})
    _store(transport).delete_collection(COLLECTION)
    assert transport.calls == [("DELETE", f"/collections/{COLLECTION}", None)]


def test_put_payload_index():
    transport = FakeTransport(responses={("PUT", f"/collections/{COLLECTION}/index"):
                                         {"result": True}})
    _store(transport).put_payload_index(COLLECTION, "kb", "keyword")
    assert transport.calls == [
        ("PUT", f"/collections/{COLLECTION}/index",
         {"field_name": "kb", "field_type": "keyword"})]


# --- points ------------------------------------------------------------------------

def test_upsert_points():
    points = [{"id": "p1", "vector": [0.1, 0.2], "payload": {"text": "x"}}]
    transport = FakeTransport(responses={("PUT", f"/collections/{COLLECTION}/points"):
                                         {"result": {"operation_id": 0}}})
    assert _store(transport).upsert_points(COLLECTION, points)["result"]["operation_id"] == 0
    assert transport.calls == [("PUT", f"/collections/{COLLECTION}/points",
                                {"points": points})]


def test_delete_ids():
    transport = FakeTransport(responses={("POST", f"/collections/{COLLECTION}/points/delete"):
                                         {"result": {}}})
    _store(transport).delete_ids(COLLECTION, ["p1", "p2"])
    assert transport.calls == [
        ("POST", f"/collections/{COLLECTION}/points/delete", {"points": ["p1", "p2"]})]


def test_get_points_carries_ids_and_payload_fields():
    transport = FakeTransport(responses={("POST", f"/collections/{COLLECTION}/points"):
                                         {"result": []}})
    _store(transport).get_points(COLLECTION, ["p1"], ["text", "path"])
    assert transport.calls == [
        ("POST", f"/collections/{COLLECTION}/points",
         {"ids": ["p1"], "with_payload": ["text", "path"]})]
    # key order stays ids-first: byte-identical to the pre-facade body
    assert list(transport.calls[0][2].keys()) == ["ids", "with_payload"]


def test_get_points_without_with_payload_omits_it():
    transport = FakeTransport(responses={("POST", f"/collections/{COLLECTION}/points"):
                                         {"result": []}})
    _store(transport).get_points(COLLECTION, ["p1"])
    assert transport.calls[0][2] == {"ids": ["p1"]}


def test_set_payload():
    transport = FakeTransport(responses={("POST", f"/collections/{COLLECTION}/points/payload"):
                                         {"result": {"operation_id": 1}}})
    _store(transport).set_payload(COLLECTION, {"kb": "team-a"}, ["p1", "p2"])
    assert transport.calls == [
        ("POST", f"/collections/{COLLECTION}/points/payload",
         {"payload": {"kb": "team-a"}, "points": ["p1", "p2"]})]


def test_scroll_pagination_bodies():
    transport = FakeTransport(responses={("POST", f"/collections/{COLLECTION}/points/scroll"):
                                         {"result": {"points": [], "next_page_offset": None}}})
    store = _store(transport)
    store.scroll(COLLECTION, limit=128, with_payload=["source", "repo"])
    store.scroll(COLLECTION, limit=128, with_payload=["source", "repo"], offset="p127")
    assert transport.calls[0] == (
        "POST", f"/collections/{COLLECTION}/points/scroll",
        {"limit": 128, "with_payload": ["source", "repo"]})
    assert transport.calls[1] == (
        "POST", f"/collections/{COLLECTION}/points/scroll",
        {"limit": 128, "with_payload": ["source", "repo"], "offset": "p127"})
    assert list(transport.calls[1][2].keys()) == ["limit", "with_payload", "offset"]


def test_scroll_with_filter():
    transport = FakeTransport(responses={("POST", f"/collections/{COLLECTION}/points/scroll"):
                                         {"result": {}}})
    flt = {"must": [{"key": "repo", "match": {"value": "org/repo"}}]}
    _store(transport).scroll(COLLECTION, flt=flt, limit=256, with_payload=False, offset=42)
    assert transport.calls[0][2] == {
        "limit": 256, "with_payload": False, "filter": flt, "offset": 42}


def test_scroll_carries_the_acl_scope_filter():
    # the document surface builds its scroll filter through _doc_filter: the
    # forced key-scope clauses (kb/repo any) must reach the transport body
    # byte-for-byte -- without them the scope would be decorative and the
    # backend would happily serve foreign points
    principal = Principal(name="team-a", kb=("team-a",), repo=("org/repo",))
    flt = documents_svc._doc_filter("git", "src/a.py", "org/repo", principal)
    transport = FakeTransport(responses={("POST", f"/collections/{COLLECTION}/points/scroll"):
                                         {"result": {"points": [],
                                                     "next_page_offset": None}}})
    _store(transport).scroll(COLLECTION, flt=flt, limit=256, with_payload=True)
    body = transport.calls[0][2]
    assert body["filter"] == flt
    must = body["filter"]["must"]
    # the forced clauses come first (SCOPES order), then the identity ones
    assert must[0] == {"key": "kb", "match": {"any": ["team-a"]}}
    assert must[1] == {"key": "repo", "match": {"any": ["org/repo"]}}
    assert {"key": "source", "match": {"value": "git"}} in must
    assert {"key": "path", "match": {"value": "src/a.py"}} in must
    assert {"key": "repo", "match": {"value": "org/repo"}} in must


# --- search ------------------------------------------------------------------------

def test_dense_search_body():
    transport = FakeTransport(responses={("POST", f"/collections/{COLLECTION}/points/search"):
                                         {"result": []}})
    flt = {"must": [{"key": "kb", "match": {"value": "team-a"}}]}
    _store(transport).dense_search(COLLECTION, [0.1, 0.2], flt, 42)
    assert transport.calls == [
        ("POST", f"/collections/{COLLECTION}/points/search",
         {"vector": [0.1, 0.2], "limit": 42, "with_payload": True, "filter": flt})]
    assert list(transport.calls[0][2].keys()) == [
        "vector", "limit", "with_payload", "filter"]


def test_dense_search_without_filter_omits_it():
    transport = FakeTransport(responses={("POST", f"/collections/{COLLECTION}/points/search"):
                                         {"result": []}})
    _store(transport).dense_search(COLLECTION, [0.5], None, 5)
    body = transport.calls[0][2]
    assert body == {"vector": [0.5], "limit": 5, "with_payload": True}
    assert "filter" not in body


def test_sparse_search_uses_the_named_vector_form():
    transport = FakeTransport(responses={("POST", f"/collections/{LEX}/points/search"):
                                         {"result": []}})
    vec = {"indices": [1, 2], "values": [1.0, 1.0]}
    _store(transport).sparse_search(LEX, vec, None, 10)
    # the body is built by rag.lexical.lex_search_body: the only form this
    # Qdrant build accepts for modifier=idf
    assert transport.calls == [
        ("POST", f"/collections/{LEX}/points/search",
         {"vector": {"name": "sparse", "vector": vec},
          "limit": 10, "with_payload": True})]


def test_sparse_search_with_filter():
    transport = FakeTransport(responses={("POST", f"/collections/{LEX}/points/search"):
                                         {"result": []}})
    flt = {"must": [{"key": "repo", "match": {"value": "org/repo"}}]}
    _store(transport).sparse_search(LEX, {"indices": [7], "values": [1.0]}, flt, 3)
    body = transport.calls[0][2]
    assert body["filter"] == flt
    assert body["vector"] == {"name": "sparse", "vector": {"indices": [7], "values": [1.0]}}


# --- stats -------------------------------------------------------------------------

def test_count_sends_exact_true_and_returns_the_raw_response():
    transport = FakeTransport(responses={("POST", f"/collections/{LEX}/points/count"):
                                         {"result": {"count": 3}}})
    res = _store(transport).count(LEX)
    assert transport.calls == [("POST", f"/collections/{LEX}/points/count",
                                {"exact": True})]
    # the raw response passes through: the caller keeps its .get-chain
    assert res == {"result": {"count": 3}}


def test_count_with_filter():
    transport = FakeTransport(responses={("POST", f"/collections/{COLLECTION}/points/count"):
                                         {"result": {"count": 0}}})
    flt = {"must": [{"key": "kb", "match": {"value": "team-a"}}]}
    _store(transport).count(COLLECTION, flt)
    assert transport.calls[0][2] == {"exact": True, "filter": flt}


def test_facet_single_key_body():
    transport = FakeTransport(responses={("POST", f"/collections/{COLLECTION}/facet"):
                                         {"result": {"hits": []}}})
    _store(transport).facet(COLLECTION, "repo")
    assert transport.calls == [
        ("POST", f"/collections/{COLLECTION}/facet",
         {"key": "repo", "exact": True, "limit": 20})]


def test_facet_custom_exact_limit_and_filter():
    transport = FakeTransport(responses={("POST", f"/collections/{COLLECTION}/facet"):
                                         {"result": {"hits": []}}})
    flt = {"must": [{"key": "source", "match": {"value": "git"}}]}
    _store(transport).facet(COLLECTION, "source", flt=flt, exact=False, limit=5)
    assert transport.calls[0][2] == {
        "key": "source", "exact": False, "limit": 5, "filter": flt}


# --- error contract ------------------------------------------------------------------

def test_qdrant_error_propagates_unchanged():
    err = QdrantError("POST", f"/collections/{COLLECTION}/points/search", 404, "not found")
    transport = FakeTransport(errors={("POST", f"/collections/{COLLECTION}/points/search"): err})
    with pytest.raises(QdrantError) as excinfo:
        _store(transport).dense_search(COLLECTION, [0.1], None, 5)
    # the exact exception object: the indexer's "HTTP 404" string checks rely
    # on the "<METHOD> <path>: HTTP <code>: <detail>" form
    assert excinfo.value is err
    assert str(err) == f"POST /collections/{COLLECTION}/points/search: HTTP 404: not found"
    assert "HTTP 404" in str(excinfo.value)


def test_error_propagates_from_get_too():
    err = QdrantError("GET", f"/collections/{LEX}", 404, "missing")
    transport = FakeTransport(errors={("GET", f"/collections/{LEX}"): err})
    with pytest.raises(QdrantError):
        _store(transport).collection_info(LEX)