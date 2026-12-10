"""Vector store facade: the backend-neutral operation set plus the Qdrant
implementation (step D2a).

``VectorStore`` is the protocol both services (indexer and API) rely on;
``QdrantStore`` implements it on top of the shared ``rag.qdrant.Qdrant``
client. The implementation is thin: one method maps to one existing REST
call - the same paths, the same bodies, the same exceptions (``QdrantError``
and ``urllib.error.URLError`` propagate unchanged), so swapping the call
sites does not change the wire behavior.

Operations that are genuinely Qdrant-specific stay out of the protocol and
keep using the raw client: the collection snapshot in the indexer's recreate
path and the lexical-channel management in ``rag.indexer.store`` (sparse
collection config checks, the mirror upsert, rebuild/reconcile).

Backend selection (step D2b, plan item 47): ``get_store()`` reads
``RAG_VECTOR_BACKEND`` ("qdrant" - the default - or "sqlite", the
``SqliteStore`` single-file backend for weak hardware / single-container
deploys) and ``RAG_VECTOR_SQLITE_PATH`` for the sqlite file location.
``reset_stores()`` drops the cached singleton (tests need it after changing
the environment).
"""
import os
from typing import Protocol

from rag import config
from rag.lexical import LEX_VECTOR, lex_search_body
from rag.qdrant import Qdrant


class VectorStore(Protocol):
    """Backend-neutral vector store operations.

    Every method returns the raw backend response (the ``dict`` the storage
    layer produced); callers keep their existing parsing. Filters use the
    Qdrant-style ``{"must": [...]}`` structure.
    """

    # --- collection management ---

    def collection_info(self, collection: str) -> dict: ...

    def create_collection(self, collection: str, dim: int) -> dict: ...

    def delete_collection(self, collection: str) -> dict: ...

    def put_payload_index(self, collection: str, field: str, field_type: str) -> dict: ...

    # --- points ---

    def upsert_points(self, collection: str, points: list[dict]) -> dict: ...

    def delete_ids(self, collection: str, ids: list) -> dict: ...

    def get_points(self, collection: str, ids: list, with_payload=None) -> dict: ...

    def set_payload(self, collection: str, payload: dict, points: list) -> dict: ...

    def scroll(self, collection: str, flt=None, limit: int = 10,
               with_payload=True, offset=None) -> dict: ...

    # --- search ---

    def dense_search(self, collection: str, vector: list[float], flt=None,
                     limit: int = 10, with_payload: bool = True) -> dict: ...

    def sparse_search(self, collection: str, vector: dict, flt=None,
                      limit: int = 10, with_payload: bool = True) -> dict: ...

    # --- stats ---

    def count(self, collection: str, flt=None) -> dict: ...

    def facet(self, collection: str, key: str, flt=None,
              exact: bool = True, limit: int = 20) -> dict: ...


class QdrantStore:
    """The Qdrant backend of the ``VectorStore`` protocol.

    Thin layer over ``rag.qdrant.Qdrant``: each method is one REST call with
    the exact path, method and body the call sites used before the facade.
    ``client`` can be injected (tests); ``url``/``api_key`` are then ignored.
    """

    def __init__(self, url: str = "", api_key: str = "", client: Qdrant | None = None):
        self.client = client if client is not None else Qdrant(url, api_key)

    # --- collection management ---

    def collection_info(self, collection: str) -> dict:
        return self.client.request(f"/collections/{collection}", "GET")

    def create_collection(self, collection: str, dim: int) -> dict:
        return self.client.request(
            f"/collections/{collection}", "PUT",
            {"vectors": {"size": dim, "distance": "Cosine"}},
        )

    def delete_collection(self, collection: str) -> dict:
        return self.client.request(f"/collections/{collection}", "DELETE")

    def put_payload_index(self, collection: str, field: str, field_type: str) -> dict:
        return self.client.request(
            f"/collections/{collection}/index", "PUT",
            {"field_name": field, "field_type": field_type},
        )

    # --- points ---

    def upsert_points(self, collection: str, points: list[dict]) -> dict:
        return self.client.request(
            f"/collections/{collection}/points", "PUT", {"points": points})

    def delete_ids(self, collection: str, ids: list) -> dict:
        return self.client.request(
            f"/collections/{collection}/points/delete", "POST", {"points": ids})

    def get_points(self, collection: str, ids: list, with_payload=None) -> dict:
        body: dict = {"ids": ids}
        if with_payload is not None:
            body["with_payload"] = with_payload
        return self.client.request(f"/collections/{collection}/points", "POST", body)

    def set_payload(self, collection: str, payload: dict, points: list) -> dict:
        return self.client.request(
            f"/collections/{collection}/points/payload", "POST",
            {"payload": payload, "points": points},
        )

    def scroll(self, collection: str, flt=None, limit: int = 10,
               with_payload=True, offset=None) -> dict:
        body: dict = {"limit": limit, "with_payload": with_payload}
        if flt:
            body["filter"] = flt
        if offset:
            body["offset"] = offset
        return self.client.request(f"/collections/{collection}/points/scroll", "POST", body)

    # --- search ---

    def dense_search(self, collection: str, vector: list[float], flt=None,
                     limit: int = 10, with_payload: bool = True) -> dict:
        body: dict = {"vector": vector, "limit": limit, "with_payload": with_payload}
        if flt:
            body["filter"] = flt
        return self.client.request(f"/collections/{collection}/points/search", "POST", body)

    def sparse_search(self, collection: str, vector: dict, flt=None,
                      limit: int = 10, with_payload: bool = True) -> dict:
        # The named sparse vector of the lexical channel (rag.lexical): on this
        # Qdrant build only /points/search with {"name": ..., "vector": ...}
        # applies modifier=idf; the body is built by the shared helper so the
        # wire shape stays identical to the pre-facade call sites.
        body = lex_search_body(LEX_VECTOR, vector, limit, flt, with_payload)
        return self.client.request(f"/collections/{collection}/points/search", "POST", body)

    # --- stats ---

    def count(self, collection: str, flt=None) -> dict:
        body: dict = {"exact": True}
        if flt:
            body["filter"] = flt
        return self.client.request(f"/collections/{collection}/points/count", "POST", body)

    def facet(self, collection: str, key: str, flt=None,
              exact: bool = True, limit: int = 20) -> dict:
        # POST /facet takes a single "key" on this Qdrant build (the multi-key
        # /facets variants answer 404), so one call maps to one facet key.
        body: dict = {"key": key, "exact": exact, "limit": limit}
        if flt:
            body["filter"] = flt
        return self.client.request(f"/collections/{collection}/facet", "POST", body)


_store: VectorStore | None = None


def get_store() -> VectorStore:
    """The process-wide store singleton, selected by the environment.

    ``RAG_VECTOR_BACKEND`` picks the backend: "qdrant" (the default; built
    from the shared config ``rag.config.QDRANT_URL`` / ``QDRANT_API_KEY``)
    or "sqlite" (``rag.sqlite_store.SqliteStore``, file location
    ``RAG_VECTOR_SQLITE_PATH``, default ``/data/rag.sqlite`` - the indexer
    and the api containers must share one volume there). Any other value
    raises ``ValueError`` at the first ``get_store()`` call.
    """
    global _store
    if _store is None:
        backend = os.environ.get("RAG_VECTOR_BACKEND", "qdrant").strip().lower()
        if backend == "qdrant":
            _store = QdrantStore(config.QDRANT_URL, config.QDRANT_API_KEY)
        elif backend == "sqlite":
            from rag.sqlite_store import SqliteStore

            path = os.environ.get("RAG_VECTOR_SQLITE_PATH", "/data/rag.sqlite")
            _store = SqliteStore(path)
        else:
            raise ValueError(
                f"RAG_VECTOR_BACKEND={backend!r}: unknown backend "
                "(expected 'qdrant' or 'sqlite')")
    return _store


def reset_stores() -> None:
    """Drop the cached singleton (tests: change the environment, then reset)."""
    global _store
    _store = None