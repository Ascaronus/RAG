"""The lexical (BM25 sparse) channel of hybrid search, API side.

The BM25 dictionary (unigrams+bigrams, term_id = sha256 % 2^31) lives in
``rag.lexical`` — the single copy shared with the indexer. The point values are
the tf component of BM25 with a fixed REF_LEN, the query values are ones, idf
is applied by Qdrant itself via modifier:"idf". Verified on build 1.16.0
(probes/lex-probe.sh): a rare term 1.204 vs 0.105 for a frequent one at equal
tf; document length works through the point values.

The query goes strictly to /points/search with a named vector: /points/query on
this build does not apply the modifier (idf disappears), and `{"vector":..., "using":
...}` is rejected (NamedVectorStruct) — see the ``rag.lexical`` docstring.
"""
from rag import config, lexical
from rag.api import settings
from rag.api.deps import STORE
from rag.qdrant import QdrantError
from rag.sqlite_store import SqliteStore, SqliteStoreError

_lex_ok: bool | None = None

# TB-64 (tenant isolation, epic TB-64 / ADR-0001): per-collection availability
# cache. With RAG_TENANT_ISOLATION on the search fans out over the principal's
# tenant lexical mirrors, so availability is checked per collection name and
# cached separately; the shared-collection path keeps the single _lex_ok flag.
_lex_ok_by_collection: dict[str, bool] = {}


def _collection_lex_ok(collection: str) -> bool:
    """One named lexical collection: exists AND its sparse config matches ours.

    The per-collection variant of the :func:`lex_available` check, used by the
    tenant fan-out. Same contract on the sqlite backend (plan item 47): the
    ``_lex`` alias resolves to the base collection inside the store, so the
    channel is available when the store supports FTS and the points table
    exists. Any failure is False: that mirror degrades to dense-only instead
    of breaking the request.
    """
    try:
        if isinstance(STORE, SqliteStore):
            return STORE.lex_supported() and bool(
                STORE.collection_info(collection).get("result"))
        info = STORE.collection_info(collection)
        cfg = lexical.lex_sparse_params(info)
        want = lexical.lex_collection_body()["sparse_vectors"][lexical.LEX_VECTOR]
        got = cfg.get(lexical.LEX_VECTOR) or {}
        return got.get("modifier", "none") == want["modifier"]
    except Exception:
        return False


def lex_available(collection: str | None = None) -> bool:
    """The collection exists AND its sparse-vector config matches ours.

    A config match is mandatory: without modifier:"idf" the BM25 scores are silently
    distorted, and they cannot be compared with dense ranks. The cache is reset on
    a request error, so the channel can come back after the collection is recreated.

    On the sqlite backend (plan item 47) the lexical channel lives inside the
    store itself (FTS5 over the dense collection's texts): the channel is
    available when the store supports FTS and the dense collection exists -
    there is no separate sparse collection whose config could diverge.

    ``collection`` (TB-64 tenant fan-out) checks one named lexical collection
    with its own cache entry; None keeps the historical single-collection
    behaviour (``config.LEX_COLLECTION``), byte-for-byte.
    """
    global _lex_ok
    if not settings.LEX_ENABLED:
        return False
    if collection is not None:
        cached = _lex_ok_by_collection.get(collection)
        if cached is not None:
            return cached
        ok = _collection_lex_ok(collection)
        _lex_ok_by_collection[collection] = ok
        return ok
    if _lex_ok is None:
        try:
            if isinstance(STORE, SqliteStore):
                _lex_ok = STORE.lex_supported() and bool(
                    STORE.collection_info(config.COLLECTION).get("result"))
            else:
                info = STORE.collection_info(config.LEX_COLLECTION)
                cfg = lexical.lex_sparse_params(info)
                want = lexical.lex_collection_body()["sparse_vectors"][lexical.LEX_VECTOR]
                got = cfg.get(lexical.LEX_VECTOR) or {}
                _lex_ok = got.get("modifier", "none") == want["modifier"]
        except Exception:
            _lex_ok = False
    return _lex_ok


def lex_points_count(collection: str | None = None) -> int | None:
    """Point count of one lexical collection (None = the shared one, or an error)."""
    try:
        target = collection if collection is not None else config.LEX_COLLECTION
        return STORE.count(target).get("result", {}).get("count")
    except Exception:
        return None


def lexical_hits(query: str, flt: dict | None, limit: int,
                 collection: str | None = None) -> list[dict]:
    """`code_lex` points, ranked by BM25 (idf is applied by Qdrant).

    ``collection`` (TB-64 tenant fan-out) targets one named lexical mirror;
    None keeps the historical shared ``config.LEX_COLLECTION`` target.
    """
    vec = lexical.query_vector(query)
    if not vec.get("indices"):
        return []
    target = collection if collection is not None else config.LEX_COLLECTION
    try:
        res = STORE.sparse_search(target, vec, flt, max(limit, 1))
    except (QdrantError, SqliteStoreError):
        if collection is not None:
            # format/config diverged for this mirror only: switch it to dense
            _lex_ok_by_collection[collection] = False
        else:
            _lex_ok = False  # format/config diverged - switch to dense
        return []
    out = []
    for h in res.get("result", []):
        p = h.get("payload") or {}
        out.append({"id": str(h.get("id")), "lex_score": h.get("score", 0.0), "payload": p})
    return out