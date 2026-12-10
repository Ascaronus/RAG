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


def lex_available() -> bool:
    """The collection exists AND its sparse-vector config matches ours.

    A config match is mandatory: without modifier:"idf" the BM25 scores are silently
    distorted, and they cannot be compared with dense ranks. The cache is reset on
    a request error, so the channel can come back after the collection is recreated.

    On the sqlite backend (plan item 47) the lexical channel lives inside the
    store itself (FTS5 over the dense collection's texts): the channel is
    available when the store supports FTS and the dense collection exists -
    there is no separate sparse collection whose config could diverge.
    """
    global _lex_ok
    if not settings.LEX_ENABLED:
        return False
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


def lex_points_count() -> int | None:
    try:
        return STORE.count(config.LEX_COLLECTION).get("result", {}).get("count")
    except Exception:
        return None


def lexical_hits(query: str, flt: dict | None, limit: int) -> list[dict]:
    """`code_lex` points, ranked by BM25 (idf is applied by Qdrant)."""
    vec = lexical.query_vector(query)
    if not vec.get("indices"):
        return []
    try:
        res = STORE.sparse_search(config.LEX_COLLECTION, vec, flt, max(limit, 1))
    except (QdrantError, SqliteStoreError):
        _lex_ok = False  # format/config diverged — switch to dense
        return []
    out = []
    for h in res.get("result", []):
        p = h.get("payload") or {}
        out.append({"id": str(h.get("id")), "lex_score": h.get("score", 0.0), "payload": p})
    return out