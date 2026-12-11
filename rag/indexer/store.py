"""Every Qdrant interaction of the indexer: collection setup, writes, the
lexical-channel management and the channel reconciliation.

Error contract: the shared client (``rag.qdrant``) raises ``QdrantError`` —
a ``RuntimeError`` subclass whose ``str()`` is ``"<METHOD> <path>: HTTP <code>:
<detail>"`` — so the ``"HTTP 404" in str(e)`` checks below keep working;
connection problems propagate as ``urllib.error.URLError``.

The lexical channel is strictly additive to `code`: on any sparse-channel
trouble it is disabled and indexing proceeds as before; the dense channel is
the source of truth and its failure stops writing the file.
"""
import os
import sys

from rag import lexical
from rag.indexer.settings import (
    ALLOW_RECREATE, COLLECTION, DIM, LEX_COLLECTION, LEX_ENABLED,
    QDRANT_API_KEY, QDRANT_URL,
)
from rag.qdrant import Qdrant
from rag.store import get_store

# Vector-store backend selection (plan item 47): the same env rag.store reads.
# The Qdrant-specific parts of the indexer - the lexical mirror collection
# (ensure_lex_collection / lex_upsert / lex_delete_ids / lex_rebuild /
# lex_reconcile) and the raw REST paths (collection snapshots, payload
# indexes) - are gated by this flag. On the sqlite backend the store serves
# the lexical channel itself (FTS5 inside the dense collection), so every
# lex call is a no-op and the raw paths are translated or skipped.
VECTOR_BACKEND = os.environ.get("RAG_VECTOR_BACKEND", "qdrant").strip().lower()
LEX_BACKEND_ENABLED = VECTOR_BACKEND in ("", "qdrant")

CLIENT = Qdrant(QDRANT_URL, QDRANT_API_KEY)
# Facade for the backend-neutral operations (step D2a); since step D2b it is
# the backend selected by RAG_VECTOR_BACKEND (qdrant default, sqlite
# optional). The raw client and the qdrant() helper below stay for the
# Qdrant-specific paths: the collection snapshot in the recreate path and the
# whole lexical channel.
STORE = get_store()


def qdrant(path: str, method: str = "GET", body: dict | None = None) -> dict:
    """Raw REST helper for the Qdrant-specific paths.

    On the qdrant backend: one call to the shared client, unchanged. On the
    sqlite backend the raw client has nothing to talk to, so the two raw
    paths the write path still uses are translated to the equivalent facade
    calls (the payload-index PUT is a store no-op, the scroll goes to
    ``STORE.scroll``); anything else raises.
    """
    if LEX_BACKEND_ENABLED:
        return CLIENT.request(path, method, body)
    if method == "PUT" and path.endswith("/index"):
        collection = path.split("/")[2]
        body = body or {}
        return STORE.put_payload_index(
            collection, body.get("field_name", ""), body.get("field_type", ""))
    if method == "POST" and path.endswith("/points/scroll"):
        collection = path.split("/")[2]
        body = body or {}
        return STORE.scroll(collection, flt=body.get("filter"),
                            limit=body.get("limit", 10),
                            with_payload=body.get("with_payload", True),
                            offset=body.get("offset"))
    raise RuntimeError(
        f"qdrant backend disabled: raw call not available: {method} {path}")


def ensure_collection(name: str | None = None, dim: int | None = None):
    """Creates the collection; on a dimension mismatch it does NOT silently drop data.

    ``name``/``dim`` default to the configured collection (COLLECTION/DIM); the
    multi-model plan (``RAG_EMBED_MODELS``, plan item 34) passes its own
    collection and dimension per entry.
    """
    name = name or COLLECTION
    dim = dim or DIM
    try:
        info = STORE.collection_info(name)["result"]
        vectors_cfg = (info.get("config", {}).get("params", {}) or {}).get("vectors") or {}
        size = vectors_cfg.get("size") if isinstance(vectors_cfg, dict) else None
        if size is not None and size != dim:
            if not ALLOW_RECREATE:
                sys.exit(
                    f"collection {name}: dim {size} != {dim}. This would delete the entire index. "
                    "Take a snapshot and run with RAG_ALLOW_RECREATE=true if recreation is agreed."
                )
            # snapshots have no backend-neutral counterpart: a Qdrant-only safety net
            if LEX_BACKEND_ENABLED:
                snap = qdrant(f"/collections/{name}/snapshots", "POST")
                print(f"snapshot before recreating: {snap.get('result', {}).get('name', 'n/a')}", flush=True)
            else:
                print(f"[store] {name}: recreating without a snapshot (sqlite backend)", flush=True)
            STORE.delete_collection(name)
        else:
            # the collection already exists — still bring the payload indexes up to date (idempotent)
            index_payload_fields(name)
            return
    except RuntimeError as e:
        if "HTTP 404" not in str(e):
            raise
    STORE.create_collection(name, dim)
    index_payload_fields(name)


def index_payload_fields(name: str | None = None):
    """Payload indexes per the contract; PUT is idempotent — it can run every cycle."""
    name = name or COLLECTION
    for field, ftype in (
        ("repo", "keyword"), ("path", "keyword"), ("commit", "keyword"),
        ("kind", "keyword"), ("source", "keyword"), ("url", "keyword"),
        # external sources (stage 4): space — project/category, hash — chunk sha256
        ("space", "keyword"), ("hash", "keyword"),
        # knowledge bases (plan item 23): filter/search by kb name
        ("kb", "keyword"),
        # history indexing (TB-63): labels on history points and on current
        # points when the feature is on; the indexes are additive and idempotent
        ("branch", "keyword"), ("commit_ts", "integer"), ("is_history", "bool"),
        ("token_count", "integer"),
        ("text", "text"),
    ):
        qdrant(
            f"/collections/{name}/index",
            "PUT",
            {"field_name": field, "field_type": ftype},
        )


# --- lexical channel of hybrid search (stage 6) ---------------------------------
# A separate sparse collection, not a sparse vector in `code`: Qdrant 1.16.0 does not
# allow adding a sparse vector to an existing collection, and recreating `code` would
# break the "additive operations only" contract. Everything here is additive: `code` is
# not changed, on any sparse-channel trouble it is disabled and indexing proceeds as before.
LEX_MIRROR_KEYS = ("kind", "source", "repo", "space", "path", "url", "commit", "title", "chunk",
                   "token_count", "kb", "branch", "commit_ts", "is_history")
LEX_FILTER_FIELDS = (
    ("kind", "keyword"), ("source", "keyword"), ("repo", "keyword"),
    ("commit", "keyword"), ("space", "keyword"), ("path", "keyword"),
    ("kb", "keyword"),
    # history indexing (TB-63): the lexical channel mirrors the history labels
    ("branch", "keyword"), ("commit_ts", "integer"), ("is_history", "bool"),
    ("token_count", "integer"),
)

_lex_state = "unknown"  # unknown -> ok | off
_lex_baseline: tuple[int, int] | None = None  # (dense, lex) after the last full reconciliation


def lex_collection_config_ok() -> bool:
    """The sparse vector's name in the existing collection must match ours."""
    try:
        sparse = lexical.lex_sparse_params(qdrant(f"/collections/{LEX_COLLECTION}"))
    except Exception:
        return True  # we do not read this build's config shape — do not disable the channel just in case
    if not sparse:
        print(f"[lex] no sparse vector in {LEX_COLLECTION} — channel disabled", flush=True)
        return False
    if lexical.LEX_VECTOR not in sparse:
        print(f"[lex] the sparse vector is named not {lexical.LEX_VECTOR!r} ({list(sparse)}) "
              f"— channel disabled", flush=True)
        return False
    modifier = (sparse.get(lexical.LEX_VECTOR) or {}).get("modifier")
    if modifier != lexical.LEX_MODIFIER:
        # idf is given by Qdrant; without it the ranking is worse, but still valid
        print(f"[lex] modifier={modifier!r}, expected {lexical.LEX_MODIFIER!r} — "
              f"the lexical channel will run without idf", flush=True)
    return True


def ensure_lex_collection() -> bool:
    """Creates the sparse collection (only if it does not exist) and prepares the payload indexes."""
    global _lex_state
    if not LEX_BACKEND_ENABLED:
        # sqlite backend: the store serves the lexical channel itself (FTS5
        # over the dense collection's texts), there is no separate sparse
        # collection to manage - every lex call downstream is a no-op.
        _lex_state = "off"
        return False
    if not LEX_ENABLED:
        _lex_state = "off"
        return False
    if _lex_state == "ok":
        return True
    try:
        qdrant(f"/collections/{LEX_COLLECTION}")
    except RuntimeError as e:
        if "HTTP 404" not in str(e):
            print(f"[lex] {LEX_COLLECTION} unreadable: {e} — channel disabled", flush=True)
            _lex_state = "off"
            return False
        try:
            qdrant(f"/collections/{LEX_COLLECTION}", "PUT", lexical.lex_collection_body())
            print(f"[lex] created sparse collection {LEX_COLLECTION} "
                  f"(modifier={lexical.LEX_MODIFIER})", flush=True)
        except RuntimeError as ce:
            print(f"[lex] failed to create {LEX_COLLECTION}: {ce} — channel disabled", flush=True)
            _lex_state = "off"
            return False
    if not lex_collection_config_ok():
        _lex_state = "off"
        return False
    for field, ftype in LEX_FILTER_FIELDS:
        try:
            qdrant(f"/collections/{LEX_COLLECTION}/index", "PUT",
                   {"field_name": field, "field_type": ftype})
        except RuntimeError as e:
            # without the index the filter still works, just slower
            print(f"[lex] payload index {field}: {e}", flush=True)
    _lex_state = "ok"
    return True


def lex_mirror_points(points: list[dict]) -> list[dict]:
    """Dense-channel points -> sparse points with the same ids and a payload slice.

    The same id is the point of the hybrid: the API merges the channels by id (RRF),
    a separate dedup is not needed. `text` is not written to the lexical collection:
    it weighs twice as much as the weights themselves, and for text the API goes
    to the dense channel.
    """
    mirror = []
    for p in points:
        pl = p.get("payload") or {}
        vec = lexical.doc_vector(pl.get("text", ""))
        if not vec:
            continue
        mirror.append({
            "id": p["id"],
            "vector": {lexical.LEX_VECTOR: vec},
            "payload": {k: pl[k] for k in LEX_MIRROR_KEYS if k in pl},
        })
    return mirror


def lex_upsert(points: list[dict]):
    if not ensure_lex_collection():
        return
    mirror = lex_mirror_points(points)
    if mirror:
        qdrant(f"/collections/{LEX_COLLECTION}/points", "PUT", {"points": mirror})


def upsert_points(points: list[dict]):
    """The dense channel is the source of truth: its failure stops writing the file.

    A lexical-channel failure is not counted: without it search remains fully working,
    just without the second channel, and it will be rebuilt during reconciliation.
    """
    STORE.upsert_points(COLLECTION, points)
    try:
        lex_upsert(points)
    except Exception as e:
        print(f"[lex] upsert skipped (dense channel intact): {str(e)[:200]}", flush=True)


def lex_delete_ids(ids: list[str]):
    if _lex_state != "ok" or not ids:
        return
    for start in range(0, len(ids), 256):
        try:
            qdrant(f"/collections/{LEX_COLLECTION}/points/delete",
                   "POST", {"points": ids[start:start + 256]})
        except Exception as e:
            print(f"[lex] delete skipped: {str(e)[:200]}", flush=True)


def collection_points_count(name: str) -> int | None:
    try:
        return int(STORE.collection_info(name)["result"].get("points_count", 0))
    except Exception:
        return None


def lex_rebuild():
    """Rebuilds the lexical channel from the dense one: text is in the payload, embeddings are not needed.

    It also cleans up orphans — sparse-channel points that have no pair in the dense one.
    The operation is additive to `code`: it reads it and never writes to it.
    """
    made, seen, offset = 0, 0, None
    known: set[str] = set()
    while True:
        body: dict = {"limit": 64, "with_payload": True}
        if offset:
            body["offset"] = offset
        res = qdrant(f"/collections/{COLLECTION}/points/scroll", "POST", body).get("result", {})
        page = res.get("points", [])
        seen += len(page)
        known.update(p["id"] for p in page)
        mirror = lex_mirror_points(page)
        if mirror:
            qdrant(f"/collections/{LEX_COLLECTION}/points", "PUT", {"points": mirror})
            made += len(mirror)
        offset = res.get("next_page_offset")
        if not offset:
            break
    # chunks without words stay without a sparse vector: this is a legal channel gap
    if seen - made:
        print(f"[lex] chunks without words (not written to the lexical channel): {seen - made}", flush=True)
    stale, offset = [], None
    while True:
        body = {"limit": 256, "with_payload": False}
        if offset:
            body["offset"] = offset
        res = qdrant(f"/collections/{LEX_COLLECTION}/points/scroll", "POST", body).get("result", {})
        for p in res.get("points", []):
            if p["id"] not in known:
                stale.append(p["id"])
        offset = res.get("next_page_offset")
        if not offset:
            break
    for start in range(0, len(stale), 256):
        qdrant(f"/collections/{LEX_COLLECTION}/points/delete",
               "POST", {"points": stale[start:start + 256]})
    print(f"[lex] rebuilt {made} points, removed {len(stale)} orphans", flush=True)


def lex_reconcile():
    """Channel reconciliation by the invariant `code_lex ⊆ code`.

    Counter equality is the wrong criterion: a chunk without words has no sparse vector,
    so the lexical channel is legally smaller than the dense one, and equality would catch
    a perpetual "divergence". We compute the `dense - lex` gap and raise the alarm only
    if it grew relative to the reference taken right after a full rebuild (meaning the
    dense channel moved ahead — writes to the sparse channel were lost), or if the
    lexical channel became larger than the dense one (orphans without a pair appeared in it).

    Scrolling both channels every cycle is more expensive for the 0.4 CPU limit than two
    counter queries: divergence is a rare event, and the normal path writes both channels at once.
    """
    global _lex_baseline
    if not ensure_lex_collection():
        return
    dense = collection_points_count(COLLECTION)
    lex = collection_points_count(LEX_COLLECTION)
    if dense is None or lex is None:
        return
    if _lex_baseline is not None:
        gap = dense - lex
        base = _lex_baseline[0] - _lex_baseline[1]
        if 0 <= gap <= base:
            return
        why = "orphans in the lexical channel" if gap < 0 else f"lag of {gap - base} points"
    else:
        why = "first reconciliation"
    print(f"[lex] dense={dense}, lex={lex} ({why}) — reconciling the lexical channel", flush=True)
    lex_rebuild()
    _lex_baseline = (collection_points_count(COLLECTION), collection_points_count(LEX_COLLECTION))


def delete_ids(ids: list[str]):
    for start in range(0, len(ids), 256):
        batch = ids[start:start + 256]
        STORE.delete_ids(COLLECTION, batch)
        # the same ids in the lexical channel: otherwise dead points remain in the sparse collection
        lex_delete_ids(batch)
