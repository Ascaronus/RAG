"""Every Qdrant interaction of the indexer: collection setup, writes, the
lexical-channel management and the channel reconciliation.

Error contract: the shared client (``rag.qdrant``) raises ``QdrantError`` —
a ``RuntimeError`` subclass whose ``str()`` is ``"<METHOD> <path>: HTTP <code>:
<detail>"`` — so the ``"HTTP 404" in str(e)`` checks below keep working;
connection problems propagate as ``urllib.error.URLError``.

The lexical channel is strictly additive to `code`: on any sparse-channel
trouble it is disabled and indexing proceeds as before; the dense channel is
the source of truth and its failure stops writing the file.

Per-tenant isolation (epic TB-64, ADR-0001, ``RAG_TENANT_ISOLATION``): every
knowledge base (``kb``) gets its own dense/lex collection pair. With the flag
on, the write path (:func:`upsert_points`) routes each point to the pair of
its ``payload["kb"]`` (points are grouped by kb for batching), deletions and
reconciliation take the kb that owns the points, and the startup guarantee
(:func:`ensure_tenant_collections`) creates every planned pair. With the flag
off -- the default -- every helper keeps the historical single-pair behaviour
(``COLLECTION`` / ``LEX_COLLECTION``) byte-for-byte; the legacy ``code``
collection is NOT migrated automatically (a full re-index is required, the
documented behaviour of the phase).

Multi-model write (plan item 34, ``RAG_EMBED_MODELS``): every chunk is written
into EVERY planned collection. :func:`upsert_points` takes the target dense
collection per call and the lexical mirror is shared by all entries, so each
call mirrors the batch once (idempotent: the same ids and sparse vectors).
:func:`delete_ids` fans out over all planned collections -- chunk ids are
content-addressed and model-independent, so a stale id is stale everywhere and
deleting an id a collection never held is a no-op. The two features are
mutually exclusive: the indexer fails fast at startup on a multi-entry plan
with tenant isolation on, so ``upsert_points`` ignores its ``collection``
argument in tenant mode.
"""
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

from rag import lexical
from rag.indexer import claims, models as embed_models, settings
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


# --- tenant routing (epic TB-64, ADR-0001) ----------------------------------------
# The flag lives in rag.config and is read at CALL time (module attribute), so
# a flip is honoured live and the feature-off default never imports rag.tenant.
# rag.tenant is the contract module of the phase: planned_kbs(),
# tenant_collection(kb), tenant_lex_collection(kb).


def tenant_enabled() -> bool:
    """``RAG_TENANT_ISOLATION`` read live via the ``rag.config`` attribute."""
    from rag import config
    return bool(getattr(config, "TENANT_ISOLATION", False))


def dense_collection_for(kb: str | None = None) -> str:
    """The dense collection the points of this kb belong to.

    Feature off: the configured ``COLLECTION`` (byte-for-byte the old path).
    Feature on: ``tenant.tenant_collection(kb)``; a missing/empty kb falls
    back to the hashed name of the empty string -- callers must pass the real
    kb, this only keeps the function total.
    """
    if not tenant_enabled():
        return COLLECTION
    from rag import tenant
    return tenant.tenant_collection(kb or "")


def lex_collection_for(kb: str | None = None) -> str:
    """The lexical mirror collection for this kb (same rule as above)."""
    if not tenant_enabled():
        return LEX_COLLECTION
    from rag import tenant
    return tenant.tenant_lex_collection(kb or "")


def planned_tenant_pairs() -> list[tuple[str, str, str]]:
    """``(kb, dense, lex)`` for every planned kb; empty when the feature is off.

    The plan input is ``tenant.planned_kbs()`` (KB_MAP values plus the
    default kb, sorted and deduplicated) -- the same "plan the collections at
    startup" pattern the multi-model plan uses.
    """
    if not tenant_enabled():
        return []
    from rag import tenant
    return [(kb, tenant.tenant_collection(kb), tenant.tenant_lex_collection(kb))
            for kb in tenant.planned_kbs()]


# --- per-tenant point cap (epic TB-64, item 4, RAG_TENANT_MAX_POINTS) ----------------
# The cap guards one tenant's dense collection from growing without bound.
# It is honored only with tenant isolation on: with the flag off (or the cap
# unset) the guard is a no-op -- no count call, no state, the historical
# write path byte-for-byte. Current and history points are covered by the
# same hook: every write funnels through upsert_points.

def _tenant_point_count(kb: str) -> int | None:
    """The dense collection point count for the kb; None when unreadable.

    A failed count must not block the write (the cap is a guard, not an
    accounting system) and is never cached -- the next batch retries it.
    """
    try:
        res = STORE.count(dense_collection_for(kb))
        return int((res.get("result") or {}).get("count", 0))
    except Exception:
        return None


def tenant_write_allowed(kb: str) -> bool:
    """Whether the tenant of this kb may still receive points.

    Feature off (isolation off or cap unset): True, without any count call.
    Feature on: the tenant collection count (Qdrant count, cached per kb for
    ``quotas.TENANT_COUNT_CACHE_TTL`` seconds); at the cap the batch is
    skipped with a stdout line and the other kbs proceed.
    """
    from rag import config, quotas
    if not tenant_enabled():
        return True
    cap = int(getattr(config, "TENANT_MAX_POINTS", 0) or 0)
    if cap <= 0:
        return True
    count = quotas.tenant_count_cached(kb, lambda: _tenant_point_count(kb))
    if count is None:
        return True
    if quotas.tenant_capacity_reached(kb, count):
        print(f"[quota] tenant {kb} at cap {cap}, batch skipped", flush=True)
        return False
    return True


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
        # external-source update time (updated_from/updated_to filters) and the
        # title text index (the title filter, the path_prefix match-text pattern)
        ("updated_ts", "integer"), ("title", "text"),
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
                   "token_count", "kb", "branch", "commit_ts", "is_history", "updated_ts")
LEX_FILTER_FIELDS = (
    ("kind", "keyword"), ("source", "keyword"), ("repo", "keyword"),
    ("commit", "keyword"), ("space", "keyword"), ("path", "keyword"),
    ("url", "keyword"),
    ("kb", "keyword"),
    # history indexing (TB-63): the lexical channel mirrors the history labels
    ("branch", "keyword"), ("commit_ts", "integer"), ("is_history", "bool"),
    ("token_count", "integer"),
    # the external-source update window and the title filter of services/filters.py
    ("updated_ts", "integer"), ("title", "text"),
)

# Per-collection lexical state (tenant mode plans one mirror per kb): the
# state machine is keyed by the collection name. ``_lex_state`` keeps the
# historical view of the DEFAULT collection's state (existing readers/tests
# consult it); ``_lex_baselines`` holds the reconciliation baseline per pair
# (post-rebuild counts + vocabulary version + settings fingerprint + identity
# sample) -- the in-memory half of the persisted baseline described in the
# "persisted reconciliation baselines" block below.
_lex_states: dict[str, str] = {}  # collection name -> unknown | ok | off
_lex_state = "unknown"  # unknown -> ok | off (the default LEX_COLLECTION view)
_lex_baselines: dict[tuple[str, str], dict] = {}


def _set_lex_state(name: str, state: str):
    global _lex_state
    _lex_states[name] = state
    if name == LEX_COLLECTION:
        _lex_state = state


def _get_lex_state(name: str) -> str:
    if name in _lex_states:
        return _lex_states[name]
    return _lex_state if name == LEX_COLLECTION else "unknown"


def lex_collection_config_ok(name: str | None = None) -> bool:
    """The sparse vector's name in the existing collection must match ours."""
    name = name or LEX_COLLECTION
    try:
        sparse = lexical.lex_sparse_params(qdrant(f"/collections/{name}"))
    except Exception:
        return True  # we do not read this build's config shape — do not disable the channel just in case
    if not sparse:
        print(f"[lex] no sparse vector in {name} — channel disabled", flush=True)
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


def ensure_lex_collection(name: str | None = None) -> bool:
    """Creates the sparse collection (only if it does not exist) and prepares the payload indexes.

    ``name`` defaults to the configured ``LEX_COLLECTION`` -- the historical
    single mirror; tenant mode passes the mirror of a planned kb.
    """
    name = name or LEX_COLLECTION
    if not LEX_BACKEND_ENABLED:
        # sqlite backend: the store serves the lexical channel itself (FTS5
        # over the dense collection's texts), there is no separate sparse
        # collection to manage - every lex call downstream is a no-op.
        _set_lex_state(name, "off")
        return False
    if not LEX_ENABLED:
        _set_lex_state(name, "off")
        return False
    if _get_lex_state(name) == "ok":
        return True
    try:
        qdrant(f"/collections/{name}")
    except RuntimeError as e:
        if "HTTP 404" not in str(e):
            print(f"[lex] {name} unreadable: {e} — channel disabled", flush=True)
            _set_lex_state(name, "off")
            return False
        try:
            qdrant(f"/collections/{name}", "PUT", lexical.lex_collection_body())
            print(f"[lex] created sparse collection {name} "
                  f"(modifier={lexical.LEX_MODIFIER})", flush=True)
        except RuntimeError as ce:
            print(f"[lex] failed to create {name}: {ce} — channel disabled", flush=True)
            _set_lex_state(name, "off")
            return False
    if not lex_collection_config_ok(name):
        _set_lex_state(name, "off")
        return False
    for field, ftype in LEX_FILTER_FIELDS:
        try:
            qdrant(f"/collections/{name}/index", "PUT",
                   {"field_name": field, "field_type": ftype})
        except RuntimeError as e:
            # without the index the filter still works, just slower
            print(f"[lex] payload index {field}: {e}", flush=True)
    _set_lex_state(name, "ok")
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
        # path/title feed the identifier boost of the lexical channel (TB-71):
        # a card whose path IS the identifier gets that term on every chunk
        vec = lexical.doc_vector(pl.get("text", ""),
                                 pl.get("path", ""), pl.get("title", ""))
        if not vec:
            continue
        mirror.append({
            "id": p["id"],
            "vector": {lexical.LEX_VECTOR: vec},
            "payload": {k: pl[k] for k in LEX_MIRROR_KEYS if k in pl},
        })
    return mirror


def lex_upsert(points: list[dict], name: str | None = None):
    """Mirror points into one sparse collection (default: LEX_COLLECTION)."""
    name = name or LEX_COLLECTION
    if not ensure_lex_collection(name):
        return
    mirror = lex_mirror_points(points)
    if mirror:
        qdrant(f"/collections/{name}/points", "PUT", {"points": mirror})


def upsert_points(points: list[dict], collection: str | None = None):
    """The dense channel is the source of truth: its failure stops writing the file.

    ``collection`` selects the dense collection for the multi-model write
    (plan item 34): ``rag.indexer.indexing`` calls once per planned entry with
    that entry's collection; ``None`` keeps the configured ``COLLECTION`` (the
    historical single-model path, byte-for-byte). The lexical mirror is shared
    by every entry, so each call mirrors the batch once -- with N entries that
    is N idempotent writes of the same sparse points into the one mirror.

    A lexical-channel failure is not counted: without it search remains fully working,
    just without the second channel, and it will be rebuilt during reconciliation.

    Tenant isolation (ADR-0001): with the flag on the points are grouped by
    ``payload["kb"]`` and every group goes to its tenant pair (dense + lex);
    the ``collection`` argument is IGNORED in that mode -- a multi-entry plan
    with tenant isolation on is refused at startup, so the combination never
    reaches this function. With the flag off the whole batch goes to
    ``collection or COLLECTION``.

    Per-tenant point cap (TB-64 item 4): with the flag on and
    ``RAG_TENANT_MAX_POINTS`` set, a kb group whose tenant collection already
    holds cap points is skipped (one stdout line, the other kbs proceed) --
    see :func:`tenant_write_allowed`. With the flag off the hook is a no-op.
    """
    if not tenant_enabled():
        STORE.upsert_points(collection or COLLECTION, points)
        try:
            lex_upsert(points)
        except Exception as e:
            print(f"[lex] upsert skipped (dense channel intact): {str(e)[:200]}", flush=True)
        return
    groups: dict[str, list[dict]] = {}
    for p in points:
        kb = (p.get("payload") or {}).get("kb") or ""
        groups.setdefault(kb, []).append(p)
    for kb, batch in groups.items():
        if not tenant_write_allowed(kb):
            continue
        STORE.upsert_points(dense_collection_for(kb), batch)
        try:
            lex_upsert(batch, lex_collection_for(kb))
        except Exception as e:
            print(f"[lex] upsert skipped (dense channel intact): {str(e)[:200]}", flush=True)


def lex_delete_ids(ids: list[str], name: str | None = None):
    """Delete ids from one sparse collection (default: LEX_COLLECTION)."""
    name = name or LEX_COLLECTION
    if _get_lex_state(name) != "ok" or not ids:
        return
    for start in range(0, len(ids), 256):
        try:
            qdrant(f"/collections/{name}/points/delete",
                   "POST", {"points": ids[start:start + 256]})
        except Exception as e:
            print(f"[lex] delete skipped: {str(e)[:200]}", flush=True)


def collection_points_count(name: str) -> int | None:
    try:
        return int(STORE.collection_info(name)["result"].get("points_count", 0))
    except Exception:
        return None


def lex_rebuild(dense: str | None = None, lex: str | None = None):
    """Rebuilds the lexical channel from the dense one: text is in the payload, embeddings are not needed.

    It also cleans up orphans — sparse-channel points that have no pair in the dense one.
    The operation is additive to the dense collection: it reads it and never writes to it.
    ``dense``/``lex`` default to the configured pair; tenant mode passes one pair.
    """
    dense = dense or COLLECTION
    lex = lex or LEX_COLLECTION
    made, seen, offset = 0, 0, None
    known: set[str] = set()
    while True:
        body: dict = {"limit": 64, "with_payload": True}
        if offset:
            body["offset"] = offset
        res = qdrant(f"/collections/{dense}/points/scroll", "POST", body).get("result", {})
        page = res.get("points", [])
        seen += len(page)
        known.update(p["id"] for p in page)
        mirror = lex_mirror_points(page)
        if mirror:
            qdrant(f"/collections/{lex}/points", "PUT", {"points": mirror})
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
        res = qdrant(f"/collections/{lex}/points/scroll", "POST", body).get("result", {})
        for p in res.get("points", []):
            if p["id"] not in known:
                stale.append(p["id"])
        offset = res.get("next_page_offset")
        if not offset:
            break
    for start in range(0, len(stale), 256):
        qdrant(f"/collections/{lex}/points/delete",
               "POST", {"points": stale[start:start + 256]})
    print(f"[lex] rebuilt {made} points, removed {len(stale)} orphans", flush=True)


# --- persisted reconciliation baselines (RAG-7) ---------------------------------------
#
# The reconciliation baseline used to live in process memory only
# (``_lex_baselines``), so every indexer restart lost it and the first
# reconciliation of every pair fell into the "first reconciliation" branch:
# a FULL rebuild of an unchanged lexical channel (complete dense scroll +
# sparse rewrite, no embeddings). With many tenants and large collections
# that is minutes of CPU per restart -- for an index nobody changed.
#
# The baseline is now persisted per pair: ``REPOS_DIR/lex_baselines/<key>.json``
# -- one small JSON file per pair, written atomically (tmp + replace, the
# state.json / claims.py pattern; the flat percent-encoded key directory
# follows claims.py, and per-pair files keep replicas that rebuild DIFFERENT
# pairs from dropping each other's records). A restarted process reloads the
# record and trusts it only when all of the following hold:
#
#   - the file parses and carries the expected shape -- a missing or corrupt
#     file means "no baseline" and the safe path (rebuild); a broken file
#     never breaks the cycle;
#   - the lexical vocabulary version matches (``lexical.LEX_VOCAB_VERSION``:
#     bump it when tokenization/vocabulary rules change);
#   - the indexing-settings fingerprint matches
#     (``_lex_settings_fingerprint``: everything that shapes the sparse
#     vectors written to the collection, e.g. ``RAG_LEX_PATH_ID_BOOST``);
#   - the identity sample matches: the leading ids of the lex collection are
#     re-read (one payload-less scroll) and compared, so a replaced or
#     restored collection is caught even when the point count is the same.
#     An unreadable sample (None) skips this check instead of blocking the
#     cycle -- the counts and the gap invariant still run.
#
# A trusted record still goes through the historical gap invariant below:
# point-count equality alone is never trusted and the reconciliation is never
# skipped.
#
# Distributed mode (``RAG_DISTRIBUTED``): a pair's rebuild is serialized by a
# claim (``claims.try_claim``, key ``lex:<dense>``, the regular
# ``CLAIM_TTL_SEC``). A replica that cannot claim skips the rebuild for this
# cycle; the claim holder rebuilds and persists, and the others confirm the
# persisted record on their next cycle. After claiming, the record is read
# once more (double-check): if the holder finished in the meantime, the
# rebuild is skipped. A crashed holder's claim expires via TTL and another
# replica takes over. Single-worker mode does not claim (one process owns the
# volume): the rule is deterministic -- only distributed deployments
# serialize rebuilds, the single-process path stays file-cheap.
#
# The sqlite backend and ``RAG_LEX_ENABLED=0`` never reach this machinery:
# ``ensure_lex_collection`` returns False first, every lex call stays a no-op
# and no baseline is read or written -- byte-for-byte the historical
# behaviour.

LEX_BASELINES_DIRNAME = "lex_baselines"
# How many leading ids of the lex collection the identity sample keeps.
LEX_ID_SAMPLE_SIZE = 32


def _lex_baselines_dir() -> Path:
    """The persisted-baselines directory; ``REPOS_DIR`` is resolved at call
    time so tests can point it at a temporary location."""
    return settings.REPOS_DIR / LEX_BASELINES_DIRNAME


def _lex_baseline_path(dense: str, lex: str) -> Path:
    """Flat, filesystem-safe path of one pair's baseline file (claims.py pattern)."""
    return _lex_baselines_dir() / f"{quote(f'{dense}|{lex}', safe='')}.json"


def _lex_settings_fingerprint() -> str:
    """Stable fingerprint of everything that shapes the indexed sparse vectors.

    Every value that changes what ``lex_mirror_points`` writes must be listed
    here: a change invalidates the persisted baselines and rebuilds the
    channel on the next reconciliation. The environment-driven settings (the
    ``RAG_LEX_PATH_ID_BOOST`` family) are the primary members; the lexical
    constants are a safety net so editing one of them -- even without bumping
    ``LEX_VOCAB_VERSION`` -- is honoured. Rule changes that live in code
    structure (the bigram scheme, the tokenizer pipeline) are covered by the
    manual ``LEX_VOCAB_VERSION`` bump.
    """
    payload = {
        "path_id_boost": lexical.LEX_PATH_ID_BOOST,
        "vector_name": lexical.LEX_VECTOR,
        "modifier": lexical.LEX_MODIFIER,
        "term_id_mod": lexical.TERM_ID_MOD,
        "k1": lexical.K1,
        "b": lexical.B,
        "ref_len": lexical.REF_LEN,
        "token_re": lexical.TOKEN_RE.pattern,
        "id_token_re": lexical.ID_TOKEN_RE.pattern,
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def _load_lex_baseline(dense: str, lex: str) -> dict | None:
    """The persisted record of one pair; None when missing/corrupt/unreadable.

    A broken file must never break the cycle: it degrades to "no baseline",
    the safe path (rebuild). The shape is validated leniently -- a missing or
    wrong-typed required field counts as corruption.
    """
    try:
        data = json.loads(_lex_baseline_path(dense, lex).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    try:
        record = {
            "dense_n": int(data["dense_n"]),
            "lex_n": int(data["lex_n"]),
            "vocab": data["vocab"],
            "fingerprint": data["fingerprint"],
            "sample": data.get("sample"),
            "ts": data.get("ts"),
        }
    except (KeyError, TypeError, ValueError):
        return None
    if record["sample"] is not None and not isinstance(record["sample"], list):
        return None
    return record


def _save_lex_baseline(dense: str, lex: str, record: dict):
    """Atomically persist one pair's record (tmp + replace, the state.json
    pattern). An IO failure is logged and the cycle continues on memory only:
    the next reconciliation simply rebuilds again (the safe path)."""
    payload = dict(record)
    payload["dense"] = dense
    payload["lex"] = lex
    payload["ts"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        path = _lex_baseline_path(dense, lex)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(path)
    except Exception as e:
        print(f"[lex] baseline persist failed (memory only): {str(e)[:200]}", flush=True)


def _lex_identity_sample(lex: str) -> list[str] | None:
    """The leading point ids of the lex collection -- a cheap identity probe.

    One small payload-less scroll per verification (not per cycle): the
    sample catches a replaced or restored collection that the point counts
    alone cannot tell apart. None when the collection is unreadable -- the
    check is then skipped rather than blocking the cycle.
    """
    try:
        res = qdrant(f"/collections/{lex}/points/scroll", "POST",
                     {"limit": LEX_ID_SAMPLE_SIZE, "with_payload": False})
        points = (res.get("result") or {}).get("points", [])
    except Exception:
        return None
    return [str(p["id"]) for p in points if isinstance(p, dict) and "id" in p]


def _samples_match(stored: list | None, current: list[str]) -> bool:
    """Identity comparison, order-insensitive (the scroll order is no
    contract). A record without a sample (the capture failed at persist time)
    is unverifiable and never blocks -- the counts and the gap invariant
    still run."""
    if stored is None:
        return True
    return sorted(stored) == sorted(current)


def _verified_baseline(dense: str, lex: str) -> tuple[dict | None, str]:
    """The baseline this process may trust for the pair, plus the reason it
    cannot when there is none (for the reconciliation log line).

    Memory first: a record cached in this process was verified when it was
    loaded or written, and process settings do not change at runtime -- no
    re-probe. On a miss the persisted record is loaded (a fresh read every
    time: another replica may have persisted while this one waited on a
    claim) and validated: vocabulary version, settings fingerprint, identity
    sample. A record failing any check -- or a missing/corrupt file -- yields
    None and the reason.
    """
    record = _lex_baselines.get((dense, lex))
    if record is not None:
        return record, ""
    record = _load_lex_baseline(dense, lex)
    if record is None:
        return None, "first reconciliation"
    if record["vocab"] != lexical.LEX_VOCAB_VERSION:
        return None, (f"lexical rules changed (v{record['vocab']} -> "
                      f"v{lexical.LEX_VOCAB_VERSION})")
    if record["fingerprint"] != _lex_settings_fingerprint():
        return None, "index settings changed"
    sample = _lex_identity_sample(lex)
    if sample is not None and not _samples_match(record["sample"], sample):
        return None, "collection identity changed"
    _lex_baselines[(dense, lex)] = record
    return record, ""


def _claim_lex_rebuild(dense: str) -> bool:
    """Serialize one pair's rebuild across replicas (distributed mode only).

    Single-worker mode: always True -- one process owns the volume and a
    claim would only add file IO. Distributed mode: a claim file per pair
    (key ``lex:<dense>``, the regular ``CLAIM_TTL_SEC``); False when another
    replica holds a fresh claim -- this cycle skips the rebuild and the next
    one confirms the holder's persisted baseline. A crashed holder's claim
    expires via TTL and another replica takes over. Never raises (the
    claims.py contract): a claim IO failure skips the rebuild, the safe path.
    """
    if not settings.DISTRIBUTED_ENABLED:
        return True
    return claims.try_claim(f"lex:{dense}", settings.WORKER_ID,
                            settings.CLAIM_TTL_SEC)


def _release_lex_claim(dense: str):
    """Drop the rebuild claim after the rebuild (no-op in single-worker
    mode). A missed release expires via TTL -- it never blocks a pair."""
    if settings.DISTRIBUTED_ENABLED:
        claims.release(f"lex:{dense}", settings.WORKER_ID)


def _lex_rebuild_done_elsewhere(dense: str, lex: str,
                                dense_n: int, lex_n: int) -> bool:
    """Post-claim double-check (distributed mode): the claim holder may have
    rebuilt and persisted while this replica queued for the claim. One fresh
    read: a compatible record whose gap invariant holds on the current counts
    means the rebuild is not needed after all."""
    record = _load_lex_baseline(dense, lex)
    if record is None:
        return False
    if record["vocab"] != lexical.LEX_VOCAB_VERSION:
        return False
    if record["fingerprint"] != _lex_settings_fingerprint():
        return False
    gap = dense_n - lex_n
    return 0 <= gap <= record["dense_n"] - record["lex_n"]


def _record_lex_baseline(dense: str, lex: str):
    """Persist and cache the post-rebuild baseline of the pair.

    The counts are re-read after the rebuild (the rebuild is a stream; the
    collections may have moved since the decision) and the identity sample is
    captured from the freshly rebuilt lex collection. When a count is
    unreadable there is no meaningful record: it is skipped -- memory stays
    empty and the next reconciliation rebuilds again (the safe path).
    """
    dense_n = collection_points_count(dense)
    lex_n = collection_points_count(lex)
    if dense_n is None or lex_n is None:
        print("[lex] baseline not recorded (counts unreadable after rebuild)",
              flush=True)
        return
    record = {
        "dense_n": dense_n,
        "lex_n": lex_n,
        "vocab": lexical.LEX_VOCAB_VERSION,
        "fingerprint": _lex_settings_fingerprint(),
        "sample": _lex_identity_sample(lex),
    }
    _lex_baselines[(dense, lex)] = record
    _save_lex_baseline(dense, lex, record)


def _lex_reconcile_pair(dense: str, lex: str):
    """The historical reconciliation logic for ONE (dense, lex) pair.

    Counter equality is the wrong criterion: a chunk without words has no sparse vector,
    so the lexical channel is legally smaller than the dense one, and equality would catch
    a perpetual "divergence". We compute the `dense - lex` gap and raise the alarm only
    if it grew relative to the reference taken right after a full rebuild (meaning the
    dense channel moved ahead — writes to the sparse channel were lost), or if the
    lexical channel became larger than the dense one (orphans without a pair appeared in it).

    Scrolling both channels every cycle is more expensive for the 0.4 CPU limit than two
    counter queries: divergence is a rare event, and the normal path writes both channels at once.
    The reference is kept per pair: with tenant isolation the invariant
    (lex subset of dense) holds for every pair separately.

    The reference is persisted per pair (``lex_baselines/`` under ``REPOS_DIR``),
    so a restart confirms it instead of falling into the "first reconciliation"
    rebuild -- see the "persisted reconciliation baselines" block above for
    the full validation chain (vocabulary version, settings fingerprint,
    identity sample) and the distributed claim rule.
    """
    if not ensure_lex_collection(lex):
        return
    dense_n = collection_points_count(dense)
    lex_n = collection_points_count(lex)
    if dense_n is None or lex_n is None:
        return
    record, why = _verified_baseline(dense, lex)
    if record is not None:
        gap = dense_n - lex_n
        base = record["dense_n"] - record["lex_n"]
        if 0 <= gap <= base:
            return
        why = "orphans in the lexical channel" if gap < 0 else f"lag of {gap - base} points"
    print(f"[lex] dense={dense_n}, lex={lex_n} ({why}) — reconciling the lexical channel", flush=True)
    if not _claim_lex_rebuild(dense):
        print(f"[lex] {dense}: rebuild claim held by another worker — skipped this cycle",
              flush=True)
        return
    try:
        if settings.DISTRIBUTED_ENABLED and _lex_rebuild_done_elsewhere(dense, lex, dense_n, lex_n):
            return
        lex_rebuild(dense, lex)
        # persist BEFORE the claim is released: a replica that takes over the
        # claim only after this one let it go must find the fresh record on
        # its double-check instead of rebuilding a second time
        _record_lex_baseline(dense, lex)
    finally:
        _release_lex_claim(dense)


def lex_reconcile():
    """Channel reconciliation by the invariant `lex subset of dense`, per pair.

    Feature off: exactly the historical single pair (``COLLECTION`` /
    ``LEX_COLLECTION``). Feature on (ADR-0001): every planned tenant pair is
    reconciled separately -- one pair's divergence never masks another's.
    """
    if not tenant_enabled():
        _lex_reconcile_pair(COLLECTION, LEX_COLLECTION)
        return
    for _kb, dense, lex in planned_tenant_pairs():
        _lex_reconcile_pair(dense, lex)


def delete_ids(ids: list[str], kb: str | None = None):
    """Delete ids from the dense collections and their lexical mirrors.

    ``kb`` routes the tenant pair (ADR-0001) and is only consulted when the
    feature is on. With it off the ids go to EVERY collection the model plan
    (:func:`rag.indexer.models.active_models`, read live) schedules: chunk ids
    are content-addressed and model-independent, so a content change stale-ids
    the same point in all model collections at once, and deleting an id a
    collection never held is a no-op (the history points live only in the
    default collection). The lexical mirror is shared by all entries, so
    ``lex_delete_ids`` runs once per batch, not once per collection. With the
    single default entry this is exactly the historical
    ``COLLECTION``/``LEX_COLLECTION`` path, byte-for-byte.

    Tenant-mode callers MUST pass the kb that owns the points (the write path
    stamped it); a missing kb falls back to the hashed name of the empty
    string and is a bug, not a mode.
    """
    if tenant_enabled():
        dense_collections = [dense_collection_for(kb)]
        lex = lex_collection_for(kb)
    else:
        dense_collections = [e["collection"] for e in embed_models.active_models()]
        lex = LEX_COLLECTION
    for start in range(0, len(ids), 256):
        batch = ids[start:start + 256]
        for name in dense_collections:
            STORE.delete_ids(name, batch)
        # the same ids in the lexical channel: otherwise dead points remain in the sparse collection
        lex_delete_ids(batch, lex)


def ensure_tenant_collections() -> list[tuple[str, str, str]]:
    """Startup guarantee (ADR-0001): every planned kb gets its pair.

    For each kb of ``tenant.planned_kbs()`` the dense collection is ensured
    through the existing ``ensure_collection`` (same dimension as the default)
    and the lexical mirror through ``ensure_lex_collection``. The kb ->
    collections map is printed in the style of the multi-model plan
    (``rag.indexer.models``). Feature off: no-op, empty list.

    The legacy single collection is NOT migrated here: with the feature on the
    indexer simply stops writing to it (documented behaviour -- a full
    re-index is required to populate the tenant pairs).
    """
    pairs = planned_tenant_pairs()
    if not pairs:
        return []
    plan = ", ".join(f"{kb}->{dense}+{lex}" for kb, dense, lex in pairs)
    print(f"[tenant] planned collections: [{plan}]", flush=True)
    for _kb, dense, lex in pairs:
        ensure_collection(dense)
        ensure_lex_collection(lex)
    return pairs
