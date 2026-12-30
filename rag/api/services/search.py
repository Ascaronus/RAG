"""The search pipeline: dense + lexical channels, RRF, path bonus, rerank, budget.

Stage order (each stage is optional and degrades softly):

1. dense channel — cosine over MiniLM in the ``code`` collection, fetched with
   a margin (``SEARCH_FETCH_MULT``/``SEARCH_FETCH_MIN``) because the Top-K
   collapses into one-chunk-per-document dedup;
2. lexical channel — BM25 over ``code_lex`` (see ``services.lexical_channel``),
   only when the request (or the default mode) asks for hybrid AND the
   collection is available;
3. RRF merge — the channels' score scales are incomparable (cosine 0..1 vs
   BM25), so ranks are summed with per-channel constants and a lexical weight;
3b. path/title bonus (``RAG_PATH_BONUS``, off by default) — cap-limited
   multiplier for files whose path matches the query terms;
3c. text hydration — ``code_lex`` stores no texts, lexical-only finds get
   their fragments backfilled with one batched points/get;
3d. link-graph bonus (plan item 41, TB-58, on by default) - a hit whose file
   is linked (directly or through one intermediate file) by another hit of
   the same repo gets ``GRAPH_BONUS`` added to its score (``graph.json`` on
   the repos volume, built by the indexer during indexing); applied before
   the reranker so it sees the final scores, and soft: a missing, corrupted
   or unreadable graph leaves the results exactly as they were;
3e. stage-2 reranker (TB-50, off by default) - cross-encoder re-order of the
   top-N; a model failure keeps the stage-1 order and is reported, never
   breaks the search;
4. junk-path filter + context budget in real BPE tokens (``services.budget``).

Journaling (TB-55): every call produces one ``search`` event (including
zero-result and error cases) and one ``embed_search`` event per embedding
call (the historical single MiniLM call, or one per planned model when the
request selects models via ``model``/``models``, plan item 34); errors
additionally produce an ``error`` event. The journal stores a scrubbed,
truncated query PREVIEW and never the full text, keys or tokens.
The ``request_id`` ties the response, the events and the server log together.
TB-62 phase 3: search and error events also carry the ``principal`` key NAME
(secret-free), so a ``request_id`` can be traced back to the API key.
"""
import copy
import json
import os
import threading
import time
import uuid
from collections import OrderedDict

from fastapi import HTTPException

from rag import config, control, events, lexical, tenant
from rag.acl import ScopeError
from rag.api import deps, settings
from rag.api.services import budget as budget_svc
from rag.api.services import filters as filters_svc
from rag.api.services import lexical_channel, rerank as rerank_svc
from rag.api.services.results import build_hit, hydrate_texts
from rag.graph import graph_bonus
from rag.indexer import graph_store
from rag.indexer.models import EmbedModelsError, active_models
from rag.query_expansion import expand_query, expansions_configured, expansion_enabled
from rag.qdrant import QdrantError
from rag.retrieval import config as retrieval_config
from rag.retrieval import orchestrator as retrieval_orchestrator
from rag.retrieval.contract import (
    RETRIEVAL_CONTRACT_VERSION,
    RetrievalConfigError,
    RetrievalRequest,
)


def _ms(started: float) -> float:
    return round((time.monotonic() - started) * 1000, 1)


# ---------------- query cache ----------------
#
# Identical searches inside the TTL return the previous answer without
# re-embedding and re-querying Qdrant (RAG_SEARCH_CACHE_TTL seconds; 0 =
# disabled, the default). The cache is in-memory per API process: not shared
# between replicas, not persisted across restarts. Serving a result that is a
# few seconds stale right after a re-index is the accepted trade-off of an
# opt-in cache; the indexer refreshes the index every few minutes anyway.

_cache: "OrderedDict[tuple, tuple[float, dict]]" = OrderedDict()
_cache_lock = threading.Lock()


# ---------------- multi-model selection (plan item 34) ----------------
#
# ``RAG_EMBED_MODELS`` plans several embedding models, each with its own
# collection; a request may route the dense channel to one entry (``model``)
# or fan it out over several (``models``). Chunk ids are content-addressed
# from the text, so the same chunk lives in every planned collection and the
# dedup-by-id merge is natural (the tenant fan-out pattern). The lexical
# mirror is shared, so the lexical channel never changes.


def _requested_models(req) -> tuple[str, list[str]]:
    """The normalized ``(model, models)`` selection of a request.

    Returns the stripped single name ("" when absent) and the stripped,
    deduplicated (first occurrence wins, order kept) list of ``models``
    names (empty when absent). ``getattr`` keeps the SimpleNamespace request
    stand-ins of the unit tests (which predate the fields) working.
    """
    raw_model = getattr(req, "model", None)
    model = raw_model.strip() if isinstance(raw_model, str) else ""
    raw_models = getattr(req, "models", None)
    names: list[str] = []
    if isinstance(raw_models, list):
        for item in raw_models:
            if not isinstance(item, str):
                continue
            name = item.strip()
            if name and name not in names:
                names.append(name)
    return model, names


def _model_cache_tail(req) -> tuple | None:
    """The cache-key tail of the multi-model selection, or None (default path).

    The target collection set goes in for the same reason the tenant branch
    carries its collection pairs: a cached result must never be served for a
    different selection. Best-effort and never raises: a name the plan does
    not know (or a plan that fails to parse) contributes its raw value,
    which keeps distinct selections distinct; such a request is rejected
    with 400 by the validation inside ``_run_search`` anyway, and a failed
    request is never cached.
    """
    model, names = _requested_models(req)
    if not model and not names:
        return None
    try:
        by_name = {entry["name"]: entry for entry in active_models()}
    except Exception:
        by_name = {}
    selected = [model] if model else names
    return tuple(by_name.get(name, {}).get("collection", name) for name in selected)


def _requested_provider_names(req) -> list[str] | None:
    """The normalized ``providers`` selection of a request, or None (default).

    Same shape as :func:`_requested_models`: stripped, deduplicated (first
    occurrence wins, order kept). ``getattr`` keeps the SimpleNamespace
    request stand-ins of the unit tests working. An explicitly empty list is
    a 400 (omit the field for the default selection), a non-list is a 400.
    """
    raw = getattr(req, "providers", None)
    if raw is None:
        return None
    if not isinstance(raw, list):
        raise HTTPException(
            status_code=400, detail="providers must be a list of provider names")
    names: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            continue
        name = item.strip()
        if name and name not in names:
            names.append(name)
    if not names:
        raise HTTPException(
            status_code=400,
            detail="providers must not be empty; omit the field for the "
                   "default selection")
    return names


def _providers_cache_tail(req) -> tuple | None:
    """The cache-key tail of the retrieval-provider selection.

    None on the default path when the default routing stays local-only (the
    historical key shape, byte-for-byte). Otherwise the resolved selection
    goes in: a cached result must never be served for a different provider
    set — the cache is isolated by rights (the principal scope is already in
    the key) AND by providers. Best-effort and never raises, like
    :func:`_model_cache_tail`.
    """
    raw = getattr(req, "providers", None)
    if raw is None:
        try:
            plan = retrieval_config.active_retrieval_plan()
        except Exception:
            return None
        by_name = {entry.name: entry for entry in plan.providers}
        defaults = [by_name[name] for name in plan.defaults if name in by_name]
        if all(entry.kind == "local" for entry in defaults):
            return None
        return ("providers",) + tuple(sorted(plan.defaults))
    if not isinstance(raw, list):
        return ("providers", "invalid")
    return ("providers",) + tuple(sorted(
        item.strip() for item in raw if isinstance(item, str)))


def _model_selection(req) -> tuple[list[dict] | None, str]:
    """Validate the request's selection and resolve it to plan entries.

    Returns ``(entries, model_name)``: the resolved ``RAG_EMBED_MODELS``
    entries in fan-out order ("" single name when ``model`` was used), or
    ``(None, "")`` on the default path — the historical single-collection
    search, which never reads the plan. Raises ``HTTPException(400)`` for
    every invalid selection BEFORE any embedding happens:

    - both parameters set at once (mutually exclusive);
    - tenant isolation on (the selection has no tenant meaning in this
      release);
    - ``RAG_EMBED_PROVIDER=openai`` with a multi-entry plan (the openai
      backend serves one configured model);
    - a name the plan does not know (the message lists the known names).
    """
    model, names = _requested_models(req)
    if model and names:
        raise HTTPException(
            status_code=400,
            detail="model and models are mutually exclusive: set one")
    if not model and not names:
        return None, ""
    if config.TENANT_ISOLATION:
        raise HTTPException(
            status_code=400,
            detail="model selection is not available with tenant isolation "
                   "in this release")
    try:
        entries = active_models()
    except EmbedModelsError as e:
        raise HTTPException(
            status_code=400,
            detail=f"embedding model plan is invalid: {e}") from None
    if (os.environ.get("RAG_EMBED_PROVIDER", "fastembed").strip().lower() == "openai"
            and len(entries) > 1):
        raise HTTPException(
            status_code=400,
            detail="multi-model plan requires RAG_EMBED_PROVIDER=fastembed")
    by_name = {entry["name"]: entry for entry in entries}
    requested = [model] if model else names
    unknown = [name for name in requested if name not in by_name]
    if unknown:
        known = ", ".join(entry["name"] for entry in entries)
        raise HTTPException(
            status_code=400,
            detail=f"unknown embedding model: {', '.join(unknown)} "
                   f"(known: {known})")
    return [by_name[name] for name in requested], model


def _cache_key(req, principal=None) -> tuple:
    key = (
        req.query,
        req.top_k,
        req.max_tokens,
        json.dumps(req.filters or {}, sort_keys=True, ensure_ascii=False),
        req.hybrid,
        # TB-59 phase 1: the scope is per-principal -- a cached result must
        # never be served to a key with a different scope (a full-access key
        # caching "q" and a scoped key reading it back would be a leak). The
        # full scope signature goes in, not just the name: two principals
        # sharing a name with different scopes get different entries, and
        # identical name+scope means identical visibility anyway, so a name
        # collision can never leak across principals.
        principal.scope_signature() if principal is not None else "",
    )
    if config.TENANT_ISOLATION and principal is not None:
        # TB-64: the fan-out target set is derived from the principal's kb
        # scope. Include the collection pairs explicitly so a cached result
        # can never be served across a different collection set -- the cache
        # must not depend on the kb->collection naming rule staying stable.
        try:
            collections = tuple(tenant.principal_collections(principal))
        except Exception:
            # a kb-less principal under isolation raises here; the request
            # fails later anyway, the key must not be poisoned by the error
            collections = ()
        key = key + (collections,)
    # Multi-model selection (plan item 34): the target collection set of the
    # selection, same reason as the tenant pairs above. None on the default
    # path: the historical key shape, byte-for-byte.
    tail = _model_cache_tail(req)
    if tail is not None:
        key = key + (tail,)
    # Universal retrieval providers: the selection, same reason again.
    tail = _providers_cache_tail(req)
    if tail is not None:
        key = key + (tail,)
    return key


def cache_get(key: tuple, ttl: float):
    """The cached result or None; an expired entry is dropped."""
    if ttl <= 0:
        return None
    now = time.monotonic()
    with _cache_lock:
        entry = _cache.get(key)
        if entry is None:
            return None
        stored, result = entry
        if now - stored > ttl:
            _cache.pop(key, None)
            return None
        _cache.move_to_end(key)
        return copy.deepcopy(result)


def cache_put(key: tuple, result: dict, max_entries: int):
    if max_entries <= 0:
        return
    with _cache_lock:
        _cache[key] = (time.monotonic(), copy.deepcopy(result))
        _cache.move_to_end(key)
        while len(_cache) > max_entries:
            _cache.popitem(last=False)


def cache_clear():
    with _cache_lock:
        _cache.clear()


# ---------------- link graph cache (plan item 41) ----------------
#
# graph.json on the repos volume is written by the indexer and read here
# read-only. It is loaded lazily and cached in-process: the file changes only
# when an indexer cycle finishes, so it is re-read at most once per
# GRAPH_CACHE_TTL seconds and the mtime is checked between reloads. A missing
# or corrupted file is an empty graph - the bonus is simply zero. Like the
# query cache, this one is per API process: not shared between replicas, not
# persisted across restarts.

GRAPH_CACHE_TTL = 30.0
_graph_cache: dict = {"graph": None, "mtime": None, "at": 0.0}
_graph_cache_lock = threading.Lock()


def _reset_graph_cache():
    """Drop the cached graph (tests must not see a previous test's graph)."""
    with _graph_cache_lock:
        _graph_cache["graph"] = None
        _graph_cache["mtime"] = None
        _graph_cache["at"] = 0.0


def _load_graph_cached() -> dict:
    """graph.json as ``{repo: {path: [links]}}``, re-read at most once per TTL.

    Never raises: any I/O or parse failure is an empty graph, so a broken
    graph.json can never break the search.
    """
    now = time.monotonic()
    with _graph_cache_lock:
        cached = _graph_cache["graph"]
        if cached is not None and now - _graph_cache["at"] < GRAPH_CACHE_TTL:
            return cached
        try:
            mtime = graph_store.graph_path().stat().st_mtime
        except OSError:
            mtime = None
        if cached is not None and mtime is not None and _graph_cache["mtime"] == mtime:
            # unchanged file: keep the parsed graph, just refresh the TTL
            _graph_cache["at"] = now
            return cached
        try:
            graph = graph_store.load_graph()
        except Exception:
            graph = {}
        _graph_cache["graph"] = graph
        _graph_cache["mtime"] = mtime
        _graph_cache["at"] = now
        return graph


def _apply_graph_bonus(items: list[dict]) -> list[dict]:
    """graph_bonus per repo: only git hits with a matching repo participate.

    Returns a new list re-sorted by ``rrf``; hits without a linked partner
    keep their dicts. The bonus is additive per linked file pair (see
    ``rag.graph.graph_bonus``) and lands on BOTH ``score`` (displayed
    relevance) and ``rrf`` (the sort key), so a linked hit actually moves up
    the result order - the same pattern ``path_bonus`` uses on ``rrf``.
    """
    graph = _load_graph_cached()
    if not graph:
        return items
    by_repo: dict[str, list[dict]] = {}
    for it in items:
        if it.get("source") == "git" and it.get("repo"):
            by_repo.setdefault(it["repo"], []).append(it)
    if not by_repo:
        return items
    positions = {id(it): i for i, it in enumerate(items)}
    out = list(items)
    for repo, repo_hits in by_repo.items():
        if repo not in graph:
            continue
        boosted = graph_bonus(repo_hits, graph, repo, settings.GRAPH_BONUS)
        for orig, new in zip(repo_hits, boosted):
            i = positions.get(id(orig))
            if i is not None:
                delta = new.get("score", 0.0) - orig.get("score", 0.0)
                if delta:
                    new["rrf"] = orig.get("rrf", 0.0) + delta
                out[i] = new
    return sorted(out, key=lambda x: -x.get("rrf", 0.0))


def _journal_search(request_id: str, channel: str, req, duration_ms: float,
                    result: dict | None, ok: bool, error: str | None,
                    cached_hit: bool = False, principal=None):
    results = (result or {}).get("results") or []
    first = results[0] if results else {}
    events.append_event("api", {
        "type": "search",
        "request_id": request_id,
        "channel": channel,
        # TB-62 phase 3: the key NAME only (secret-free by design), so a
        # request_id can be traced back to the API key that made the call;
        # the secret itself is never journaled
        "principal": principal.name if principal is not None else None,
        "query_preview": events.preview(req.query),
        "filters": req.filters or {},
        "duration_ms": duration_ms,
        "results": len(results),
        "hybrid": bool((result or {}).get("hybrid")),
        "first_source": first.get("source"),
        "first_url": first.get("url"),
        # tokens actually delivered as context (token-economy stats, /metrics)
        "tokens": (result or {}).get("tokens"),
        "cached": cached_hit,
        "ok": ok,
        "error": error,
    })


def _journal_error(component: str, operation: str, message: str,
                   request_id: str | None = None, source: str | None = None,
                   principal=None):
    events.append_event("api", {
        "type": "error",
        "component": component,
        "operation": operation,
        "source": source,
        "message": str(message)[:300],
        "request_id": request_id,
        # TB-62 phase 3: the key NAME only (secret-free); None when the error
        # happens outside an authenticated search request
        "principal": principal.name if principal is not None else None,
    })


# ---------------- universal retrieval providers (multi-engine routing) -------
#
# One search contract, many engines: the built-in pipeline, a third-party RAG
# engine or several at once (see rag/retrieval/ and docs/RETRIEVAL.md). The
# default path never reaches this code: a local-only default plan and no
# explicit selection keep the historical pipeline byte-for-byte. The local
# channel of a multi-provider search runs the SAME pipeline in process (no
# HTTP to our own API), so its rights check, budget and ranking are the
# current ones; external channels go through the shared HTTP client under
# one shared deadline.

_RETRIEVAL_ORCH = retrieval_orchestrator.get_orchestrator()


def _local_pipeline(rreq: RetrievalRequest) -> dict:
    """The local channel of a multi-provider search: the historical
    pipeline in process, with the provider selection stripped so the inner
    call never re-enters the routing (``_force_local``)."""
    ctx = rreq.context or {}
    inner = _strip_providers(ctx.get("req"))
    return _run_search(inner, rreq.request_id, ctx.get("channel") or "api",
                       ctx.get("principal"), _force_local=True)


def _strip_providers(req):
    """A copy of the request without the provider selection (pydantic
    model_copy for API requests, a shallow copy for test stand-ins)."""
    if req is None:
        return None
    if hasattr(req, "model_copy"):
        return req.model_copy(update={"providers": None})
    clone = copy.copy(req)
    try:
        clone.providers = None
    except Exception:
        pass
    return clone


_RETRIEVAL_ORCH.set_local_search_fn(_local_pipeline)


def _run_search_multi(req, request_id: str, channel: str, principal,
                      req_names: list[str] | None) -> dict:
    """Multi-engine search: fan out over the selected providers under one
    deadline, merge by rank (RRF), then the common junk filter and budget.

    The response keeps the historical envelope; the ``providers`` section
    and the per-hit ``provider``/``sources``/``version`` fields are added
    when external providers participate (docs/API.md). A total provider
    failure is a 502 (erroneous), distinct from an empty successful answer.
    """
    try:
        routing = _RETRIEVAL_ORCH.plan(req_names, principal=principal,
                                       has_filters=bool(req.filters))
    except RetrievalConfigError as e:
        raise HTTPException(status_code=400, detail=str(e)) from None
    if not routing.selected:
        # every selected provider was excluded BEFORE the call (ACL, breaker
        # or an unsupported mandatory filter): nothing leaves the process
        raise HTTPException(
            status_code=403,
            detail="no retrieval provider is available for this request scope")
    top_k = max(1, min(req.top_k, 20))
    budget = min(req.max_tokens or config.MAX_CONTEXT_TOKENS,
                 config.MAX_CONTEXT_TOKENS)
    rreq = RetrievalRequest(
        query=req.query, top_k=top_k, max_tokens=budget,
        filters=req.filters or None,
        language=getattr(req, "language", None),
        deadline=time.monotonic() + routing.deadline_sec,
        request_id=request_id,
        context={"req": req, "channel": channel, "principal": principal},
    )
    res = _RETRIEVAL_ORCH.run(routing, rreq)
    if not res.used and res.failures:
        detail = "retrieval providers failed: " + "; ".join(
            f"{f.provider} ({f.kind})" for f in res.failures)
        _journal_error("retrieval", "search", detail,
                       request_id=request_id, principal=principal)
        raise HTTPException(status_code=502, detail=detail)
    candidates = res.candidates
    if settings.JUNK_PATHS:
        before = len(candidates)
        candidates = [x for x in candidates
                      if not any(j in (x.get("path") or "").lower()
                                 for j in settings.JUNK_PATHS)]
        junk_dropped = before - len(candidates)
    else:
        junk_dropped = 0
    out, used = budget_svc.apply_budget(candidates, top_k, budget)
    ld = res.local_detail or {}
    result = {
        "query": req.query,
        **({"expanded": ld["expanded"]} if ld.get("expanded") else {}),
        "results": [_shape_multi_hit(h, i + 1) for i, h in enumerate(out)],
        "tokens": used,
        "budget": budget,
        "hybrid": bool(ld.get("hybrid")),
        "dense_hits": ld.get("dense_hits") or 0,
        "lexical_hits": ld.get("lexical_hits") or 0,
        "merged": len(candidates),
        "junk_dropped": junk_dropped,
        "hydrated": ld.get("hydrated") or 0,
        "rerank": ld.get("rerank") or {"mode": "none", "n": 0, "scored": 0,
                                       "error": None},
        "providers": {
            "contract": RETRIEVAL_CONTRACT_VERSION,
            "requested": list(routing.requested),
            "used": res.used,
            "skipped": [{"provider": name, "reason": reason}
                        for name, reason in res.skipped],
            "failures": [f.as_dict() for f in res.failures],
            "partial": res.partial,
            "options_dropped": res.options_dropped,
            "elapsed_ms": res.elapsed_ms,
        },
    }
    if ld.get("model"):
        result["model"] = ld["model"]
    elif ld.get("models"):
        result["models"] = ld["models"]
    if settings.UNTRUSTED_MARK:
        result["untrusted_context"] = True
    return result


def _shape_multi_hit(h: dict, rank: int) -> dict:
    """A merged candidate -> the multi-provider response hit.

    The score/rrf rounding matches the local path's response shaping (the
    merged rank score is the only score: engine scores are never compared).
    """
    row = {
        "rank": rank,
        "id": h["id"],
        "score": round(h["score"], 6),
        "rrf": round(h["rrf"], 6),
        "provider": h["provider"],
        "dense_rank": h["dense_rank"],
        "lex_rank": h["lex_rank"],
        "lex_score": h["lex_score"],
        "path": h["path"],
        "repo": h["repo"],
        "chunk": h["chunk"],
        "source": h["source"],
        "kind": h["kind"],
        "title": h["title"],
        "text": h["text"],
        "commit": h["commit"],
        "branch": h["branch"],
        "is_history": h["is_history"],
        "url": h["url"],
        "version": h["version"],
        "tokens": h["token_count"],
        "sources": h["sources"],
    }
    if h.get("truncated"):
        row["truncated"] = True
    return row


def _collection_vector_size(collection: str) -> int | None:
    """Best-effort dense vector size from a collection-info response."""
    try:
        info = deps.STORE.collection_info(collection)
        if not isinstance(info, dict):
            return None
        result = info.get("result", info)
        if not isinstance(result, dict):
            return None
        collection_config = result.get("config")
        if not isinstance(collection_config, dict):
            return None
        params = collection_config.get("params")
        if not isinstance(params, dict):
            return None
        vectors = params.get("vectors")
        if not isinstance(vectors, dict):
            return None
        candidates = [vectors]
        candidates.extend(value for value in vectors.values()
                         if isinstance(value, dict))
        for candidate in candidates:
            size = candidate.get("size")
            if isinstance(size, int) and not isinstance(size, bool) and size > 0:
                return size
    except Exception:
        # Diagnostics must not replace the original Qdrant failure.
        return None
    return None


def _is_dimension_mismatch(error: QdrantError) -> bool:
    """Whether Qdrant explicitly reports a vector dimension mismatch."""
    text = str(getattr(error, "detail", "") or "").lower()
    if "dimension" not in text and "vector size" not in text:
        return False
    markers = (
        "mismatch", "doesn't match", "does not match", "not match",
        "differ", "incompatible", "wrong dimension", "!=",
    )
    if any(marker in text for marker in markers):
        return True
    return "vector" in text and ("wrong input" in text or " vs " in text)


def _raise_dense_search_error(error: QdrantError, collection: str, vector,
                              model_name: str, model: str, planned_dim: int,
                              request_id: str | None, principal=None):
    """Map dense-search failures, adding diagnostics only for dimension errors."""
    message = deps.qdrant_error(error)
    status = 502
    text = str(getattr(error, "detail", "") or "").lower()
    dimension_related = "dimension" in text or "vector size" in text
    explicit_mismatch = _is_dimension_mismatch(error)
    if dimension_related and (explicit_mismatch or error.code == 400):
        actual_dim = _collection_vector_size(collection)
        try:
            query_dim = len(vector)
        except Exception:
            query_dim = None
        if explicit_mismatch or (
                error.code == 400 and query_dim is not None
                and actual_dim is not None and query_dim != actual_dim):
            status = 409
            if model_name and model:
                model_label = f"{model_name} ({model})"
            else:
                model_label = model_name or model or "unknown"
            query_text = str(query_dim) if query_dim is not None else "unknown"
            planned_text = str(planned_dim) if planned_dim is not None else "unknown"
            actual_text = str(actual_dim) if actual_dim is not None else "unknown"
            message = (
                f"vector dimension mismatch: model={model_label}; "
                f"query vector dimension={query_text}; "
                f"planned model dimension={planned_text}; "
                f"collection={collection}; actual collection dimension={actual_text}; "
                "wait for the rebuild commit or check the model plan / run a full rebuild; "
                f"Qdrant error: {message}"
            )
            message = deps.redact(message)
    _journal_error("api", "qdrant_search", message, request_id=request_id,
                   principal=principal)
    raise HTTPException(status_code=status, detail=message)


def run_search(req, channel: str = "api", principal=None) -> dict:
    """Journal wrapper: one search event per call, whatever the outcome."""
    request_id = uuid.uuid4().hex[:12]
    started = time.monotonic()
    cache_ttl = settings.SEARCH_CACHE_TTL
    if cache_ttl > 0:
        key = _cache_key(req, principal)
        cached = cache_get(key, cache_ttl)
        if cached is not None:
            cached["request_id"] = request_id
            _journal_search(request_id, channel, req, _ms(started), cached,
                            True, None, cached_hit=True, principal=principal)
            return cached
    try:
        result = _run_search(req, request_id, channel, principal)
    except ScopeError as e:
        # TB-59 phase 1: an explicit out-of-scope filter is a 403 (the owner
        # rejected the silent empty result); journaled like any other failure
        _journal_search(request_id, channel, req, _ms(started), None, False, str(e),
                        principal=principal)
        raise HTTPException(status_code=403, detail=str(e))
    except HTTPException as e:
        _journal_search(request_id, channel, req, _ms(started), None, False, str(e.detail),
                        principal=principal)
        raise
    except Exception as e:
        _journal_search(request_id, channel, req, _ms(started), None, False, str(e)[:300],
                        principal=principal)
        _journal_error("api", "search", e, request_id=request_id, principal=principal)
        raise
    _journal_search(request_id, channel, req, _ms(started), result, True, None,
                    principal=principal)
    if cache_ttl > 0:
        # store BEFORE request_id is attached: the cached copy must not carry
        # the first caller's id (cache_get deep-copies and the hit path
        # assigns a fresh request_id anyway)
        cache_put(key, result, settings.SEARCH_CACHE_MAX)
    # additive response field: ties the response to the journal and the log
    result["request_id"] = request_id
    return result


def _run_search(req, request_id: str, channel: str, principal=None,
                _force_local: bool = False) -> dict:
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="query is empty")
    # filter validation before any embedding (TB-63 history filters)
    flt_req = req.filters or {}
    if flt_req.get("history") is not None and flt_req["history"] not in ("current", "history", "all"):
        raise HTTPException(status_code=400, detail="filters.history must be one of: current, history, all")
    for name in ("date_from", "date_to", "updated_from", "updated_to"):
        if flt_req.get(name) is not None:
            try:
                int(flt_req[name])
            except (TypeError, ValueError):
                raise HTTPException(status_code=400, detail=f"filters.{name} must be an integer unix timestamp")
    # Universal retrieval providers: multi-engine routing. The default path
    # (a local-only default plan and no explicit selection) keeps the
    # historical pipeline byte-for-byte; an explicit selection always goes
    # through the orchestrator so the response reports the routing.
    req_providers = _requested_provider_names(req)
    if not _force_local:
        plan = retrieval_config.active_retrieval_plan()
        by_name = {entry.name: entry for entry in plan.providers}
        beyond_local = any(
            by_name[name].kind != "local" and by_name[name].enabled
            for name in plan.defaults if name in by_name)
        if req_providers is not None or beyond_local:
            return _run_search_multi(req, request_id, channel, principal,
                                     req_providers)
    # Multi-model selection (plan item 34): validate and resolve BEFORE any
    # embedding; None keeps the historical single-collection path.
    selection, model_name = _model_selection(req)
    # 0) deterministic query expansion (TB-58 item 42, off by default): a
    # dictionary term matching the query pulls the entry's other variants into
    # the text searched by both channels. The response keeps the original
    # query and reports the applied expansions additively; the cache key
    # stays the original query (expansion is deterministic, so the cache
    # remains consistent).
    search_text = req.query
    expanded_applied: list[str] = []
    if expansion_enabled() and expansions_configured():
        search_text, expanded_applied = expand_query(req.query, True)
    top_k = max(1, min(req.top_k, 20))
    budget = min(req.max_tokens or config.MAX_CONTEXT_TOKENS, config.MAX_CONTEXT_TOKENS)
    flt = filters_svc.build_filter(req.filters, settings.RAG_REPOS, principal)

    # 1) dense channel: cosine over MiniLM (model window 128 tokens, see probes/)
    # Multi-model selection (plan item 34): each selected entry gets its own
    # embedding -- one ``embed_search`` journal event per entry, carrying the
    # entry's actual model string -- and its own dense query below. ``None``
    # keeps the historical single-embedding path byte-for-byte.
    if selection is None:
        embed_started = time.monotonic()
        try:
            vector = list(deps.get_model().embed([search_text]))[0]
            embed_error = None
        except Exception as e:
            vector, embed_error = None, str(e)[:300]
        events.append_event("api", {
            "type": "embed_search",
            "request_id": request_id,
            "channel": channel,
            "query_preview": events.preview(req.query),
            "model": config.EMBED_MODEL,
            "duration_ms": _ms(embed_started),
            "ok": embed_error is None,
            "error": embed_error,
        })
        if embed_error is not None:
            _journal_error("api", "embed", embed_error, request_id=request_id,
                           principal=principal)
            raise HTTPException(status_code=500, detail="embedding failed")
    # The selection is taken with a margin: below Top-K it collapses into "one chunk
    # per document" (dedup by repo+path), and a narrow selection after dedup gives
    # fewer documents than Top-K. Golden-set measurement: 3x -> 8x raises
    # MRR, details in eval/. The width is tunable without rebuilding the image.
    fetch = min(max(top_k * settings.SEARCH_FETCH_MULT, settings.SEARCH_FETCH_MIN), 256)
    # TB-64 (epic TB-64, ADR-0001): per-tenant index isolation. The flag is
    # read live from rag.config: OFF keeps the historical single-collection
    # path byte-for-byte; ON fans both channels out over the principal's
    # tenant collections and merges each channel into one global rank list,
    # so every downstream stage (RRF, bonuses, rerank, budget, response
    # shape) sees exactly the shape the single-collection path produced.
    tenant_on = config.TENANT_ISOLATION
    pairs = tenant.principal_collections(principal) if tenant_on else []
    dense_ids: list[str] = []
    by_id: dict[str, dict] = {}
    if selection is not None:
        # Multi-model fan-out (plan item 34): one embedding + one dense
        # query per planned entry; a Qdrant failure on any of them is a
        # failed request, exactly like the single-collection path.
        raw_hits: list[dict] = []
        for entry in selection:
            embed_started = time.monotonic()
            try:
                vector = list(deps.get_model(entry["name"]).embed([search_text]))[0]
                embed_error = None
            except Exception as e:
                vector, embed_error = None, str(e)[:300]
            events.append_event("api", {
                "type": "embed_search",
                "request_id": request_id,
                "channel": channel,
                "query_preview": events.preview(req.query),
                # the entry's actual model string, not config.EMBED_MODEL
                "model": entry["model"],
                "duration_ms": _ms(embed_started),
                "ok": embed_error is None,
                "error": embed_error,
            })
            if embed_error is not None:
                _journal_error("api", "embed", embed_error, request_id=request_id,
                               principal=principal)
                raise HTTPException(status_code=500, detail="embedding failed")
            try:
                res = deps.STORE.dense_search(entry["collection"],
                                              [float(x) for x in vector],
                                              flt, fetch)
            except QdrantError as e:
                _raise_dense_search_error(
                    e, entry["collection"], vector, entry["name"], entry["model"],
                    entry["dim"], request_id, principal)
            raw_hits.extend(res.get("result", []))
        # global dense list: concatenate, sort by score desc (stable: ties
        # keep entry order), dedup by point id keeping the first/best,
        # dense_rank = the final position. The tenant fan-out pattern: chunk
        # ids are content-addressed from the text, so the same chunk in
        # several planned collections dedups naturally.
        raw_hits.sort(key=lambda h: -h.get("score", 0.0))
        for h in raw_hits:
            pid = str(h.get("id"))
            if pid in by_id:
                continue  # dedup: the first (best-scored) occurrence wins
            item = build_hit(pid, h.get("payload"))
            item["score"] = h.get("score", 0.0)
            item["dense_rank"] = len(dense_ids) + 1
            dense_ids.append(pid)
            by_id[pid] = item
    elif tenant_on:
        # one dense query per tenant collection; a Qdrant failure on any of
        # them is a failed request, exactly like the single-collection path
        raw_hits: list[dict] = []
        for dense_coll, _lex_coll in pairs:
            try:
                res = deps.STORE.dense_search(dense_coll, [float(x) for x in vector],
                                              flt, fetch)
            except QdrantError as e:
                _raise_dense_search_error(
                    e, dense_coll, vector, "default", config.EMBED_MODEL,
                    config.EMBED_DIM, request_id, principal)
            raw_hits.extend(res.get("result", []))
        # global dense list: concatenate, sort by score desc (stable: ties
        # keep collection order), dedup by point id keeping the first/best,
        # dense_rank = the final position
        raw_hits.sort(key=lambda h: -h.get("score", 0.0))
        for h in raw_hits:
            pid = str(h.get("id"))
            if pid in by_id:
                continue  # dedup: the first (best-scored) occurrence wins
            item = build_hit(pid, h.get("payload"))
            item["score"] = h.get("score", 0.0)
            item["dense_rank"] = len(dense_ids) + 1
            dense_ids.append(pid)
            by_id[pid] = item
    else:
        try:
            res = deps.STORE.dense_search(config.COLLECTION, [float(x) for x in vector],
                                          flt, fetch)
        except QdrantError as e:
            _raise_dense_search_error(
                e, config.COLLECTION, vector, "default", config.EMBED_MODEL,
                config.EMBED_DIM, request_id, principal)
        for rank, h in enumerate(res.get("result", []), start=1):
            pid = str(h.get("id"))
            item = build_hit(pid, h.get("payload"))
            item["score"] = h.get("score", 0.0)
            item["dense_rank"] = rank
            dense_ids.append(pid)
            by_id[pid] = item

    # 2) lexical channel: BM25 over `code_lex`, same filters, same chunk ids
    want_hybrid = req.hybrid if req.hybrid is not None else settings.LEX_DEFAULT
    lex_ids: list[str] = []
    if tenant_on:
        # one lexical query per available tenant mirror with the same filter;
        # a failing mirror never breaks the request -- the query proceeds over
        # the mirrors that answered, and when none answers the hybrid flag
        # stays false exactly like the single-collection outage case
        if want_hybrid:
            lex_raw: list[dict] = []
            for _dense_coll, lex_coll in pairs:
                if not lexical_channel.lex_available(lex_coll):
                    continue
                lex_raw.extend(lexical_channel.lexical_hits(
                    search_text, flt, settings.LEX_LIMIT, lex_coll))
            # global lex list: concatenate, sort by BM25 score desc (stable),
            # dedup by point id keeping the first/best, lex_rank = position
            lex_raw.sort(key=lambda h: -h.get("lex_score", 0.0))
            lex_seen: set[str] = set()
            for h in lex_raw:
                pid = h["id"]
                if pid in lex_seen:
                    continue
                lex_seen.add(pid)
                item = by_id.setdefault(pid, build_hit(pid, h["payload"]))
                item["lex_rank"] = len(lex_ids) + 1
                item["lex_score"] = round(h["lex_score"], 6)
                lex_ids.append(pid)
    else:
        hybrid_on = want_hybrid and lexical_channel.lex_available()
        if hybrid_on:
            for rank, h in enumerate(lexical_channel.lexical_hits(search_text, flt, settings.LEX_LIMIT), start=1):
                pid = h["id"]
                item = by_id.setdefault(pid, build_hit(pid, h["payload"]))
                item["lex_rank"] = rank
                item["lex_score"] = round(h["lex_score"], 6)
                lex_ids.append(pid)

    # 3) RRF merge: rrf = sum w/(k_channel + rank)
    rrf = lexical.rrf_scores(dense_ids, lex_ids, (settings.RRF_K_DENSE, settings.RRF_K_LEX),
                             (1.0, settings.LEX_WEIGHT))
    for pid, item in by_id.items():
        item["rrf"] = rrf.get(pid, 0.0)

    # 3b) module-membership bonus: the intersection of the query terms with the file
    # path (and title) as a cap-limited multiplier of the RRF score. The path is
    # not indexed in BM25, dense does not tell "own file" from a foreign one. Disabled
    # at RAG_PATH_BONUS=0 (default). Works in dense-only mode too.
    if settings.PATH_BONUS > 0:
        qterms = set(lexical.tokenize(req.query))
        for item in by_id.values():
            item["rrf"], item["boost"] = lexical.path_bonus(
                item["rrf"], qterms, item["path"], item["title"],
                weight=settings.PATH_BONUS, cap=settings.PATH_BONUS_CAP,
                min_terms=settings.PATH_BONUS_MIN_TERMS, use_title=settings.PATH_BONUS_TITLE)
    # 3b2) exact identifier boost (TB-68): a query naming an identifier-shaped
    # token ("TB-61") must rank the hit carrying that identifier above the
    # dense neighbours. RRF alone cannot: the exact match lives only in the
    # lexical channel (rank 1 -> 2.0/61 = 0.033) while a dense rank-1 hit
    # starts at 1/(20+1) = 0.048 and a weak lexical vote pushes it further up
    # (measured: "TB-61" returned the epic siblings, not TB-61). The path
    # bonus does not cover it either: identifier fragments are below
    # PATH_TERM_MIN_LEN. The multiplier lands on rrf (the sort key) and on
    # boost (the reported value), the same pattern path_bonus uses; queries
    # that name no identifier are untouched. Off at RAG_EXACT_ID_BONUS=0.
    if settings.EXACT_ID_BONUS > 0:
        idents = lexical.query_identifiers(req.query)
        if idents:
            for item in by_id.values():
                item["rrf"], id_boost = lexical.exact_id_boost(
                    item["rrf"], idents, item["path"], item["title"],
                    weight=settings.EXACT_ID_BONUS)
                item["boost"] = item.get("boost", 1.0) * id_boost
    merged = sorted(by_id.values(), key=lambda x: -x["rrf"])
    hybrid_used = bool(lex_ids)

    # 3c) texts of the lexical finds: there is no text in `code_lex`, so before the
    # token budget we pull them with one batched points/get from `code`. Otherwise
    # empty fragments sit in Top-K, which the budget does not even count.
    # TB-64: in tenant mode a lexical-only find may live in any of the
    # principal's tenant dense collections, so the backfill walks them.
    # Multi-model selection (plan item 34): the backfill walks the selected
    # entries' collections (a lexical-only find may live in any of them);
    # None keeps the historical single-collection target.
    if selection is not None:
        hydrate_collections: list[str] | None = [entry["collection"]
                                                 for entry in selection]
    elif tenant_on:
        hydrate_collections = [d for d, _ in pairs]
    else:
        hydrate_collections = None
    hydrated = hydrate_texts(by_id, hydrate_collections)

    # 3d) link-graph bonus (plan item 41, TB-58): graph.json on the repos
    # volume holds the per-repo file links the indexer extracted during
    # indexing; a hit whose file is linked (directly or through one
    # intermediate file) by another hit of the same repo gets GRAPH_BONUS
    # added to its score. Applied after the hydration and before the reranker
    # so the reranker sees the final scores. Soft by design: a missing,
    # corrupted or unreadable graph leaves the results exactly as they were.
    if settings.GRAPH_ENABLED and settings.GRAPH_BONUS > 0:
        try:
            merged = _apply_graph_bonus(merged)
        except Exception as e:
            _journal_error("graph", "search_graph_bonus", e, request_id=request_id,
                           principal=principal)

    # 3e) stage-2 reranker (TB-50): re-order the top-N candidates by a multilingual
    # cross-encoder. OFF by default (RAG_RERANK=none); blend mode multiplies the RRF
    # score by the CE probability. Soft degradation: a model failure keeps the
    # stage-1 order and is reported in the response, never breaks the search.
    # TB-55: the mode is resolved per request — the control file (panel toggle)
    # overrides the env default; the env value stays the baseline.
    rerank_mode = control.resolve_rerank_mode(settings.RERANK_MODE)
    rerank_stats = {"mode": rerank_mode, "n": 0, "scored": 0, "error": None}
    if rerank_mode != "none" and settings.RERANK_N > 0:
        merged, rerank_stats = rerank_svc.rerank(
            req.query, merged, settings.RERANK_N, rerank_mode, settings.RERANK_WEIGHT,
            model=deps.get_reranker())
    if rerank_stats.get("error"):
        # soft degradation must not be silent: stage-1 order is kept, but the
        # failure is journaled (TB-55) and stays visible in /status
        _journal_error("rerank", "search_rerank", rerank_stats["error"],
                       request_id=request_id, principal=principal)

    # 4) junk paths + context budget in real BPE tokens (not characters)
    if settings.JUNK_PATHS:
        before = len(merged)
        merged = [x for x in merged
                  if not any(j in (x["path"] or "").lower() for j in settings.JUNK_PATHS)]
        junk_dropped = before - len(merged)
    else:
        junk_dropped = 0
    out, used = budget_svc.apply_budget(merged, top_k, budget)

    result = {
        "query": req.query,
        **({"expanded": expanded_applied} if expanded_applied else {}),
        "results": [
            {
                "rank": i + 1,
                "id": h["id"],
                "score": round(h["score"], 6),
                "rrf": round(h["rrf"], 6),
                **({"boost": round(h["boost"], 3)} if h["boost"] != 1.0 else {}),
                "dense_rank": h["dense_rank"],
                "lex_rank": h["lex_rank"],
                "lex_score": h["lex_score"],
                "path": h["path"],
                "repo": h["repo"],
                "chunk": h["chunk"],
                "source": h["source"],
                "kind": h["kind"],
                "title": h["title"],
                "text": h["text"],
                "commit": h["commit"],
                "branch": h.get("branch", ""),
                "is_history": h.get("is_history", False),
                "url": h["url"],
                "tokens": h["token_count"],
                **({"truncated": True} if h.get("truncated") else {}),
                **({"rerank": h["rerank_score"]} if h.get("rerank_score") is not None else {}),
            }
            for i, h in enumerate(out)
        ],
        "tokens": used,
        "budget": budget,
        "hybrid": hybrid_used,
        "dense_hits": len(dense_ids),
        "lexical_hits": len(lex_ids),
        "merged": len(merged),
        "junk_dropped": junk_dropped,
        "hydrated": hydrated,
        "rerank": rerank_stats,
    }
    # Additive response field: the selection this search ran with (plan
    # item 34). Absent on the default path, so the historical response
    # shape is unchanged.
    if selection is not None:
        if model_name:
            result["model"] = model_name
        else:
            result["models"] = [entry["name"] for entry in selection]
    # Additive response field (untrusted-context marking, RAG_UNTRUSTED_MARK):
    # present only when the flag is on, so the historical response shape is
    # unchanged. The hits stay untouched: /search is a machine API, the
    # marking is a top-level signal for the calling side (the MCP server
    # wraps document results itself; see rag/mcp/server.py).
    if settings.UNTRUSTED_MARK:
        result["untrusted_context"] = True
    return result
