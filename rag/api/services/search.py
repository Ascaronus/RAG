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
zero-result and error cases) and one ``embed_search`` event for the MiniLM
call; errors additionally produce an ``error`` event. The journal stores a
scrubbed, truncated query PREVIEW and never the full text, keys or tokens.
The ``request_id`` ties the response, the events and the server log together.
TB-62 phase 3: search and error events also carry the ``principal`` key NAME
(secret-free), so a ``request_id`` can be traced back to the API key.
"""
import copy
import json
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
from rag.query_expansion import expand_query, expansions_configured, expansion_enabled
from rag.qdrant import QdrantError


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


def _run_search(req, request_id: str, channel: str, principal=None) -> dict:
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="query is empty")
    # filter validation before any embedding (TB-63 history filters)
    flt_req = req.filters or {}
    if flt_req.get("history") is not None and flt_req["history"] not in ("current", "history", "all"):
        raise HTTPException(status_code=400, detail="filters.history must be one of: current, history, all")
    for name in ("date_from", "date_to"):
        if flt_req.get(name) is not None:
            try:
                int(flt_req[name])
            except (TypeError, ValueError):
                raise HTTPException(status_code=400, detail=f"filters.{name} must be an integer unix timestamp")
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
    if tenant_on:
        # one dense query per tenant collection; a Qdrant failure on any of
        # them is a failed request, exactly like the single-collection path
        raw_hits: list[dict] = []
        for dense_coll, _lex_coll in pairs:
            try:
                res = deps.STORE.dense_search(dense_coll, [float(x) for x in vector],
                                              flt, fetch)
            except QdrantError as e:
                message = deps.qdrant_error(e)
                _journal_error("api", "qdrant_search", message, request_id=request_id,
                               principal=principal)
                raise HTTPException(status_code=502, detail=message)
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
            message = deps.qdrant_error(e)
            _journal_error("api", "qdrant_search", message, request_id=request_id,
                           principal=principal)
            raise HTTPException(status_code=502, detail=message)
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
    hydrated = hydrate_texts(by_id, [d for d, _ in pairs] if tenant_on else None)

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

    return {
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
