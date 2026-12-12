"""Status assembly: collection info, facets, lexical channel, search config.

Additive contract: MCP ``list_repos`` and the web panel read ``by_source`` and
the top-level fields; new sections (freshness, sources) may be appended, but
existing keys keep their meaning. A facet failure must not fail the whole
status — the facets are wrapped in their own try/except.
"""
from fastapi import HTTPException

from rag import acl, config, control, lexical
from rag.api import deps, settings
from rag.api.services import freshness, lexical_channel, rerank as rerank_svc
from rag.qdrant import QdrantError


def build_status(principal=None) -> dict:
    """Assemble the status for the authenticated principal.

    TB-59 phase 1: for a scoped key the facet counts are restricted to the
    principal's own scope (a foreign repo/source name must not leak through
    the status), and an ``acl`` section reports the key configuration
    (enabled flag, key count, unscoped and scoped principal names -- never
    secrets; TB-62 phase 3 adds the scoped names next to the unscoped ones).
    """
    try:
        info = deps.STORE.collection_info(config.COLLECTION)["result"]
        out = {
            "collection": config.COLLECTION,
            "points": info.get("points_count"),
            "indexed": info.get("indexed"),
            "embed_model": config.EMBED_MODEL,
            "embed_dim": config.EMBED_DIM,
            "embed_model_loaded": deps.model_loaded(),
            "max_context_tokens": config.MAX_CONTEXT_TOKENS,
        }
    except QdrantError as e:
        raise HTTPException(status_code=502, detail=deps.qdrant_error(e))
    try:
        # Qdrant >= 1.12: POST /collections/{name}/facet with the "key" field
        # (the /facets + facet_name variants in 1.16.0 give 404). The facade
        # maps one call to one facet key, so the two keys are two calls.
        # TB-59: a scoped key sees only its own facet counts.
        scope = acl.scope_filter(principal) if principal is not None else None
        facets = deps.STORE.facet(config.COLLECTION, "repo", flt=scope)
        out["by_repo"] = {f["value"]: f["count"]
                          for f in facets.get("result", {}).get("hits", [])}
        facets = deps.STORE.facet(config.COLLECTION, "source", flt=scope)
        out["by_source"] = {f["value"]: f["count"]
                            for f in facets.get("result", {}).get("hits", [])}
    except Exception:
        out["by_repo"] = None  # facets are not critical: status must not fail because of them
    out["lexical"] = {
        "collection": config.LEX_COLLECTION,
        "enabled": lexical_channel.lex_available(),
        "points": lexical_channel.lex_points_count(),
        "rrf_k": settings.RRF_K,
        "lex_weight": settings.LEX_WEIGHT,
        "lex_limit": settings.LEX_LIMIT,
        "lex_default": settings.LEX_DEFAULT,
        "modifier": lexical.LEX_MODIFIER,
    }
    out["search"] = {
        "fetch_mult": settings.SEARCH_FETCH_MULT,
        "fetch_min": settings.SEARCH_FETCH_MIN,
        "dedupe": "document",  # one chunk per (repo, path) in Top-K
        "junk_paths": settings.JUNK_PATHS,  # empty = the junk-path filter is disabled
        "rrf_k_dense": settings.RRF_K_DENSE,
        "rrf_k_lex": settings.RRF_K_LEX,
        "path_bonus": settings.PATH_BONUS,
        "path_bonus_cap": settings.PATH_BONUS_CAP,
        "path_bonus_min_terms": settings.PATH_BONUS_MIN_TERMS,
        "path_bonus_title": settings.PATH_BONUS_TITLE,
        # path term parsing: 1 = snake_case/camelCase are split, 0 = whole
        "path_tokens": lexical.PATH_TOKEN_MODE,
        "path_ext_stop": int(lexical.PATH_EXT_STOP_ON),
        # stage-2 reranker (TB-50): mode none|blend|ce, top-N width, blend weight
        "rerank_mode": settings.RERANK_MODE,
        "rerank_n": settings.RERANK_N,
        "rerank_weight": settings.RERANK_WEIGHT,
        # TB-55: requested vs effective. rerank_requested is the panel toggle
        # (null = no override, the env default applies); rerank_effective is
        # the mode actually used by /search right now.
        "rerank_requested": control.read_rerank_override(),
        "rerank_effective": control.resolve_rerank_mode(settings.RERANK_MODE),
        # TB-55: the ACTUAL model state; the stage is lazy, so "available"
        # (files present) and "loaded" (session created) are different facts;
        # last_error is the most recent load/inference failure, reset on success
        "rerank_model_available": rerank_svc.model_available(),
        "rerank_model_loaded": deps.rerank_loaded(),
        "rerank_last_error": rerank_svc.last_error(),
    }
    # TB-55 freshness: per-source attempt/success times from the indexer's
    # state.json (read-only mount). Additive: existing keys keep their meaning;
    # null when the state is not readable — a missing measurement is not zero.
    out["sources"] = freshness.sources_summary()
    # TB-63 history indexing (opt-in, off by default): the enabled flag and
    # the number of history points in the collection. Additive: a counting
    # failure leaves points null and never fails the whole status.
    out["history"] = {"enabled": settings.HISTORY_ENABLED, "points": None}
    try:
        result = deps.STORE.count(config.COLLECTION,
                                  {"must": [{"key": "is_history", "match": {"value": True}}]})
        out["history"]["points"] = result.get("result", {}).get("count")
    except Exception:
        pass  # points are not critical: the section keeps null on any error
    # TB-59 phase 1: the key configuration. Names only -- secrets never leave
    # the store; unscoped (full-access) keys are listed per the key lifecycle.
    # TB-62 phase 3: a ``scoped`` list of the scoped key names mirrors it, so
    # the panel can map a journal ``principal`` name to its key type. Names
    # are secret-free (env keys carry an irreversible fingerprint name); the
    # secret itself stays behind ``by_key`` and is never serialized.
    out["acl"] = {
        "enabled": deps.ACL_STORE.enabled,
        "keys": len(deps.ACL_STORE.by_key),
        "unscoped": [p.name for p in deps.ACL_STORE.unscoped_principals()],
        "scoped": [p.name for p in deps.ACL_STORE.principals() if not p.unscoped],
    }
    return out
