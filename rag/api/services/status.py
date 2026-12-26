"""Status assembly: collection info, facets, lexical channel, search config.

Additive contract: MCP ``list_repos`` and the web panel read ``by_source`` and
the top-level fields; new sections (freshness, sources) may be appended, but
existing keys keep their meaning. A facet failure must not fail the whole
status — the facets are wrapped in their own try/except.

Blue-Green indexing (phase 3) adds a ``bluegreen`` section: the alias-scheme
state read from ``bluegreen.json`` directly (no Qdrant call, never fatal).

TB-64 (epic TB-64, ADR-0001): with RAG_TENANT_ISOLATION on the status is
assembled over the principal's OWN tenant collections -- the point counts and
facets are aggregated across them, the ``collection`` field lists the dense
collections, the freshness entries are filtered to the principal's repo/source
scope (a foreign corpus structure must not leak), and an additive ``tenant``
section reports the mode. Off: the historical single-collection shape,
byte-for-byte (no ``tenant`` section).
"""
from fastapi import HTTPException

from rag import acl, config, control, lexical, tenant
from rag.api import deps, settings
from rag.api.services import freshness, lexical_channel, rerank as rerank_svc
from rag.qdrant import QdrantError


def _embed_models_section() -> dict:
    """The additive ``embed_models`` section (plan item 34); never raises.

    The planned ``RAG_EMBED_MODELS`` entries with their best-effort point
    counts: ``points`` is ``None`` when a collection cannot be counted (a
    missing measurement is not zero, and the section must never fail the
    status). ``default`` is the name of the entry the plan marks as default
    (``None`` when the plan is unreadable). The plan read goes through
    ``rag.indexer.models.active_models()`` inside the guard, so a broken
    plan or a dead collection degrades to nulls instead of breaking
    /status.
    """
    section: dict = {"default": None, "entries": []}
    try:
        from rag.indexer.models import active_models

        entries = active_models()
    except Exception:
        return section
    for entry in entries:
        try:
            info = deps.STORE.collection_info(entry["collection"])["result"]
            points = info.get("points_count")
        except Exception:
            points = None  # a dead collection is a null count, never a failure
        section["entries"].append({
            "name": entry["name"],
            "model": entry["model"],
            "dim": entry["dim"],
            "collection": entry["collection"],
            "default": entry["default"],
            "points": points,
        })
        if entry["default"]:
            section["default"] = entry["name"]
    return section


def _retrieval_section() -> dict:
    """The additive ``retrieval`` section (universal retrieval providers).

    The resolved provider plan (source, default selection, routing limits)
    and the per-provider breaker state — the planned-vs-actual view for the
    panel. Read-only and cheap (the adapter instances are cached, no
    outbound calls); a config read failure degrades to the empty section
    instead of breaking /status. The full diagnostics live behind
    ``GET /retrieval/providers``.
    """
    section: dict = {"contract": None, "source": None, "defaults": [],
                     "deadline_sec": None, "max_concurrent": None,
                     "providers": [], "last_error": ""}
    try:
        from rag.retrieval import orchestrator as retrieval_orchestrator

        diag = retrieval_orchestrator.get_orchestrator().diagnostics()
        section["contract"] = diag["contract"]
        section["source"] = diag["source"]
        section["defaults"] = diag["defaults"]
        section["deadline_sec"] = diag["deadline_sec"]
        section["max_concurrent"] = diag["max_concurrent"]
        section["last_error"] = diag["last_error"]
        section["providers"] = [
            {"name": p["name"], "kind": p["kind"], "enabled": p["enabled"],
             "breaker_open": p["breaker"]["open"],
             "breaker_failures": p["breaker"]["failures"]}
            for p in diag["providers"]]
    except Exception:
        pass  # the section is not critical: a broken config degrades to empty
    return section


def _bluegreen_section() -> dict:
    """The additive ``bluegreen`` section (phase 3); never raises.

    Reads ``bluegreen.json`` through ``BgState.load`` directly -- the status
    must work WITHOUT touching Qdrant, so no controller/client is created
    here (the module import is cheap and pulls no indexer settings). The
    three shapes:

    - a readable state file: the state dict (phase/version/active/previous/
      building/keep/versions) with ``enabled: true``;
    - no file: ``{"enabled": false, "phase": "none"}`` -- the mode was never
      bootstrapped on this deploy;
    - a present-but-unreadable file (``load`` swallows corruption with a
      warning) or any other error: ``{"enabled": false, "phase": "unknown",
      "error": ...}`` -- the section never fails the response.
    """
    try:
        from rag import bluegreen

        path = bluegreen.default_path()
        state = bluegreen.BgState.load(path)
        if state is not None:
            data = state.to_dict()
            data["enabled"] = True
            return data
        if path.exists():
            return {"enabled": False, "phase": "unknown",
                    "error": "bluegreen.json is present but unreadable"}
        return {"enabled": False, "phase": "none"}
    except Exception as e:
        return {"enabled": False, "phase": "unknown", "error": str(e)[:200]}


def build_status(principal=None) -> dict:
    """Assemble the status for the authenticated principal.

    TB-59 phase 1: for a scoped key the facet counts are restricted to the
    principal's own scope (a foreign repo/source name must not leak through
    the status), and an ``acl`` section reports the key configuration
    (enabled flag, key count, unscoped and scoped principal names -- never
    secrets; TB-62 phase 3 adds the scoped names next to the unscoped ones).

    TB-64: with the isolation flag on, ``principal`` must carry a kb scope
    (the startup gate guarantees it); the stats cover only that principal's
    tenant collections, so no foreign data is reachable through /status.
    """
    tenant_on = config.TENANT_ISOLATION
    pairs = tenant.principal_collections(principal) if tenant_on else []
    dense_collections = [d for d, _ in pairs] if tenant_on else [config.COLLECTION]
    try:
        if tenant_on:
            infos = [deps.STORE.collection_info(c)["result"] for c in dense_collections]
            out = {
                # the principal's own dense collections, as a list (TB-64)
                "collection": dense_collections,
                "points": sum(int(i.get("points_count") or 0) for i in infos),
                "indexed": all(bool(i.get("indexed")) for i in infos),
                "embed_model": config.EMBED_MODEL,
                "embed_dim": config.EMBED_DIM,
                "embed_model_loaded": deps.model_loaded(),
                "max_context_tokens": config.MAX_CONTEXT_TOKENS,
            }
        else:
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
        # TB-59: a scoped key sees only its own facet counts. TB-64: in tenant
        # mode the facets are computed per tenant collection and aggregated
        # (the counts of the same value are summed across collections).
        scope = acl.scope_filter(principal) if principal is not None else None
        if tenant_on:
            by_repo: dict[str, int] = {}
            by_source: dict[str, int] = {}
            for coll in dense_collections:
                facets = deps.STORE.facet(coll, "repo", flt=scope)
                for f in facets.get("result", {}).get("hits", []):
                    by_repo[f["value"]] = by_repo.get(f["value"], 0) + f["count"]
                facets = deps.STORE.facet(coll, "source", flt=scope)
                for f in facets.get("result", {}).get("hits", []):
                    by_source[f["value"]] = by_source.get(f["value"], 0) + f["count"]
            out["by_repo"] = by_repo
            out["by_source"] = by_source
        else:
            facets = deps.STORE.facet(config.COLLECTION, "repo", flt=scope)
            out["by_repo"] = {f["value"]: f["count"]
                              for f in facets.get("result", {}).get("hits", [])}
            facets = deps.STORE.facet(config.COLLECTION, "source", flt=scope)
            out["by_source"] = {f["value"]: f["count"]
                                for f in facets.get("result", {}).get("hits", [])}
    except Exception:
        out["by_repo"] = None  # facets are not critical: status must not fail because of them
    # Additive ``by_kb`` section (plan item 23): knowledge-base names and their
    # point counts -- the mirror of ``by_source`` (same scope filter, same
    # tenant aggregation, null on failure), placed right after it. Its own
    # try/except keeps the degradation local: the indexer creates the ``kb``
    # payload index for every collection it ensures, but an old collection
    # without it fails only THIS section (null), never the by_repo/by_source
    # counts computed above. An empty kb value never surfaces as a "" key
    # (points without a kb field simply have no facet hit).
    try:
        kb_scope = acl.scope_filter(principal) if principal is not None else None
        if tenant_on:
            by_kb: dict[str, int] = {}
            for coll in dense_collections:
                facets = deps.STORE.facet(coll, "kb", flt=kb_scope)
                for f in facets.get("result", {}).get("hits", []):
                    if not f["value"]:
                        continue
                    by_kb[f["value"]] = by_kb.get(f["value"], 0) + f["count"]
        else:
            facets = deps.STORE.facet(config.COLLECTION, "kb", flt=kb_scope)
            by_kb = {f["value"]: f["count"]
                     for f in facets.get("result", {}).get("hits", [])
                     if f["value"]}
        out["by_kb"] = by_kb
    except Exception:
        out["by_kb"] = None  # facets are not critical: status must not fail because of them
    if tenant_on:
        lex_collections = [l for _, l in pairs]
        lex_points: list[int] = [n for n in (lexical_channel.lex_points_count(c)
                                             for c in lex_collections) if n is not None]
        out["lexical"] = {
            "collection": lex_collections,
            "enabled": any(lexical_channel.lex_available(c) for c in lex_collections),
            "points": sum(lex_points) if lex_points else None,
            "rrf_k": settings.RRF_K,
            "lex_weight": settings.LEX_WEIGHT,
            "lex_limit": settings.LEX_LIMIT,
            "lex_default": settings.LEX_DEFAULT,
            "modifier": lexical.LEX_MODIFIER,
        }
    else:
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
    # TB-64: in tenant mode the entries are filtered to the principal's
    # repo/source scope -- foreign repository/source names must not leak.
    out["sources"] = (freshness.sources_summary(principal) if tenant_on
                      else freshness.sources_summary())
    # TB-63 history indexing (opt-in, off by default): the enabled flag and
    # the number of history points in the collection. Additive: a counting
    # failure leaves points null and never fails the whole status. TB-64: in
    # tenant mode the count is summed over the principal's dense collections.
    out["history"] = {"enabled": settings.HISTORY_ENABLED, "points": None}
    try:
        hist_flts = {"must": [{"key": "is_history", "match": {"value": True}}]}
        if tenant_on:
            total = 0
            for coll in dense_collections:
                result = deps.STORE.count(coll, hist_flts)
                total += result.get("result", {}).get("count") or 0
            out["history"]["points"] = total
        else:
            result = deps.STORE.count(config.COLLECTION, hist_flts)
            out["history"]["points"] = result.get("result", {}).get("count")
    except Exception:
        pass  # points are not critical: the section keeps null on any error
    # Multi-model plan (plan item 34): the planned entries with best-effort
    # point counts. Additive: existing keys keep their meaning, and the
    # section never fails the status (a counting error leaves points null).
    out["embed_models"] = _embed_models_section()
    # Universal retrieval providers: the resolved provider plan and the
    # breaker state (planned-vs-actual for the panel). Additive and read-only
    # — never fails the status.
    out["retrieval"] = _retrieval_section()
    # Blue-Green indexing (phase 3): the alias-scheme state. Additive and a
    # pure file read -- no Qdrant call, so the section works even when the
    # vector store is down; readers that do not know it ignore it.
    out["bluegreen"] = _bluegreen_section()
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
    if tenant_on:
        # TB-64 additive section: reports the isolation mode. Off: the section
        # is absent and the response shape is the historical one.
        out["tenant"] = {"enabled": True}
    return out
