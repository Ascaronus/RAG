"""The document surface: full-document extraction, the document inventory
and related documents.

``POST /documents`` assembles ONE indexed document from its chunks (scroll by
source/path[/repo] over the dense collections of the key's scope, pages joined
in chunk order), so a client can read a whole file instead of its fragments.
``POST /documents/list`` answers the inventory question: WHICH documents are
indexed (a full paginated list over every configured source, the same filter
keys as ``/search``) -- the surface that replaces reaching for the storage
directly when the answer must cover everything, not just the search top-k.
``POST /documents/related`` answers two questions about one document: which
files it links to / are linked by (the link graph, git only) and which
documents are similar (the search pipeline reused as a library -- the epic
requirement that specialized tools reuse the search mechanism instead of
reimplementing it).

Design notes:

- the store is read through ``deps.STORE`` at call time (the test seam); the
  multi-model plan collections and the lexical mirror are out of scope -- the
  document surface reads the dense collections of the key's scope;
- the key scope is the security boundary of this surface (the /search
  pattern): with ``RAG_TENANT_ISOLATION`` on, the dense collections are the
  principal's tenant collections (``_doc_collections``, the same fan-out
  /search uses); an explicit out-of-scope source/repo is a 403, the other
  scope dimensions become forced clauses on every scroll page, a graph
  neighbour is disclosed only after its availability probe
  (``_neighbour_visible``), and unscoped legacy keys keep the historical
  single-collection behaviour;
- pagination follows the indexer's scroll idiom: ``offset`` = the last seen
  point id (``next_page_offset``), page size 256, until an empty page, the
  end of the document, or the character cap is reached (then the document is
  reported ``truncated``);
- the list surface (``run_list_documents``) scans every chunk of the scoped
  collections with a payload FIELD SELECTION (the inventory never needs the
  chunk text), aggregates one entry per (source, repo, path) identity with
  the chunk count and the summed token counters, and pages the deterministically
  sorted result (source, repo, path) with an integer offset/limit window --
  the filter is ``services.filters.build_filter`` (the /search keys, the key
  scope and the default history exclusion come from the one shared code
  path); a page beyond the end is an honest empty window, not an error;
- a Qdrant failure or a malformed scroll page is a 502 (the search pattern:
  the error text is redacted); an empty result is NOT an error --
  ``found: false`` with a null document, the search-style empty answer;
- the link graph is read through the search service's TTL cache
  (``services.search._load_graph_cached`` -- imported, not reimplemented:
  one cache, one mtime check, one reset hook for the tests);
- the related answer is fail-safe: a failing similar search is reported in
  ``similar_error`` and never breaks the answer (the graph section survives);
- journaling: this is not a search, so no search events are written here;
  the similar lookup journals through ``run_search`` itself.
"""
from fastapi import HTTPException

from rag import config, tenant
from rag.acl import AclError, ScopeError, check_scope, principal_clauses
from rag.api import deps, settings
from rag.api.schemas import SearchRequest
from rag.api.services import filters as filters_svc
from rag.api.services import search as search_svc
from rag.qdrant import QdrantError

# Scroll page size for the document chunks (the indexer's scroll idiom uses
# the same order of magnitude); the related lookup reads a single point.
_PAGE_SIZE = 256
_RELATED_PROBE = 1
_SIMILAR_QUERY_CHARS = 500

# Payload fields the document dict carries explicitly; everything else of the
# first chunk (kb, branch, commit_ts, is_history, ...) rides in "meta".
_DOC_FIELDS = frozenset({
    "source", "repo", "path", "kind", "title", "url", "commit",
    "text", "chunk", "token_count",
})

# The list surface reads ONLY the identity/size fields of every chunk (the
# inventory never needs the chunk text): the field selection keeps the scan
# light on both store backends (the Qdrant payload_selector / the sqlite
# projection both accept a field list for scroll).
_LIST_FIELDS = ["source", "repo", "path", "kind", "title", "url", "token_count"]


def _effective_max_chars(max_chars) -> int:
    """The character cap of one document answer.

    A request value is clamped into [1, DOCUMENT_MAX_CHARS]; without one the
    cap itself is the effective limit.
    """
    cap = settings.DOCUMENT_MAX_CHARS
    if max_chars is None:
        return cap
    return max(1, min(int(max_chars), cap))


def _doc_filter(source: str, path: str, repo: str | None,
                principal=None) -> dict:
    """Exact-match identity filter (source + path + repo when given) plus the key scope.

    The filter is the identity of the document (exact-match clauses) with the
    authenticated key's scope applied on top; an unscoped key gets the
    historical filter byte-for-byte.
    """
    must: list[dict] = []
    # the key scope is the security boundary -- checked first, strict 403 on
    # an explicit out-of-scope value, forced clauses otherwise (the
    # services.filters.build_filter pattern); a missing repo in the request
    # does not disable the repo scope: principal_clauses adds the clause
    if principal is not None and not principal.unscoped:
        check_scope(principal, {"source": source, "repo": repo})
        must.extend(principal_clauses(principal))
    must.append({"key": "source", "match": {"value": source}})
    must.append({"key": "path", "match": {"value": path}})
    if repo:
        must.append({"key": "repo", "match": {"value": repo}})
    return {"must": must}


def _scroll_page(coll: str, flt: dict, offset, page_size: int,
                 with_payload=True) -> tuple[list[dict], object]:
    """One scroll page of one collection: ``(points, next offset)``; 502 on a broken page.

    ``offset`` follows the Qdrant contract (the last seen point id, exclusive).
    ``with_payload`` is the store projection (True / a field list / False --
    both backends accept the shapes). A QdrantError becomes a redacted 502; a
    response without a ``points`` list is a malformed page and the same 502 --
    an empty ``points`` list is a legal page (the document simply ended), not
    corruption.
    """
    try:
        res = deps.STORE.scroll(coll, flt=flt, limit=page_size,
                                with_payload=with_payload, offset=offset)
    except QdrantError as e:
        raise HTTPException(status_code=502, detail=deps.qdrant_error(e)) from None
    result = (res or {}).get("result")
    points = result.get("points") if isinstance(result, dict) else None
    if not isinstance(points, list) or not all(isinstance(p, dict) for p in points):
        raise HTTPException(status_code=502,
                            detail="qdrant scroll returned a malformed page")
    if "next_page_offset" in result:
        next_offset = result.get("next_page_offset")
    elif points:
        # a backend that omits the key: the Qdrant contract says the offset
        # is the last seen point id
        last_id = points[-1].get("id")
        next_offset = str(last_id) if last_id is not None else None
    else:
        next_offset = None
    return points, next_offset


def _doc_collections(principal) -> list[str]:
    """The dense collections the document surface reads: the /search fan-out.

    Isolation off: the historical single collection (``config.COLLECTION``).
    On: one collection per kb of the principal's scope -- the same
    ``tenant.principal_collections`` pairs /search fans out over (the lexical
    mirror is out of scope here); the startup gate guarantees every key has a
    kb scope in this mode, so a missing principal is an ``AclError``.
    """
    if not config.TENANT_ISOLATION:
        return [config.COLLECTION]
    if principal is None:
        raise AclError(
            "RAG_TENANT_ISOLATION is on: a principal is required to resolve "
            "tenant collections")
    return [dense for dense, _lex in tenant.principal_collections(principal)]


def _chunk_text(point: dict) -> str:
    return (point.get("payload") or {}).get("text") or ""


def _joined_len(chunks: list[dict]) -> int:
    """The length of the text the chunks would join into (with separators)."""
    return sum(len(_chunk_text(c)) for c in chunks) + max(0, len(chunks) - 1)


def _token_total(chunks: list[dict]) -> int:
    total = 0
    for c in chunks:
        try:
            total += int((c.get("payload") or {}).get("token_count") or 0)
        except (TypeError, ValueError):
            continue  # a malformed counter is not the document's fault
    return total


def _payload_tokens(payload: dict) -> int:
    """The token_count of ONE chunk payload (a malformed counter is zero)."""
    try:
        return int(payload.get("token_count") or 0)
    except (TypeError, ValueError):
        return 0


def _chunk_no(point: dict) -> int:
    """The chunk ordinal for the join order; a malformed value sorts first."""
    try:
        return int((point.get("payload") or {}).get("chunk", 0))
    except (TypeError, ValueError):
        return 0


def _build_document(chunks: list[dict], cap: int, source: str, path: str,
                    repo: str | None) -> dict:
    """The document dict from the collected chunks (chunk order, joined).

    ``source``/``path`` echo the request (the filter matched them exactly);
    ``repo`` comes from the first chunk (the request value only fills the gap
    when the payload carries none). ``chunk_count``/``tokens`` describe the
    chunks that went into the answer; ``truncated`` marks that the character
    cap cut the text (or stopped the pagination while the document may
    continue).
    """
    chunks = sorted(chunks, key=_chunk_no)
    first = (chunks[0].get("payload") or {}) if chunks else {}
    text = "\n".join(_chunk_text(c) for c in chunks)
    truncated = False
    if len(text) > cap:
        text = text[:cap]
        truncated = True
    meta = {k: v for k, v in first.items() if k not in _DOC_FIELDS}
    return {
        "source": source,
        "repo": first.get("repo") or (repo or ""),
        "path": path,
        "kind": first.get("kind") or "",
        "title": first.get("title") or "",
        "url": first.get("url") or "",
        "commit": first.get("commit") or "",
        "chunk_count": len(chunks),
        "tokens": _token_total(chunks),
        "text": text,
        "text_chars": len(text),
        "truncated": truncated,
        "meta": meta,
    }


def run_document(source: str, path: str, repo: str | None = None,
                 max_chars=None, principal=None) -> dict:
    """``POST /documents``: one indexed document, all its chunks joined.

    Not found is a 200 with ``found: false`` and a null document (the
    search-style empty answer, never a 404); an empty/blank source or path is
    a 400; a Qdrant failure or a malformed page is a 502. The key scope is
    applied to the filter of every scroll page: an out-of-scope document is
    indistinguishable from a missing one (``found: false``).
    """
    source = (source or "").strip()
    path = (path or "").strip()
    repo = (repo or "").strip() or None
    if not source or not path:
        raise HTTPException(status_code=400, detail="source and path are required")
    try:
        flt = _doc_filter(source, path, repo, principal)
    except ScopeError as e:
        # the /search pattern: an explicit out-of-scope value is a 403,
        # decided before any storage read
        raise HTTPException(status_code=403, detail=str(e)) from None
    cap = _effective_max_chars(max_chars)
    chunks: list[dict] = []
    seen_ids: set[str] = set()
    cap_reached = False
    # fan-out over the principal's dense collections (the /search tenant
    # pattern): chunk ids are content-addressed from the text, so the same
    # chunk in several collections dedups naturally
    for coll in _doc_collections(principal):
        offset = None
        while True:
            page, next_offset = _scroll_page(coll, flt, offset, _PAGE_SIZE)
            for point in page:
                pid = str(point.get("id"))
                if pid in seen_ids:
                    continue  # dedup: the first occurrence wins
                seen_ids.add(pid)
                chunks.append(point)
            if not page:
                break  # the document ended (or never existed)
            if not next_offset:
                break  # this was the last page: the answer is complete
            if _joined_len(chunks) >= cap:
                # the cap stopped the pagination: the document may continue, so
                # the answer is truncated even when the cut leaves no characters
                cap_reached = True
                break
            offset = next_offset
        if cap_reached:
            break
    if not chunks:
        return {"found": False, "document": None}
    document = _build_document(chunks, cap, source, path, repo)
    if cap_reached and not document["truncated"]:
        document["truncated"] = True
    return {"found": True, "document": document}


def run_list_documents(filters=None, limit=None, offset=None,
                       principal=None) -> dict:
    """``POST /documents/list``: the paginated inventory of indexed documents.

    The completeness answer the search surface cannot give: every document of
    every configured source, not a top-k. The scan walks the dense collections
    of the key's scope (the same fan-out as ``/documents``) with the payload
    field selection ``_LIST_FIELDS`` (no chunk text), dedups chunks by point id
    and aggregates one entry per (source, repo, path) identity: ``chunks``
    counts the unique chunks, ``tokens`` sums their ``token_count``.

    The filter is ``services.filters.build_filter`` -- the /search keys
    (source, repo, kind, path_prefix, kb, history, ...), the repository
    allow-list and the key scope come from the one shared code path: an
    explicit out-of-scope value is a 403 decided before any storage read, a
    scoped key without an explicit filter gets forced clauses, and the default
    history scope excludes history points (``history: all`` includes them).

    The aggregated list is sorted deterministically by (source, repo, path)
    and paged with an integer ``offset``/``limit`` window: ``next_offset`` is
    the index of the next page or None at the end; an offset beyond the end is
    an honest empty window. ``total`` always reports the whole (scoped,
    filtered) inventory, ``scanned_points`` the chunks the scan walked. A Qdrant
    failure or a malformed page is a 502 (the search pattern, redacted); an
    empty corpus is a 200 with an empty list, never an error.
    """
    limit = max(1, min(int(limit if limit is not None else 100),
                       settings.DOCUMENT_LIST_LIMIT_MAX))
    offset = max(0, int(offset or 0))
    try:
        flt = filters_svc.build_filter(filters, settings.RAG_REPOS, principal)
    except ScopeError as e:
        # the /search pattern: an explicit out-of-scope value is a 403,
        # decided before any storage read
        raise HTTPException(status_code=403, detail=str(e)) from None
    except ValueError as e:
        # an invalid filter value (history/date shape) is a 400, like /search
        raise HTTPException(status_code=400, detail=str(e)) from None
    docs: dict[tuple[str, str, str], dict] = {}
    seen_ids: set[str] = set()
    scanned = 0
    # fan-out over the principal's dense collections (the /documents tenant
    # pattern): chunk ids are content-addressed, so the same chunk in several
    # collections dedups naturally; one identity across collections merges
    for coll in _doc_collections(principal):
        page_offset = None
        while True:
            page, next_offset = _scroll_page(coll, flt, page_offset, _PAGE_SIZE,
                                             with_payload=_LIST_FIELDS)
            for point in page:
                pid = str(point.get("id"))
                if pid in seen_ids:
                    continue  # the same chunk in several collections: once
                seen_ids.add(pid)
                scanned += 1
                pl = point.get("payload") or {}
                key = (pl.get("source") or "", pl.get("repo") or "",
                       pl.get("path") or "")
                entry = docs.get(key)
                if entry is None:
                    docs[key] = {
                        "source": key[0],
                        "repo": key[1],
                        "path": key[2],
                        "kind": pl.get("kind") or "",
                        "title": pl.get("title") or "",
                        "url": pl.get("url") or "",
                        "chunks": 1,
                        "tokens": _payload_tokens(pl),
                    }
                else:
                    entry["chunks"] += 1
                    entry["tokens"] += _payload_tokens(pl)
            if not page:
                break  # the collection ended
            if not next_offset:
                break  # this was the last page: the inventory is complete
            page_offset = next_offset
    items = sorted(docs.values(),
                   key=lambda d: (d["source"], d["repo"], d["path"]))
    total = len(items)
    window = items[offset:offset + limit]
    next_page = offset + limit
    return {
        "documents": window,
        "total": total,
        "limit": limit,
        "offset": offset,
        "next_offset": next_page if next_page < total else None,
        "scanned_points": scanned,
    }


def _graph_edges(repo: str, path: str, cap: int, principal=None) -> list[dict]:
    """The link-graph edges of one git file: outgoing + incoming links.

    ``out`` are the links of the file itself, ``in`` the files of the same
    repo whose links contain this path. Sorted by (path, direction), capped
    at ``cap``. A missing or corrupted graph.json is an empty section, never
    an error (the same fail-safe policy as the search bonus).

    For a scoped key every neighbour is disclosed only after its availability
    probe (``_neighbour_visible``); the cap is applied before the probes, so
    at most ``cap`` neighbours are checked. An unscoped key (or no principal)
    keeps the historical behaviour.
    """
    if not repo:
        return []
    files = search_svc._load_graph_cached().get(repo) or {}
    entries: list[dict] = [
        {"path": link, "direction": "out"}
        for link in files.get(path) or []
    ]
    entries.extend(
        {"path": other, "direction": "in"}
        for other, links in files.items() if path in links
    )
    entries.sort(key=lambda e: (e["path"], e["direction"]))
    entries = entries[:cap]
    if principal is not None and not principal.unscoped:
        entries = [e for e in entries
                   if _neighbour_visible(e["path"], repo, principal)]
    return entries


def _neighbour_visible(neighbour: str, repo: str, principal) -> bool:
    """Whether a scoped key may see one graph neighbour: an existence probe.

    The neighbour is a path of the SAME repo (graph.json is per-repo), but
    graph.json carries no kb field, so for scoped keys access is proven with
    a one-point scroll under the full scoped filter; a collection that fails
    proves nothing, and anything that cannot be proven is not disclosed
    (fail-safe, the same policy as the ``similar_error`` section).
    """
    try:
        flt = _doc_filter("git", neighbour, repo, principal)
    except ScopeError:
        return False  # an out-of-scope neighbour is simply not disclosed
    for coll in _doc_collections(principal):
        try:
            res = deps.STORE.scroll(coll, flt=flt, limit=1, with_payload=False)
            result = (res or {}).get("result")
            points = result.get("points") if isinstance(result, dict) else None
        except Exception:
            continue  # a failing collection proves nothing about access
        if points:
            return True
    return False


def _similar_documents(first: dict, source: str, repo: str, path: str,
                       limit: int, channel: str, principal) -> tuple[list[dict], str | None]:
    """Similar documents through the search pipeline (reused, not copied).

    The query is the document title or the first 500 characters of the chunk
    text; the search runs dense-only (``hybrid=False``) with the document's
    source (+ repo) filters and ``top_k = limit * 2``. The self hit (same
    path AND same repo) is dropped, chunks of one document group by path
    keeping the best score, and the best ``limit`` documents remain. A failing
    search is fail-safe: an empty list plus the error text (the graph section
    of the answer survives).
    """
    query = (first.get("title") or "").strip()
    if not query:
        query = (first.get("text") or "")[:_SIMILAR_QUERY_CHARS].strip()
    if not query:
        return [], None  # nothing to search with: no similar section, no error
    filters: dict = {"source": source}
    if repo:
        filters["repo"] = repo
    try:
        req = SearchRequest(query=query, top_k=limit * 2, max_tokens=None,
                            filters=filters, hybrid=False)
        res = search_svc.run_search(req, channel=channel, principal=principal)
    except Exception as e:
        detail = getattr(e, "detail", None)
        message = str(detail) if detail else str(e)
        return [], (message or e.__class__.__name__)[:200]
    best: dict[str, dict] = {}
    for hit in (res or {}).get("results") or []:
        hit_path = hit.get("path") or ""
        if hit_path == path and (hit.get("repo") or "") == repo:
            continue  # the document itself
        score = hit.get("score") or 0.0
        item = best.get(hit_path)
        if item is None or score > item["score"]:
            best[hit_path] = {
                "path": hit_path,
                "title": hit.get("title") or "",
                "source": hit.get("source") or source,
                "kind": hit.get("kind") or "",
                "url": hit.get("url") or "",
                "score": score,
            }
    ranked = sorted(best.values(), key=lambda x: (-x["score"], x["path"]))
    return ranked[:limit], None


def run_related(source: str, path: str, repo: str | None = None, limit: int = 8,
                channel: str = "api", principal=None) -> dict:
    """``POST /documents/related``: graph neighbours + similar documents.

    The document existence is probed with a single scroll point (the same
    filter as ``/documents``), over the principal's scoped collections: the
    probe and the graph work under the key's scope. Not found is a 200 with
    empty sections. The graph section only fills for git documents; for a
    scoped key a neighbour is disclosed only after its availability probe.
    The similar section reuses ``services.search.run_search`` (fail-safe: its
    error lands in ``similar_error`` and never breaks the answer).
    """
    source = (source or "").strip()
    path = (path or "").strip()
    repo = (repo or "").strip() or None
    if not source or not path:
        raise HTTPException(status_code=400, detail="source and path are required")
    limit = max(1, min(int(limit), settings.DOCUMENT_RELATED_LIMIT_MAX))
    try:
        flt = _doc_filter(source, path, repo, principal)
    except ScopeError as e:
        # the /search pattern: an explicit out-of-scope value is a 403,
        # decided before any storage read
        raise HTTPException(status_code=403, detail=str(e)) from None
    first: dict | None = None
    for coll in _doc_collections(principal):
        page, _next = _scroll_page(coll, flt, None, _RELATED_PROBE)
        if page:
            first = page[0]
            break  # the document exists in this collection: stop probing
    if first is None:
        return {"found": False, "graph": [], "similar": [], "similar_error": None}
    first = first.get("payload") or {}
    doc_repo = first.get("repo") or repo or ""
    graph = _graph_edges(doc_repo, path, settings.DOCUMENT_RELATED_LIMIT_MAX,
                         principal) if source == "git" else []
    similar, similar_error = _similar_documents(
        first, source, doc_repo, path, limit, channel, principal)
    return {"found": True, "graph": graph, "similar": similar,
            "similar_error": similar_error}
