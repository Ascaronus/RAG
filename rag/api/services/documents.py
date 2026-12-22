"""The document surface: full-document extraction and related documents.

``POST /documents`` assembles ONE indexed document from its chunks (scroll by
source/path[/repo] over the default collection, pages joined in chunk order),
so a client can read a whole file instead of its fragments. ``POST
/documents/related`` answers two questions about one document: which files it
links to / are linked by (the link graph, git only) and which documents are
similar (the search pipeline reused as a library -- the epic requirement that
specialized tools reuse the search mechanism instead of reimplementing it).

Design notes:

- the store is read through ``deps.STORE`` at call time (the test seam); only
  the default collection (``config.COLLECTION``) is read -- the multi-model
  plan collections and the lexical mirror are out of scope;
- pagination follows the indexer's scroll idiom: ``offset`` = the last seen
  point id (``next_page_offset``), page size 256, until an empty page, the
  end of the document, or the character cap is reached (then the document is
  reported ``truncated``);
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

from rag import config
from rag.api import deps, settings
from rag.api.schemas import SearchRequest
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


def _effective_max_chars(max_chars) -> int:
    """The character cap of one document answer.

    A request value is clamped into [1, DOCUMENT_MAX_CHARS]; without one the
    cap itself is the effective limit.
    """
    cap = settings.DOCUMENT_MAX_CHARS
    if max_chars is None:
        return cap
    return max(1, min(int(max_chars), cap))


def _doc_filter(source: str, path: str, repo: str | None) -> dict:
    """Exact-match Qdrant filter: source + path (+ repo when given)."""
    must: list[dict] = [
        {"key": "source", "match": {"value": source}},
        {"key": "path", "match": {"value": path}},
    ]
    if repo:
        must.append({"key": "repo", "match": {"value": repo}})
    return {"must": must}


def _scroll_page(flt: dict, offset, page_size: int) -> tuple[list[dict], object]:
    """One scroll page: ``(points, next offset)``; 502 on a broken page.

    ``offset`` follows the Qdrant contract (the last seen point id, exclusive).
    A QdrantError becomes a redacted 502; a response without a ``points`` list
    is a malformed page and the same 502 -- an empty ``points`` list is a
    legal page (the document simply ended), not corruption.
    """
    try:
        res = deps.STORE.scroll(config.COLLECTION, flt=flt, limit=page_size,
                                with_payload=True, offset=offset)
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
                 max_chars=None) -> dict:
    """``POST /documents``: one indexed document, all its chunks joined.

    Not found is a 200 with ``found: false`` and a null document (the
    search-style empty answer, never a 404); an empty/blank source or path is
    a 400; a Qdrant failure or a malformed page is a 502.
    """
    source = (source or "").strip()
    path = (path or "").strip()
    repo = (repo or "").strip() or None
    if not source or not path:
        raise HTTPException(status_code=400, detail="source and path are required")
    cap = _effective_max_chars(max_chars)
    flt = _doc_filter(source, path, repo)
    chunks: list[dict] = []
    offset = None
    cap_reached = False
    while True:
        page, next_offset = _scroll_page(flt, offset, _PAGE_SIZE)
        chunks.extend(page)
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
    if not chunks:
        return {"found": False, "document": None}
    document = _build_document(chunks, cap, source, path, repo)
    if cap_reached and not document["truncated"]:
        document["truncated"] = True
    return {"found": True, "document": document}


def _graph_edges(repo: str, path: str, cap: int) -> list[dict]:
    """The link-graph edges of one git file: outgoing + incoming links.

    ``out`` are the links of the file itself, ``in`` the files of the same
    repo whose links contain this path. Sorted by (path, direction), capped
    at ``cap``. A missing or corrupted graph.json is an empty section, never
    an error (the same fail-safe policy as the search bonus).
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
    return entries[:cap]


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
    filter as ``/documents``). Not found is a 200 with empty sections. The
    graph section only fills for git documents; the similar section reuses
    ``services.search.run_search`` (fail-safe: its error lands in
    ``similar_error`` and never breaks the answer).
    """
    source = (source or "").strip()
    path = (path or "").strip()
    repo = (repo or "").strip() or None
    if not source or not path:
        raise HTTPException(status_code=400, detail="source and path are required")
    limit = max(1, min(int(limit), settings.DOCUMENT_RELATED_LIMIT_MAX))
    flt = _doc_filter(source, path, repo)
    page, _next = _scroll_page(flt, None, _RELATED_PROBE)
    if not page:
        return {"found": False, "graph": [], "similar": [], "similar_error": None}
    first = page[0].get("payload") or {}
    doc_repo = first.get("repo") or repo or ""
    graph = _graph_edges(doc_repo, path, settings.DOCUMENT_RELATED_LIMIT_MAX) \
        if source == "git" else []
    similar, similar_error = _similar_documents(
        first, source, doc_repo, path, limit, channel, principal)
    return {"found": True, "graph": graph, "similar": similar,
            "similar_error": similar_error}
