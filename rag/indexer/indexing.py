"""The write path: document/file -> chunks -> embeddings -> upsert -> prune.

The order is deliberate everywhere: first ALL the embeddings and the upsert,
and only then the removal of the old chunks. On an embedding failure the file
stays in the index in its previous state, its state is not updated, and the
next wave will retry (content-addressed chunk ids: a retry does not spawn
duplicates).
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import TYPE_CHECKING

from rag import config, events
from rag.chunking import chunk_point_id, chunk_text, get_encoding
from rag.indexer import settings
from rag.indexer.files import read_file_chunks
from rag.indexer.settings import COLLECTION, DIM
from rag.indexer.store import delete_ids, qdrant, tenant_enabled, upsert_points
from rag.kb import kb_for
from rag.secrets import scrub_secrets

if TYPE_CHECKING:  # pragma: no cover - typing only, fastembed is an image dependency
    from fastembed import TextEmbedding

    from rag.indexer.sources.base import Doc, Source


def _journal_embed(source: str, path: str, chunks: int, started: float,
                   error: BaseException | None):
    """One MiniLM call in the journal: source, path/key, chunk count, timing."""
    events.append_event("indexing", {
        "type": "embed_index",
        "run_id": events.current_run(),
        "source": source,
        "path": path,
        "chunks": chunks,
        "model": config.EMBED_MODEL,
        "duration_ms": round((time.monotonic() - started) * 1000, 1),
        "ok": error is None,
        "error": str(error)[:300] if error else None,
    })


def git_blob_url(slug: str, commit: str, rel: str) -> str:
    """The browsable URL of a file at a commit (the payload url contract)."""
    return f"https://github.com/{slug}/blob/{commit}/{rel}"


def index_file(model: "TextEmbedding", slug: str, commit: str, rel: str, repo_dir: Path,
               branch: str = "", commit_ts: int = 0) -> list[str]:
    """Embed ALL chunks -> upsert -> only then remove the old IDs.

    Returns the new IDs; an exception means "nothing was touched in state",
    the file's old points stay in the index.

    ``branch``/``commit_ts`` label the current points with the history fields
    (TB-63); they are written only when history indexing is enabled, so a
    default deployment keeps the payload byte-for-byte identical to 0.6.0.
    """
    fhash, chunks = read_file_chunks(repo_dir, rel)
    if fhash is None:
        return []
    prepared = []  # (id, text, vector, tokens)
    enc = get_encoding()
    embed_started = time.monotonic()
    try:
        for start in range(0, len(chunks), 8):
            batch = chunks[start:start + 8]
            vectors = list(model.embed(batch))
            for vec, txt in zip(vectors, batch):
                vec = [float(x) for x in vec]
                if len(vec) != DIM:
                    raise RuntimeError(f"vector {len(vec)} != EMBED_DIM {DIM} — model and config diverged")
                prepared.append((chunk_point_id(txt), txt, vec, len(enc.encode_ordinary(txt))))
    except Exception as e:
        _journal_embed("git", rel, len(chunks), embed_started, e)
        raise
    _journal_embed("git", rel, len(chunks), embed_started, None)
    # all embeddings were obtained — we can write
    for start in range(0, len(prepared), 8):
        points = []
        for i, (pid, txt, vec, _tc) in enumerate(prepared[start:start + 8], start=start):
            payload = {
                "kind": "code",
                "source": "git",
                "repo": slug,
                # knowledge base (plan item 23): resolved from RAG_KB_MAP
                "kb": kb_for(settings.KB_MAP, settings.KB_DEFAULT, "git", slug),
                "path": rel,
                "url": git_blob_url(slug, commit, rel),
                "commit": commit,
                "hash": hashlib.sha256(txt.encode("utf-8", errors="ignore")).hexdigest(),
                "chunk": i,
                "title": rel,
                "text": txt[:8000],
                # token count in the stored text — the API computes the budget by it
                "token_count": len(enc.encode_ordinary(txt[:8000])),
            }
            if settings.HISTORY_ENABLED:
                # history labels (TB-63): opt-in, so the default payload is unchanged
                if branch:
                    payload["branch"] = branch
                if commit_ts:
                    payload["commit_ts"] = commit_ts
            points.append({"id": pid, "vector": vec, "payload": payload})
        upsert_points(points)
    return [pid for pid, _, _, _ in prepared]


def index_document(model: "TextEmbedding", src: "Source", doc: "Doc") -> list[str]:
    """External document -> chunks -> embeddings in batches of 8 -> upsert.

    The order is the same as git: first all the embeddings, then the write; an exception means
    "nothing was touched in the index", the document's old points remain.
    """
    # We scrub secrets before chunking — as on the git path: pages of an external site
    # and tracker cards may contain secret-like values (DSNs, keys,
    # curl -u). The hash in state.json is computed from the original text — the same pattern
    # as in read_file_chunks: changing the scrubber does not require re-grinding the corpus.
    text, scrubbed = scrub_secrets(doc.text)
    if scrubbed:
        print(f"[secret-scrub] {src.name}:{doc.id}: {scrubbed} values replaced with [REDACTED]", flush=True)
    chunks = chunk_text(text, f"{src.name}:{doc.id}")
    prepared = []  # (id, text, vector, tokens)
    enc = get_encoding()
    embed_started = time.monotonic()
    try:
        for start in range(0, len(chunks), 8):
            batch = chunks[start:start + 8]
            vectors = list(model.embed(batch))
            for vec, txt in zip(vectors, batch):
                vec = [float(x) for x in vec]
                if len(vec) != DIM:
                    raise RuntimeError(f"vector {len(vec)} != EMBED_DIM {DIM} — model and config diverged")
                prepared.append((chunk_point_id(txt), txt, vec, len(enc.encode_ordinary(txt))))
    except Exception as e:
        _journal_embed(src.name, doc.id, len(chunks), embed_started, e)
        raise
    _journal_embed(src.name, doc.id, len(chunks), embed_started, None)
    for start in range(0, len(prepared), 8):
        points = [
            {
                "id": pid,
                "vector": vec,
                "payload": {
                    "kind": doc.kind,
                    "source": src.name,
                    # repo is kept for filter compatibility: for external ones — the source slug
                    "repo": src.slug,
                    # knowledge base (plan item 23): resolved from RAG_KB_MAP
                    "kb": kb_for(settings.KB_MAP, settings.KB_DEFAULT, src.name, src.slug),
                    "space": doc.space,
                    "path": doc.id,
                    "url": doc.url,
                    "commit": "",  # external sources have no commit
                    "hash": hashlib.sha256(txt.encode("utf-8", errors="ignore")).hexdigest(),
                    "chunk": i,
                    "title": doc.title[:2000],
                    "text": txt[:8000],
                    "token_count": len(enc.encode_ordinary(txt[:8000])),
                    "meta": doc.meta,
                },
            }
            for i, (pid, txt, vec, _tc) in enumerate(prepared[start:start + 8], start=start)
        ]
        upsert_points(points)
    return [pid for pid, _, _, _ in prepared]


def sweep_orphans(slug: str, expected_ids: set[str], source: str = ""):
    """Removes the repo's points that are not in state (deleted files, secrets, filter resets).

    source is an extra payload.source filter: for external sources the slug can
    match (youtrack and youtrack-att are the same host), without this filter one
    source's sweep would remove the other's points. For git points source is always "git" — the filter is not needed.

    Tenant isolation (ADR-0001): the sweep runs over the tenant dense
    collection of the kb the source/repo pair resolves to -- the same resolution
    the write path stamps -- and the deletes are routed to that pair. Feature
    off: exactly the historical single-collection sweep.
    """
    must = [{"key": "repo", "match": {"value": slug}}]
    if source:
        must.append({"key": "source", "match": {"value": source}})
    # history points (TB-63) are never orphans of the current state: they are
    # managed by the retention pass in rag.indexer.history, not by this sweep.
    # Points without the is_history field (everything indexed before TB-63)
    # pass the must_not clause and are swept as before.
    flt = {
        "must": must,
        "must_not": [{"key": "is_history", "match": {"value": True}}],
    }
    # the kb this source/repo pair was (and will be) stamped with
    kb = kb_for(settings.KB_MAP, settings.KB_DEFAULT, source or "git", slug)
    collection = COLLECTION
    if tenant_enabled():
        from rag import tenant
        collection = tenant.tenant_collection(kb)
    stale, offset = [], None
    while True:
        body = {
            "filter": flt,
            "limit": 256,
            "with_payload": False,
        }
        if offset:
            body["offset"] = offset
        res = qdrant(f"/collections/{collection}/points/scroll", "POST", body).get("result", {})
        for p in res.get("points", []):
            if p["id"] not in expected_ids:
                stale.append(p["id"])
        offset = res.get("next_page_offset")
        if not offset:
            break
    if stale:
        print(f"[{slug}] sweep: removing {len(stale)} orphans", flush=True)
        if tenant_enabled():
            delete_ids(stale, kb=kb)
        else:
            delete_ids(stale)
