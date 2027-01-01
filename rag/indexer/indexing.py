"""The write path: document/file -> chunks -> embeddings -> upsert -> prune.

The order is deliberate everywhere: first ALL the embeddings and the upsert,
and only then the removal of the old chunks. On an embedding failure the file
stays in the index in its previous state, its state is not updated, and the
next wave will retry (content-addressed chunk ids: a retry does not spawn
duplicates).

Multi-model write (plan item 34): a document is chunked ONCE, then every
planned model entry embeds the same chunks with its own provider and the
prepared points are kept per entry; only when ALL entries embedded successfully
does anything get written -- one ``upsert_points`` batch per planned
collection. The chunk ids are content-addressed and model-independent, so the
same ids land in every collection; the orphan sweep walks every planned
collection and its deletes fan out over all of them in one call.
"""
from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import TYPE_CHECKING

from rag import events
from rag.chunking import chunk_point_id, chunk_text, get_encoding
from rag.indexer import models as embed_models
from rag.indexer import settings
from rag.indexer.files import read_file_chunks
from rag.indexer.store import delete_ids, qdrant, tenant_enabled, upsert_points
from rag.kb import kb_for
from rag.secrets import scrub_diagnostic, scrub_secrets

if TYPE_CHECKING:  # pragma: no cover - typing only
    from rag.indexer.models import ModelPlan

    from rag.indexer.sources.base import Doc, Source


def _embed_error_text(error: BaseException) -> str:
    """Sanitized diagnostic of an embedding failure (RAG-46): the provider
    error may carry an endpoint URL with credentials, so known-value masking
    is not enough - the formats are scrubbed before the truncation. A
    sanitization failure yields a safe code, never the raw text."""
    try:
        raw = f"{type(error).__name__}: {error}"
    except Exception:
        raw = "<exception with an unprintable message>"
    try:
        return scrub_diagnostic(raw)[:300]
    except Exception:
        return "message withheld (sanitization failed)"


def _journal_embed(source: str, path: str, chunks: int, started: float,
                   error: BaseException | None, model: str):
    """One embedding pass in the journal: source, path/key, chunk count, timing.

    ``model`` is the plan entry's model and one event is written per entry:
    the duration belongs to that entry's own embedding pass. With the default
    single-entry plan this is exactly the historical event (the entry model is
    ``config.EMBED_MODEL``). The error text is sanitized before it is stored
    (RAG-46); the journal scrubs every field again at write time.
    """
    events.append_event("indexing", {
        "type": "embed_index",
        "run_id": events.current_run(),
        "source": source,
        "path": path,
        "chunks": chunks,
        "model": model,
        "duration_ms": round((time.monotonic() - started) * 1000, 1),
        "ok": error is None,
        "error": _embed_error_text(error) if error else None,
    })


def git_blob_url(slug: str, commit: str, rel: str) -> str:
    """The browsable URL of a file at a commit (the payload url contract)."""
    return f"https://github.com/{slug}/blob/{commit}/{rel}"


def index_file(plan: "ModelPlan", slug: str, commit: str, rel: str, repo_dir: Path,
               branch: str = "", commit_ts: int = 0) -> list[str]:
    """Embed ALL chunks with EVERY planned model -> upsert -> caller prunes old IDs.

    Returns the new IDs; an exception means "nothing was touched in state",
    the file's old points stay in the index.

    The chunking pass runs once; then each plan entry embeds the same chunks
    with its own provider (batch of 8, per-entry dimension check) and the
    prepared points are kept separately per entry. Only when ALL entries
    embedded successfully does anything get written: on an embedding failure
    no collection is touched and the next wave retries.

    ``branch``/``commit_ts`` label the current points with the history fields
    (TB-63); they are written only when history indexing is enabled, so a
    default deployment keeps the payload byte-for-byte identical to 0.6.0.
    """
    fhash, chunks = read_file_chunks(repo_dir, rel)
    if fhash is None:
        return []
    enc = get_encoding()
    # one chunking pass, one embedding pass per entry: (entry, prepared)
    embedded: list[tuple[dict, list[tuple]]] = []
    for entry in plan.entries:
        prepared = []  # (id, text, vector, tokens)
        provider = plan.provider(entry["name"])
        embed_started = time.monotonic()
        try:
            for start in range(0, len(chunks), 8):
                batch = chunks[start:start + 8]
                vectors = list(provider.embed(batch))
                for vec, txt in zip(vectors, batch):
                    vec = [float(x) for x in vec]
                    if len(vec) != entry["dim"]:
                        raise RuntimeError(
                            f"model entry {entry['name']!r}: vector {len(vec)} "
                            f"!= dim {entry['dim']} — plan and provider diverged")
                    prepared.append((chunk_point_id(txt), txt, vec,
                                     len(enc.encode_ordinary(txt))))
        except Exception as e:
            _journal_embed("git", rel, len(chunks), embed_started, e,
                           model=entry["model"])
            raise
        _journal_embed("git", rel, len(chunks), embed_started, None,
                       model=entry["model"])
        embedded.append((entry, prepared))
    # all embeddings were obtained — we can write (every planned collection)
    for entry, prepared in embedded:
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
            upsert_points(points, collection=entry["collection"])
    return [pid for pid, _, _, _ in embedded[0][1]]


def index_document(plan: "ModelPlan", src: "Source", doc: "Doc") -> list[str]:
    """External document -> chunks -> embeddings per planned model -> upsert.

    The order is the same as git: chunk once, embed with every entry (batches
    of 8), then the write -- one batch per planned collection; an exception
    means "nothing was touched in the index", the document's old points remain.
    """
    # We scrub secrets before chunking — as on the git path: pages of an external site
    # and tracker cards may contain secret-like values (DSNs, keys,
    # curl -u). The hash in state.json is computed from the original text — the same pattern
    # as in read_file_chunks: changing the scrubber does not require re-grinding the corpus.
    text, scrubbed = scrub_secrets(doc.text)
    if scrubbed:
        print(f"[secret-scrub] {src.name}:{doc.id}: {scrubbed} values replaced with [REDACTED]", flush=True)
    chunks = chunk_text(text, f"{src.name}:{doc.id}")
    enc = get_encoding()
    # one chunking pass, one embedding pass per entry: (entry, prepared)
    embedded: list[tuple[dict, list[tuple]]] = []
    for entry in plan.entries:
        prepared = []  # (id, text, vector, tokens)
        provider = plan.provider(entry["name"])
        embed_started = time.monotonic()
        try:
            for start in range(0, len(chunks), 8):
                batch = chunks[start:start + 8]
                vectors = list(provider.embed(batch))
                for vec, txt in zip(vectors, batch):
                    vec = [float(x) for x in vec]
                    if len(vec) != entry["dim"]:
                        raise RuntimeError(
                            f"model entry {entry['name']!r}: vector {len(vec)} "
                            f"!= dim {entry['dim']} — plan and provider diverged")
                    prepared.append((chunk_point_id(txt), txt, vec,
                                     len(enc.encode_ordinary(txt))))
        except Exception as e:
            _journal_embed(src.name, doc.id, len(chunks), embed_started, e,
                           model=entry["model"])
            raise
        _journal_embed(src.name, doc.id, len(chunks), embed_started, None,
                       model=entry["model"])
        embedded.append((entry, prepared))
    # all embeddings were obtained — we can write (every planned collection)
    for entry, prepared in embedded:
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
                        # the source entity's update time (unix seconds), only
                        # when the connector reported it (Doc.updated_ts > 0):
                        # the payload of a date-less source stays byte-for-byte
                        # the same, like the git branch/commit_ts labels
                        **({"updated_ts": doc.updated_ts} if doc.updated_ts else {}),
                    },
                }
                for i, (pid, txt, vec, _tc) in enumerate(prepared[start:start + 8], start=start)
            ]
            upsert_points(points, collection=entry["collection"])
    return [pid for pid, _, _, _ in embedded[0][1]]


def sweep_orphans(slug: str, expected_ids: set[str], source: str = "",
                  plan: "ModelPlan | None" = None):
    """Removes the repo's points that are not in state (deleted files, secrets, filter resets).

    source is an extra payload.source filter: for external sources the slug can
    match (youtrack and youtrack-att are the same host), without this filter one
    source's sweep would remove the other's points. For git points source is always "git" — the filter is not needed.

    Multi-model write (plan item 34): with tenant isolation off the sweep walks
    EVERY planned collection. A stale id is collected once (the chunk ids are
    content-addressed and model-independent), and the single ``delete_ids``
    call fans the removal out to all planned collections -- deleting an id a
    collection never held is a no-op -- while the shared lexical mirror is
    cleaned once. ``plan`` defaults to the live ``active_models()`` plan for
    standalone callers; the sync loop passes the plan it already holds.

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
    # the collections this sweep must walk: the tenant pair of the source/repo
    # kb when the feature is on, otherwise every collection the model plan
    # schedules (the plan handed in, or the live config for standalone callers)
    kb = kb_for(settings.KB_MAP, settings.KB_DEFAULT, source or "git", slug)
    if tenant_enabled():
        from rag import tenant
        collections = [tenant.tenant_collection(kb)]
    elif plan is not None:
        collections = [e["collection"] for e in plan.entries]
    else:
        collections = [e["collection"] for e in embed_models.active_models()]
    stale: list[str] = []
    seen: set[str] = set()
    for collection in collections:
        offset = None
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
                # deduplicated across collections: the same content-addressed
                # id can be stale in more than one model collection
                if p["id"] not in expected_ids and p["id"] not in seen:
                    seen.add(p["id"])
                    stale.append(p["id"])
            offset = res.get("next_page_offset")
            if not offset:
                break
    if stale:
        print(f"[{slug}] sweep: removing {len(stale)} orphans", flush=True)
        if tenant_enabled():
            delete_ids(stale, kb=kb)
        else:
            # tenant off: delete_ids fans the removal out to every planned
            # collection and cleans the shared lexical mirror once
            delete_ids(stale)
