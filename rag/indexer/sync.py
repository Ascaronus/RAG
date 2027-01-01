"""Per-cycle orchestration: git repos, external sources, cleanup, reconciliation.

One cycle = ``sync_all``: ensure the lexical channel, sync every configured
repository, sync every enabled external source, drop the state of repositories
removed from the config, reconcile the lexical channels. Every step is wrapped
so that one failing source never stops the others; the state is saved after
each step batch.

Every entry point receives the resolved ``ModelPlan`` (plan item 34: one
entry per planned collection) and hands it to the write path, the sweeps and
the history job; the plan is built once at startup (``rag.indexer.main``).

Blue-Green indexing (phase 3, ``RAG_BLUEGREEN``): a ``full: true`` trigger
runs as a build cycle -- the plan entries are temporarily redirected onto
fresh ``__vN`` physical collections, the normal full sync fills them, and one
atomic alias batch commits the whole switch (or ``fail_cycle`` + state restore
on error). A ``bg_rollback`` trigger switches the aliases back to the previous
committed versions and restores the indexer state from ``state.prev.json``.
With the flag off every path below is the historical one, byte-for-byte.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import TYPE_CHECKING

from rag import events
from rag.chunking import CHUNKER_VERSION, indexable
from rag.graph import build_graph, extract_links
from rag.indexer import claims, history, settings
from rag.indexer.dedup import (content_fingerprint, find_live_original,
                               find_original, live_fingerprints)
from rag.indexer.graph_store import update_repo_graph
from rag.indexer.indexing import git_blob_url, index_document, index_file, sweep_orphans
from rag.indexer.settings import DEDUP_ENABLED, MAX_FILE_KB, RAG_REPOS, REPOS_DIR
from rag.indexer.sources import create_source, source_names
from rag.indexer.sources.gitops import commit_timestamp, git, sync_repo
from rag.indexer.state import mark_attempt, mark_result, save_state, state_path
from rag.indexer.store import (delete_ids, ensure_lex_collection, lex_reconcile,
                               tenant_enabled)
from rag.kb import kb_for
from rag.secrets import scrub_diagnostic


def _delete_ids_routed(ids: list[str], source: str, slug: str):
    """``delete_ids`` with the tenant pair routed by the source/repo kb.

    Tenant isolation (ADR-0001): the kb is resolved with the same ``kb_for()``
    the write path stamps, so the deletes land in the pair the points were
    written to. Feature off (the default): the plain historical call.
    """
    if not ids:
        return
    if tenant_enabled():
        delete_ids(ids, kb=kb_for(settings.KB_MAP, settings.KB_DEFAULT, source, slug))
    else:
        delete_ids(ids)


def _ensure_lex_collections():
    """Lexical mirrors to ensure this cycle.

    Feature off: the single configured ``LEX_COLLECTION`` (historical call).
    Feature on: every planned tenant mirror -- the shared one is not touched.
    """
    if tenant_enabled():
        from rag.indexer.store import planned_tenant_pairs
        for _kb, _dense, lex in planned_tenant_pairs():
            ensure_lex_collection(lex)
    else:
        ensure_lex_collection()

if TYPE_CHECKING:  # pragma: no cover - typing only
    from rag.indexer.models import ModelPlan

    from rag.indexer.sources.base import Source


def _indexer_secret_values() -> tuple[str, ...]:
    """Known secret values of THIS process (the indexer): the git token.

    Known-value redaction is per-service (RAG-46): the indexer's secrets are
    never handed to the API for masking - only the shared format recognition
    in rag.secrets travels between the services.
    """
    tok = str(settings.GITHUB_TOKEN or "")
    return (tok,) if len(tok) >= 4 else ()


def _safe_message(e: BaseException, limit: int = 300) -> str:
    """The ONE sanitized diagnostic message of a failure (RAG-46).

    Computed once per except block and used for every sink (state record,
    journal event, ack, stdout), so a leak cannot differ between sinks and
    the original exception is never re-printed anywhere else. The exception
    type travels with the message, so the operation stays understandable;
    known values are masked first, then the secret-like formats; the
    truncation happens AFTER scrubbing, so a cut never leaves a secret
    fragment behind. A sanitization failure yields a safe code, never the
    raw text.
    """
    try:
        raw = f"{type(e).__name__}: {e}"
    except Exception:
        raw = "<exception with an unprintable message>"
    try:
        return scrub_diagnostic(raw, _indexer_secret_values())[:limit]
    except Exception:
        return "message withheld (sanitization failed)"


def _safe_ident(value: object, limit: int = 200) -> str:
    """A document id / source key as it may appear in a diagnostic line."""
    try:
        return scrub_diagnostic(str(value))[:limit]
    except Exception:
        return "[REDACTED]"


def _journal_error(operation: str, message: str, source: str | None = None):
    """One error event. ``message`` is the sanitized text from
    ``_safe_message`` (computed once, shared with the other sinks); it is
    scrubbed again defensively and truncated AFTER scrubbing (RAG-46)."""
    try:
        safe = scrub_diagnostic(str(message))[:300]
    except Exception:
        safe = "message withheld (sanitization failed)"
    events.append_event("indexing", {
        "type": "error",
        "component": "indexer",
        "operation": operation,
        "source": source,
        "message": safe,
        "run_id": events.current_run(),
    })


def _journal_upsert(op: str, source: str, path: str, chunks: int,
                    title: str = "", url: str = ""):
    """One indexed document: "added" (new path) or "updated" (replaced).

    Unchanged documents are never upserted, so they never reach the journal
    (TB-55: the "recent additions" view shows added/updated only). Title and
    url travel with the event so the "recent additions" view is self-contained:
    source, heading, path/key, chunk count, link and time are all there, so
    rendering one row needs no lookup into the index.
    """
    events.append_event("indexing", {
        "type": "doc_upsert",
        "run_id": events.current_run(),
        "op": op,
        "source": source,
        "path": path,
        "chunks": chunks,
        # the title is a display heading, not content: capped so one long
        # source heading cannot bloat the journal; url is null when the
        # source has none (readers must not invent a link)
        "title": (title or "")[:300],
        "url": url or None,
    })


def _journal_duplicate(source: str, path: str, duplicate_of: str):
    """Content duplicate (item 35): the normalized text is already indexed
    under another (key, path); this copy was NOT embedded and stays out of the
    index. ``duplicate_of`` is the ``"<key>/<path>"`` reference of the original
    (e.g. ``"owner/repo/a.py"``, ``"youtrack:host/ISSUE-42"``).
    """
    events.append_event("indexing", {
        "type": "doc_duplicate",
        "run_id": events.current_run(),
        "source": source,
        "path": path,
        "duplicate_of": duplicate_of,
    })


def _journal_progress(phase: str, processed: int, added: int, updated: int,
                      skipped: int, errors: int, total: int | None,
                      duration_ms: int | None = None):
    """Progress of the current cycle. ``total`` is null when the volume of work
    was not known up front (external document streams) — no percentage is invented.

    ``duration_ms`` (int, wall milliseconds) is carried by the TERMINAL progress
    event of a source only: the write that happens after the source's last
    document is processed. Mid-cycle batch and pause events keep the historical
    shape without the field. A source whose cycle crashed with an exception
    never reaches the terminal write, so its journal carries no duration: a
    missing measurement is never reported as zero.
    """
    event = {
        "type": "run_progress",
        "run_id": events.current_run(),
        "phase": phase,
        "processed": processed,
        "added": added,
        "updated": updated,
        "skipped": skipped,
        "errors": errors,
        "total": total,
    }
    if duration_ms is not None:
        event["duration_ms"] = duration_ms
    events.append_event("indexing", event)


def _flush_graph(slug: str, commit: str, links: dict[str, set[str]]):
    """Persist the repo's link graph (plan item 41). Best effort: the graph is
    a search-side bonus, so a write failure is journalled and printed but never
    breaks the sync cycle."""
    try:
        update_repo_graph(slug, commit, build_graph(links))
    except Exception as e:
        msg = _safe_message(e)
        _journal_error("graph_update", msg, source=slug)
        print(f"[{slug}] graph update failed (search bonus unaffected): {msg}",
              flush=True)


def _distrib_claim(key: str) -> bool:
    """Distributed-mode gate (plan item 46): may this worker process ``key``?

    Always True when DISTRIBUTED_ENABLED is off (the single-worker behaviour
    is untouched). Otherwise acquires the claim via ``claims.try_claim``; a
    claim held by another worker skips the source in this cycle (logged as
    ``[distrib] skip``). Claim IO never raises: a failure inside claims.py
    means "skip this source", not a broken cycle.
    """
    if not settings.DISTRIBUTED_ENABLED:
        return True
    if claims.try_claim(key, settings.WORKER_ID, settings.CLAIM_TTL_SEC):
        return True
    owner = claims.claim_owner(key) or "?"
    print(f"[distrib] skip {key}: claimed by {owner}", flush=True)
    return False


def sync_repo_index(plan: "ModelPlan", state: dict, slug: str):
    # cycle duration boundary (metrics): the terminal run_progress event of
    # this source carries the wall time of the whole sync phase
    started = time.monotonic()
    # control plane (TB-55): pause is checked between files, not only between
    # cycles: a paused cycle stops at a saved batch boundary
    from rag import control
    repo_dir = REPOS_DIR / slug.replace("/", "__")
    mark_attempt(state, slug)
    try:
        branch, commit = sync_repo(slug)
    except Exception as e:
        # the safe message is computed ONCE and feeds every sink (state,
        # journal, stdout); the raw exception is never printed again (RAG-46)
        msg = _safe_message(e)
        mark_result(state, slug, "error", msg)
        save_state(state)
        _journal_error("git_sync", msg, source=slug)
        print(f"[{slug}] git: {msg}", flush=True)
        return
    st = state.setdefault(slug, {"commit": "", "files": {}, "failed": {}, "stats": {}})
    prev_files = st.get("files", {})
    # history labels (TB-63): index_file writes them onto current points only
    # when the feature is on; a failing date query must not break the cycle
    try:
        commit_ts = commit_timestamp(repo_dir, commit)
    except Exception:
        commit_ts = 0
    # link graph (plan item 41): a moved commit means the whole tree may carry
    # different links, so every tracked file is re-extracted (see below)
    prev_commit = st.get("commit", "")
    commit_changed = bool(prev_commit) and prev_commit != commit

    # walk the whole tree by content hash — git-diff is no longer the source of truth
    tracked: dict[str, str] = {}
    # dedup keys (item 35) of the change candidates only: unchanged files are
    # never re-scored, so their fingerprint is not needed this cycle
    fingerprints: dict[str, str] = {}
    # links per changed file, extracted from the bytes the walk already reads
    file_links: dict[str, set[str]] = {}
    for rel in git(repo_dir, "ls-files").splitlines():
        if not indexable(rel):
            continue
        fp = repo_dir / rel
        try:
            if fp.stat().st_size > MAX_FILE_KB * 1024:
                continue
            raw = fp.read_bytes()
            h = hashlib.sha256(raw).hexdigest()
            tracked[rel] = h
            prev_rec = prev_files.get(rel) or {}
            changed_file = (prev_rec.get("hash") != h
                            or prev_rec.get("chunker") != CHUNKER_VERSION)
            if DEDUP_ENABLED and changed_file:
                # fingerprint of the ORIGINAL text (same contract as the state
                # hash): the scrubber does not participate in the dedup key
                fingerprints[rel] = content_fingerprint(raw.decode("utf-8", errors="ignore"))
            if changed_file or commit_changed:
                # link graph (plan item 41): extract_links is a cheap regex over
                # the bytes this walk already read - no second file read and no
                # impact on the embedding path
                file_links[rel] = set(
                    extract_links(raw.decode("utf-8", errors="ignore"), rel))
        except OSError:
            continue

    stale_files = [p for p in prev_files if p not in tracked]
    # the source of truth is the content hash plus the chunker version: if the chunker
    # changed, the content is the same but the chunks are different, so the file counts as changed again
    changed = [
        p
        for p, h in tracked.items()
        if prev_files.get(p, {}).get("hash") != h
        or prev_files.get(p, {}).get("chunker") != CHUNKER_VERSION
    ]
    # dedup repair gate (RAG-7): state written before the promotion fix can
    # carry ``duplicate_of`` records whose original is already gone (deleted in
    # an older cycle or replaced by a new text). Such a record must NOT let
    # this cycle exit early: the promotion pass below re-indexes (or re-binds)
    # the copy even when no file hash changed — a restart heals the dangling
    # reference on its own, without a manual full reindex.
    needs_dedup_repair = False
    if DEDUP_ENABLED and st.get("commit") == commit and not stale_files and not changed:
        dups_before = {p: rec for p, rec in prev_files.items()
                       if isinstance(rec, dict) and rec.get("duplicate_of")}
        if dups_before:
            live_before = live_fingerprints(state)
            needs_dedup_repair = any(rec.get("csum") not in live_before
                                     for rec in dups_before.values())
    if st.get("commit") == commit and not stale_files and not changed and not needs_dedup_repair:
        # a check without changes is a success: it updates last_success_at (TB-55)
        mark_result(state, slug, "ok")
        save_state(state)
        return
    print(
        f"[{slug}] commit {commit[:8]}: files {len(tracked)}, reindexing {len(changed)}, "
        f"removing {len(stale_files)}",
        flush=True,
    )

    done = 0
    cycle_failures = 0
    added_count = 0
    updated_count = 0
    duplicate_count = 0
    # links of the files that were actually indexed this cycle (plan item 41):
    # only successful index_file results reach the graph, so a failed file does
    # not leave a link to a point that is not in the index
    indexed_links: dict[str, set[str]] = {}
    for p in changed:
        if control.is_paused():
            # a paused cycle stops at a saved batch boundary: the progress made
            # is kept, the next cycle resumes from it (TB-55). mark_result goes
            # before save_state so the partial attempt itself reaches the disk.
            mark_result(state, slug, "partial", "paused mid-cycle")
            save_state(state)
            # the graph is flushed at the pause boundary too: files indexed
            # before the pause may already be recorded in state, and the next
            # cycle would not re-extract them (plan item 41)
            _flush_graph(slug, commit, indexed_links)
            _journal_progress(slug, done, added_count, updated_count,
                              len(tracked) - len(changed), cycle_failures,
                              len(changed) + len(stale_files))
            print(f"[{slug}] paused mid-cycle at {done}/{len(changed)}: state saved", flush=True)
            return
        # content dedup (item 35): identical normalized text already indexed
        # under another (key, path) — this copy is flagged and NOT embedded
        if DEDUP_ENABLED:
            csum = fingerprints.get(p)
            dup_of = find_original(state, slug, p, csum) if csum else None
            if dup_of:
                old_ids = prev_files.get(p, {}).get("ids", [])
                if old_ids:
                    _delete_ids_routed(old_ids, "git", slug)
                st["files"][p] = {
                    "hash": tracked[p],
                    "csum": csum,
                    "chunker": CHUNKER_VERSION,
                    "chunks": 0,
                    "ids": [],
                    "duplicate_of": dup_of,
                }
                st.get("failed", {}).pop(p, None)
                duplicate_count += 1
                done += 1
                _journal_duplicate("git", p, dup_of)
                print(f"[{slug}] {p}: duplicate of {dup_of} — not indexed", flush=True)
                continue
        try:
            new_ids = index_file(plan, slug, commit, p, repo_dir,
                                 branch=branch, commit_ts=commit_ts)
        except Exception as e:
            msg = _safe_message(e)
            cycle_failures += 1
            failed = st.setdefault("failed", {})
            rec = failed.setdefault(p, {"count": 0})
            rec["count"] += 1
            rec["last_error"] = msg
            print(f"[{slug}] {_safe_ident(p)}: failure #{rec['count']} (old points intact): {msg}", flush=True)
            save_state(state)
            continue
        op = "updated" if p in prev_files else "added"
        if op == "added":
            added_count += 1
        else:
            updated_count += 1
        old_ids = prev_files.get(p, {}).get("ids", [])
        dropped = [i for i in old_ids if i not in set(new_ids)]
        if dropped:
            _delete_ids_routed(dropped, "git", slug)
        rec = {
            "hash": tracked[p],
            "chunker": CHUNKER_VERSION,
            "chunks": len(new_ids),
            "ids": new_ids,
        }
        if DEDUP_ENABLED and p in fingerprints:
            rec["csum"] = fingerprints[p]  # the dedup key for the NEXT documents
        st["files"][p] = rec
        st.get("failed", {}).pop(p, None)
        _journal_upsert(op, "git", p, len(new_ids),
                        title=p, url=git_blob_url(slug, commit, p))
        # link graph (plan item 41): the file is indexed - keep its links for
        # the graph flush at the end of the cycle
        if p in file_links:
            indexed_links[p] = file_links[p]
        # progress is written in batches: the re-chunking cycle is long, a container restart
        # must not reset what is already done. We count the files processed in this cycle:
        # len(st["files"]) with an already loaded state is constant and % never gives 0
        done += 1
        if done % 25 == 0:
            save_state(state)
            # the graph is flushed at the same batch boundaries as the state:
            # a container restart mid-cycle must not leave indexed files
            # without links (plan item 41)
            _flush_graph(slug, commit, indexed_links)
            print(f"[{slug}] progress {done}/{len(changed)}", flush=True)
            _journal_progress(slug, done, added_count, updated_count,
                              len(tracked) - len(changed), cycle_failures,
                              len(changed) + len(stale_files))

    # deleted / no-longer-indexable files: we clean their points after the main wave
    for p in stale_files:
        _delete_ids_routed(prev_files[p].get("ids", []), "git", slug)
        st["files"].pop(p, None)
        # link graph (plan item 41): a deleted file must not keep outgoing
        # links; an empty list replaces the old ones in the same-commit merge
        indexed_links[p] = set()

    # dedup promotion (RAG-7): a duplicate whose original is gone (deleted from
    # the tree above) or was replaced (its reindex above recorded a different
    # fingerprint) must not stay unindexed forever. Re-check every duplicate
    # record against the post-cycle state and either re-bind it to a live
    # original — a copy promoted moments ago in this same pass, the
    # deterministic rule being the sorted path order — or PROMOTE it: index the
    # file under its own metadata (hash, chunker, chunks, ids, csum, no
    # duplicate_of).
    # ORDER IS CRITICAL: chunk ids are content-addressed, so the original's
    # points left the index BEFORE this pass (stale cleanup above / dropped ids
    # in the main loop) — the reverse order would erase the fresh points of the
    # promoted copy with the delete of the identical ids.
    promoted = 0
    if DEDUP_ENABLED:
        dups = {p: rec for p, rec in st["files"].items()
                if isinstance(rec, dict) and rec.get("duplicate_of")}
        if dups:
            # snapshot AFTER the stale cleanup: a duplicate whose csum is
            # absent from it has no live original anywhere in the state
            live = live_fingerprints(state)
            candidates = sorted(p for p, rec in dups.items()
                                if rec.get("csum") not in live)
            for p in candidates:
                rec = st["files"][p]
                live_ref = find_live_original(state, slug, p, rec.get("csum"))
                if live_ref:
                    # another copy was promoted earlier in this pass: re-bind
                    # to it instead of writing the shared ids again
                    rec["duplicate_of"] = live_ref
                    _journal_duplicate("git", p, live_ref)
                    print(f"[{slug}] {p}: duplicate re-bound to {live_ref}", flush=True)
                    continue
                try:
                    new_ids = index_file(plan, slug, commit, p, repo_dir,
                                         branch=branch, commit_ts=commit_ts)
                except Exception as e:
                    # deferred promotion: the record keeps its dangling
                    # reference and the next cycle retries it (the original's
                    # points are already gone — there is nothing to roll back)
                    msg = _safe_message(e)
                    cycle_failures += 1
                    failed = st.setdefault("failed", {})
                    frec = failed.setdefault(p, {"count": 0})
                    frec["count"] += 1
                    frec["last_error"] = msg
                    print(f"[{slug}] {_safe_ident(p)}: promotion failure #{frec['count']}: {msg}", flush=True)
                    save_state(state)
                    continue
                # the copy is indexed under its OWN metadata; the file is
                # unchanged this cycle, so the recorded fingerprint still
                # describes the bytes index_file just read
                new_rec = {
                    "hash": tracked[p],
                    "chunker": CHUNKER_VERSION,
                    "chunks": len(new_ids),
                    "ids": new_ids,
                }
                if rec.get("csum"):
                    new_rec["csum"] = rec["csum"]
                st["files"][p] = new_rec
                st.get("failed", {}).pop(p, None)
                promoted += 1
                updated_count += 1
                _journal_upsert("updated", "git", p, len(new_ids),
                                title=p, url=git_blob_url(slug, commit, p))
                # link graph (plan item 41): the file is indexed now — its
                # links join the graph when this cycle had extracted them
                if p in file_links:
                    indexed_links[p] = file_links[p]
                print(f"[{slug}] {p}: promoted duplicate — indexed as original", flush=True)

    expected = {i for f in st["files"].values() for i in f.get("ids", [])}
    sweep_orphans(slug, expected, plan=plan)

    st["commit"] = commit  # informational: a file failure does not affect correctness
    st["stats"] = {
        "documents": len(st["files"]),
        "chunks": sum(f.get("chunks", 0) for f in st["files"].values()),
        "skipped_unchanged": len(tracked) - len(changed),
        "failed_files": len(st.get("failed", {})),
        "duplicates": duplicate_count,
    }
    # per-file failures do not fail the cycle, but they are not a full success
    # either: "partial" updates the attempt only, never last_success_at (TB-55)
    mark_result(state, slug, "partial" if cycle_failures else "ok",
                f"{cycle_failures} file(s) failed in this cycle" if cycle_failures else None)
    _journal_progress(slug, len(changed) + len(stale_files) + promoted,
                      added_count, updated_count,
                      len(tracked) - len(changed), cycle_failures,
                      len(changed) + len(stale_files) + promoted,
                      duration_ms=int((time.monotonic() - started) * 1000))
    # link graph (plan item 41): persist the cycle's links before the state is
    # committed, so the graph and state.json never diverge on a restart
    _flush_graph(slug, commit, indexed_links)
    save_state(state)


def sync_source_index(plan: "ModelPlan", state: dict, src: "Source"):
    """One external source per cycle: sync -> documents -> embed/upsert -> prune.

    The scheme is the same as git: sha256 of the document content, embed -> upsert -> delete;
    there are no deletions of vanished documents until the document walk completes successfully
    (a network error halfway — the points are intact, their state is not touched).
    """
    # cycle duration boundary (metrics): the terminal run_progress event of
    # this source carries the wall time of the whole sync phase
    started = time.monotonic()
    # control plane (TB-55): pause is checked between documents, not only
    # between sources: a paused walk stops at a saved batch boundary
    from rag import control
    key = f"{src.name}:{src.slug}"
    mark_attempt(state, key)
    try:
        src.sync()
    except Exception as e:
        msg = _safe_message(e)
        mark_result(state, key, "error", msg)
        save_state(state)
        _journal_error("source_sync", msg, source=key)
        print(f"[{key}] sync failed (skipping this source in this cycle): {msg}", flush=True)
        return
    st = state.setdefault(key, {"commit": "", "files": {}, "failed": {}, "stats": {}})
    prev_files = st.get("files", {})

    seen: set[str] = set()
    skipped = 0
    complete = False
    paused = False
    interrupted: str | None = None
    cycle_failures = 0
    added_count = 0
    updated_count = 0
    duplicate_count = 0
    try:
        for doc in src.documents():
            if control.is_paused():
                # a paused walk stops at a saved batch boundary: complete stays
                # False, so this cycle prunes and sweeps nothing (TB-55)
                paused = True
                break
            seen.add(doc.id)
            dhash = hashlib.sha256(doc.text.encode("utf-8", errors="ignore")).hexdigest()
            prev = prev_files.get(doc.id, {})
            if prev.get("hash") == dhash and prev.get("chunker") == CHUNKER_VERSION:
                skipped += 1
                continue
            # content dedup (item 35): identical normalized text already
            # indexed under another (key, path) — flagged, NOT embedded
            csum = content_fingerprint(doc.text) if DEDUP_ENABLED else ""
            if DEDUP_ENABLED:
                dup_of = find_original(state, key, doc.id, csum)
                if dup_of:
                    old_ids = prev.get("ids", [])
                    if old_ids:
                        _delete_ids_routed(old_ids, src.name, src.slug)
                    st["files"][doc.id] = {
                        "hash": dhash,
                        "csum": csum,
                        "chunker": CHUNKER_VERSION,
                        "chunks": 0,
                        "ids": [],
                        "duplicate_of": dup_of,
                    }
                    st.get("failed", {}).pop(doc.id, None)
                    duplicate_count += 1
                    _journal_duplicate(src.name, doc.id, dup_of)
                    print(f"[{key}] {doc.id}: duplicate of {dup_of} — not indexed", flush=True)
                    continue
            try:
                new_ids = index_document(plan, src, doc)
            except Exception as e:
                msg = _safe_message(e)
                cycle_failures += 1
                failed = st.setdefault("failed", {})
                rec = failed.setdefault(doc.id, {"count": 0})
                rec["count"] += 1
                rec["last_error"] = msg
                print(f"[{key}] {_safe_ident(doc.id)}: failure #{rec['count']} (old points intact): {msg}", flush=True)
                save_state(state)
                continue
            op = "updated" if doc.id in prev_files else "added"
            if op == "added":
                added_count += 1
            else:
                updated_count += 1
            old_ids = prev_files.get(doc.id, {}).get("ids", [])
            dropped = [i for i in old_ids if i not in set(new_ids)]
            if dropped:
                _delete_ids_routed(dropped, src.name, src.slug)
            rec = {
                "hash": dhash,
                "chunker": CHUNKER_VERSION,
                "chunks": len(new_ids),
                "ids": new_ids,
            }
            if DEDUP_ENABLED:
                rec["csum"] = csum  # the dedup key for the NEXT documents
            st["files"][doc.id] = rec
            st.get("failed", {}).pop(doc.id, None)
            _journal_upsert(op, src.name, doc.id, len(new_ids),
                            title=doc.title, url=doc.url)
        # a paused break must leave complete False: prune and sweep are then
        # skipped and the next cycle re-walks the whole stream
        complete = not paused
    except Exception as e:
        interrupted = _safe_message(e)
        _journal_error("documents", interrupted, source=key)
        print(f"[{key}] documents() interrupted: {interrupted} — no prune or sweep in this cycle", flush=True)

    # empty-cycle guard (RAG-72): for protected sources (trackers) a COMPLETED
    # walk that saw zero documents while the state still holds records means a
    # scope/token/API anomaly — not "the source emptied". Pruning there would
    # silently wipe the indexed coverage (the stage's RAG-* regression) and is
    # not easily reversible: keep every point and every state record, mark the
    # result partial and log loudly. Unprotected sources keep the "emptied ->
    # cleaned" contract (see test_last_copy_vanished_leaves_clean_state).
    if (complete and not seen and prev_files
            and getattr(src, "empty_cycle_protected", False)):
        reason = (f"completed walk returned 0 documents while the state holds "
                  f"{len(prev_files)} record(s) — scope/token/API anomaly "
                  f"suspected; prune and sweep skipped, coverage kept")
        print(f"[{key}] WARNING: {reason}", flush=True)
        _journal_error("empty_cycle_guard", reason, source=key)
        mark_result(state, key, "partial", reason)
        save_state(state)
        return

    if complete:
        # vanished documents (closed/deleted in the source) — we clean them after the main wave
        for p in [p for p in prev_files if p not in seen]:
            _delete_ids_routed(prev_files[p].get("ids", []), src.name, src.slug)
            st["files"].pop(p, None)

        # dedup promotion (RAG-7): a duplicate whose original vanished (cleaned
        # up above) or was replaced earlier must not stay unindexed forever.
        # Re-check every duplicate record against the post-cycle state and
        # either re-bind it to a live original (a copy promoted moments ago in
        # this same pass — the deterministic rule is the sorted doc-id order)
        # or PROMOTE it: index the document under its own metadata (hash,
        # chunker, chunks, ids, csum, no duplicate_of).
        # ORDER IS CRITICAL: chunk ids are content-addressed, so the original's
        # points left the index in the vanished cleanup above BEFORE the
        # promoted copy writes the identical ids — the reverse order would
        # erase the fresh points.
        promoted = 0
        if DEDUP_ENABLED:
            dups = {p: rec for p, rec in st["files"].items()
                    if isinstance(rec, dict) and rec.get("duplicate_of")}
            if dups:
                # snapshot AFTER the vanished cleanup: a duplicate whose csum
                # is absent from it has no live original anywhere in the state
                live = live_fingerprints(state)
                candidates = sorted(p for p, rec in dups.items()
                                    if rec.get("csum") not in live)
                if candidates:
                    # the unchanged-skip never captured a duplicate's Doc
                    # object; the texts for re-indexing come from a SECOND walk
                    # of the stream, keeping only the candidate documents
                    # (memory stays bounded by the duplicate count, not the
                    # stream size)
                    docs_by_id: dict = {}
                    needed = set(candidates)
                    try:
                        for doc in src.documents():
                            if doc.id in needed:
                                docs_by_id[doc.id] = doc
                                needed.discard(doc.id)
                                if not needed:
                                    break
                    except Exception as e:
                        # a failed re-walk defers the promotions to the next
                        # cycle: the dangling records stay untouched
                        msg = _safe_message(e)
                        _journal_error("documents_rewalk", msg, source=key)
                        print(f"[{key}] promotion re-walk failed: {msg} — "
                              "promotion retried next cycle", flush=True)
                    for p in candidates:
                        rec = st["files"][p]
                        live_ref = find_live_original(state, key, p, rec.get("csum"))
                        if live_ref:
                            # another copy was promoted earlier in this pass:
                            # re-bind to it instead of writing the shared ids
                            # again
                            rec["duplicate_of"] = live_ref
                            _journal_duplicate(src.name, p, live_ref)
                            print(f"[{key}] {p}: duplicate re-bound to {live_ref}", flush=True)
                            continue
                        doc = docs_by_id.get(p)
                        if doc is None:
                            # the document was not re-walked (stream failure,
                            # or it vanished between the two walks): the record
                            # keeps its dangling reference, the next cycle
                            # retries the promotion
                            cycle_failures += 1
                            failed = st.setdefault("failed", {})
                            frec = failed.setdefault(p, {"count": 0})
                            frec["count"] += 1
                            frec["last_error"] = "promotion deferred: document not re-walked"
                            print(f"[{key}] {p}: promotion deferred (document not re-walked)", flush=True)
                            continue
                        try:
                            new_ids = index_document(plan, src, doc)
                        except Exception as e:
                            # deferred promotion: the record keeps its dangling
                            # reference, the next cycle retries it
                            msg = _safe_message(e)
                            cycle_failures += 1
                            failed = st.setdefault("failed", {})
                            frec = failed.setdefault(p, {"count": 0})
                            frec["count"] += 1
                            frec["last_error"] = msg
                            print(f"[{key}] {_safe_ident(p)}: promotion failure #{frec['count']}: {msg}", flush=True)
                            save_state(state)
                            continue
                        # the record describes the bytes actually indexed: the
                        # re-walked document is the freshest text we have
                        st["files"][p] = {
                            "hash": hashlib.sha256(doc.text.encode("utf-8", errors="ignore")).hexdigest(),
                            "chunker": CHUNKER_VERSION,
                            "chunks": len(new_ids),
                            "ids": new_ids,
                            "csum": content_fingerprint(doc.text),
                        }
                        st.get("failed", {}).pop(p, None)
                        promoted += 1
                        updated_count += 1
                        _journal_upsert("updated", src.name, p, len(new_ids),
                                        title=doc.title, url=doc.url)
                        print(f"[{key}] {p}: promoted duplicate — indexed as original", flush=True)
        if promoted:
            print(f"[{key}] {promoted} duplicate(s) promoted to originals", flush=True)

        expected = {i for f in st["files"].values() for i in f.get("ids", [])}
        sweep_orphans(src.slug, expected, src.name, plan=plan)

    st["stats"] = {
        "documents": len(st["files"]),
        "chunks": sum(f.get("chunks", 0) for f in st["files"].values()),
        "skipped_unchanged": skipped,
        "failed": len(st.get("failed", {})),
        "duplicates": duplicate_count,
    }
    # an interrupted walk or per-document failures are a partial attempt: the
    # success time is updated only by a fully successful cycle (TB-55)
    if paused:
        mark_result(state, key, "partial", "paused mid-cycle")
    elif not complete:
        mark_result(state, key, "partial", interrupted or "document walk interrupted")
    elif cycle_failures:
        mark_result(state, key, "partial",
                    f"{cycle_failures} document(s) failed in this cycle")
    else:
        mark_result(state, key, "ok")
    # the document stream has no known volume up front: total stays null
    _journal_progress(key, len(seen), added_count, updated_count,
                      skipped, cycle_failures, None,
                      duration_ms=int((time.monotonic() - started) * 1000))
    save_state(state)


def _as_sources(created) -> list:
    """Normalize a factory result into a list of sources.

    The historical contract is ``factory(env) -> Source | None`` (None: the gate
    says the source is not configured). Multi-instance connectors (``rest_api``,
    RAG-12) return a LIST of sources - one per configured instance, each with
    its own name:slug state key, schedule and access scope. Single-source
    factories keep working byte-for-byte.
    """
    if created is None:
        return []
    if isinstance(created, (list, tuple)):
        return list(created)
    return [created]


def sync_external(plan: "ModelPlan", state: dict):
    """External sources from the registry; without env creds create_source returns None."""
    from rag import control
    enabled = []
    # keys claimed by another replica this cycle: they are NOT "disabled"
    # sources, their state entries must survive the pop sweep below
    claim_skipped: set[str] = set()
    # instances whose per-instance schedule has not elapsed yet (the optional
    # ``is_due()`` hook, RAG-12): skipped this cycle, but their state entries
    # and indexed points must survive the pop sweep below exactly like the
    # claimed ones - "not due" is not "removed"
    due_skipped: set[str] = set()
    claimed: list[str] = []
    # sources disabled from the panel (sources.json): skipped before any
    # credential check; their state entries must survive the pop sweep below
    # (a panel disable must never delete indexed data)
    panel_disabled: set[str] = set(control.get_disabled_sources() or [])
    for name in source_names():
        if control.is_paused():
            print("[control] indexing paused mid-cycle: stopping at a saved batch boundary", flush=True)
            return
        if name in panel_disabled:
            print(f"[sources] disabled: {name}", flush=True)
            continue
        try:
            created = create_source(name, os.environ)
        except Exception as e:
            print(f"[{name}] not created: {_safe_message(e)}", flush=True)
            continue
        for src in _as_sources(created):
            if control.is_paused():
                print("[control] indexing paused mid-cycle: stopping at a saved batch boundary", flush=True)
                return
            key = f"{src.name}:{src.slug}"
            # per-instance schedule hook (optional, RAG-12): a source may carry
            # ``is_due() -> bool``; when the instance interval has not elapsed
            # the source is skipped WITHOUT touching its state (no prune/sweep
            # of its points this cycle, and the pop sweep below keeps it)
            is_due = getattr(src, "is_due", None)
            if callable(is_due) and not is_due():
                due_skipped.add(key)
                print(f"[{key}] sync interval not elapsed — skipped", flush=True)
                continue
            if not _distrib_claim(key):
                claim_skipped.add(key)
                continue
            if settings.DISTRIBUTED_ENABLED:
                claimed.append(key)
            enabled.append(src)
            try:
                sync_source_index(plan, state, src)
            except Exception as e:
                msg = _safe_message(e)
                mark_result(state, f"{src.name}:{src.slug}", "error", msg)
                save_state(state)
                _journal_error("cycle", msg, source=f"{src.name}:{src.slug}")
                print(f"[{src.name}:{src.slug}] cycle error: {msg}", flush=True)
    if settings.DISTRIBUTED_ENABLED and claimed:
        claims.heartbeat(claimed, settings.WORKER_ID, settings.CLAIM_TTL_SEC)
    # sources that were disabled (env removed): we clean their points from the
    # index — EXCEPT names disabled from the panel (their data survives by
    # design; the filter is on the name part of the state key)
    active = {f"{s.name}:{s.slug}" for s in enabled}
    for key in [k for k in list(state)
                if ":" in k and k not in active and k not in claim_skipped
                and k not in due_skipped
                and k.split(":", 1)[0] not in panel_disabled]:
        try:
            name, slug = key.split(":", 1)
            sweep_orphans(slug, set(), name, plan=plan)
            state.pop(key, None)
            save_state(state)
            if settings.DISTRIBUTED_ENABLED:
                claims.release(key, settings.WORKER_ID)
        except Exception as e:
            print(f"[{key}] drop error: {_safe_message(e)}", flush=True)


def sync_all(plan: "ModelPlan", state: dict):
    _ensure_lex_collections()
    # control plane (TB-55): pause is checked before the cycle and re-checked
    # between sources; the indexer is a poll loop, so there is no HTTP endpoint.
    # A paused cycle stops at a saved batch boundary: progress is kept, search
    # keeps working over the existing index, pending sync commands wait.
    from rag import control
    if control.is_paused():
        print("[control] indexing paused: cycle skipped", flush=True)
        events.write_heartbeat({"phase": "paused", "run_id": events.current_run()})
        return
    handled = _consume_trigger(plan, state)
    if not handled:
        claimed: list[str] = []
        for slug in RAG_REPOS:
            if control.is_paused():
                print("[control] indexing paused mid-cycle: stopping at a saved batch boundary", flush=True)
                return
            if not _distrib_claim(slug):
                continue
            if settings.DISTRIBUTED_ENABLED:
                claimed.append(slug)
            try:
                sync_repo_index(plan, state, slug)
            except Exception as e:
                msg = _safe_message(e)
                mark_result(state, slug, "error", msg)
                save_state(state)
                _journal_error("cycle", msg, source=slug)
                print(f"[{slug}] cycle error: {msg}", flush=True)
            # history job (TB-63): after the current-state sync of the same
            # repo, under its own claim so exactly one replica backfills it
            if settings.HISTORY_ENABLED:
                hkey = history.HISTORY_CLAIM_PREFIX + slug
                if _distrib_claim(hkey):
                    if settings.DISTRIBUTED_ENABLED:
                        claimed.append(hkey)
                    try:
                        history.sync_repo_history(plan, state, slug)
                    except Exception as e:
                        msg = _safe_message(e)
                        _journal_error("history_sync", msg, source=slug)
                        print(f"[{slug}] history: {msg}", flush=True)
        if settings.DISTRIBUTED_ENABLED and claimed:
            # keep the claims of the sources processed this cycle alive
            claims.heartbeat(claimed, settings.WORKER_ID, settings.CLAIM_TTL_SEC)
        sync_external(plan, state)
    # repos removed from RAG_REPOS: we clean their points from the index
    for slug in [s for s in list(state) if ":" not in s and s not in RAG_REPOS]:
        try:
            sweep_orphans(slug, set(), plan=plan)
            # history points (TB-63) survive the sweep by design: they go here,
            # and only when the state says this repo ever had history
            st = state.get(slug) or {}
            if (st.get("history") or {}).get("branches"):
                history.delete_repo_history(slug, plan=plan)
                if settings.DISTRIBUTED_ENABLED:
                    claims.release(history.HISTORY_CLAIM_PREFIX + slug,
                                   settings.WORKER_ID)
            state.pop(slug, None)
            save_state(state)
            if settings.DISTRIBUTED_ENABLED:
                claims.release(slug, settings.WORKER_ID)
        except Exception as e:
            print(f"[{slug}] drop error: {_safe_message(e)}", flush=True)
    try:
        lex_reconcile()
    except Exception as e:
        msg = _safe_message(e, limit=200)
        _journal_error("lex_reconcile", msg)
        print(f"[lex] channel reconciliation failed (dense channel intact): {msg}", flush=True)


# --- blue-green build cycles (phase 3) -------------------------------------------------
#
# The cycle owns the full-rebuild trigger path: begin (or resume) the cycle,
# redirect the plan entries onto the fresh physical collections, run the
# normal full sync, then commit the atomic alias switch -- or drop the builds
# and restore the pre-build state on error. Every helper here is inert when
# ``RAG_BLUEGREEN`` is off: the trigger path then keeps the historical shape.


def _bg():
    """The blue-green controller, or None when the feature flag is off.

    Built per call from the process-wide pieces: the shared indexer Qdrant
    client (``rag.indexer.store.CLIENT``), the state file next to state.json
    (``bluegreen.default_path()``, same ``RAG_REPOS_DIR``) and the retention
    (``config.BG_KEEP``). Tests stand the pieces up by monkeypatching the
    module attributes these read.
    """
    from rag import bluegreen, config
    if not getattr(config, "BLUEGREEN_ENABLED", False):
        return None
    from rag.indexer import store
    return bluegreen.BlueGreen(store.CLIENT, bluegreen.default_path(),
                               config.BG_KEEP)


def _bg_state_prev_path() -> Path:
    """``state.prev.json`` next to state.json -- the rollback backup.

    Resolved through ``state.state_path()`` (the same mechanism state.json
    uses, never a hardcoded path). The build cycle writes it before clearing
    the state and the ``bg_rollback`` action restores from it; blue-green
    never runs in distributed mode (the indexer startup refuses that
    combination), so the single-worker ``state.json`` is the only shape.
    """
    return state_path().with_name("state.prev.json")


def _bg_begin_cycle(plan: "ModelPlan", bg):
    """Open (or resume) the build cycle; return ``(building_map, resumed)``.

    A ``phase=building`` state whose building map covers exactly the planned
    collections is an interrupted cycle: it resumes as-is (the partial
    ``state.json`` is kept, no new backup is taken) instead of raising
    "cycle already in progress". Any other in-progress state (a different
    plan) raises ``BlueGreenError`` -- the trigger is acked with the error
    and the indexer keeps running. A fresh cycle goes through
    ``begin_cycle`` and re-reads the state file for the building map.
    """
    from rag.bluegreen import BgState, BlueGreenError

    planned = {e["collection"] for e in plan.entries}
    current = BgState.load(bg.bg_path)
    if current is not None and current.phase == "building":
        building = current.building or {}
        if set(building) == planned:
            print(f"[bluegreen] resuming the interrupted build cycle "
                  f"(version {current.version + 1}): the partial state.json is "
                  "kept, unchanged files are skipped", flush=True)
            return building, True
        raise BlueGreenError(
            f"a build cycle is in progress with a different plan: built="
            f"{sorted(building)} planned={sorted(planned)}")
    bg.begin_cycle(plan.entries)
    state = BgState.load(bg.bg_path)
    return (state.building or {}) if state else {}, False


def _bg_backup_state():
    """``state.prev.json`` = a copy of the current state.json (``{}`` when absent).

    Taken right before the state is cleared, so a failed cycle (or an
    explicit ``bg_rollback``) can put the incremental memory back. The copy
    preserves the file metadata; a missing state.json means nothing was ever
    recorded, and the backup is the empty state.
    """
    prev = _bg_state_prev_path()
    sp = state_path()
    if sp.exists():
        shutil.copy2(sp, prev)
    else:
        prev.write_text("{}", encoding="utf-8")


def _bg_redirect_entries(plan: "ModelPlan", building: dict) -> list:
    """Point the plan entries at the physical build collections; return the restore pairs.

    The write path reads ``entry["collection"]`` per call, so during the
    cycle every dense write lands in the ``__vN`` collections instead of the
    live ones (the aliases keep routing reads -- and everything outside the
    cycle -- to the committed versions). The returned ``[(entry, name)]``
    pairs restore the original names in the caller's ``finally``: the plan
    must never keep physical names outside a cycle.
    """
    from rag.bluegreen import BlueGreenError

    originals = []
    for entry in plan.entries:
        name = entry["collection"]
        phys = building.get(name)
        if not phys:
            raise BlueGreenError(
                f"collection '{name}' was not built (begin_cycle did not cover it)")
        originals.append((entry, name))
        entry["collection"] = phys
    return originals


def _bg_restore_state(state: dict):
    """state.json <- state.prev.json, and the live dict reloaded in place.

    Both halves matter: the file restore is what the API freshness view and a
    restart see, the in-place reload is what this process keeps using -- the
    indexer holds the state in memory across cycles, so a disk-only restore
    would be overwritten by the next ``save_state``. The JSON is parsed
    BEFORE the file is copied: a corrupt backup must not clobber the state
    file (the error propagates to the trigger's ack).
    """
    prev = _bg_state_prev_path()
    data = json.loads(prev.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{prev.name} does not contain a state object")
    shutil.copy2(prev, state_path())
    state.clear()
    state.update(data)


def _bg_rollback(trigger, state: dict, plan: "ModelPlan"):
    """Process a ``bg_rollback`` trigger: aliases back + state restored.

    Requirements (all checked before anything is touched): a blue-green
    state file, a recorded ``previous`` mapping and the ``state.prev.json``
    backup the last build cycle made. The current model plan is also passed
    to ``BlueGreen.rollback`` so every previous target's vector size is
    verified before the atomic alias switch. The indexer state is restored
    from the backup (file + live dict) only after that switch succeeds. Sync
    is NOT run -- the command is complete after the rollback. Anything missing
    or any plan/dimension refusal is an ack error plus a warning in the log;
    a refused rollback never restores ``state.prev.json``.
    """
    from rag import bluegreen, config, control
    from rag.bluegreen import BgState, BlueGreenError
    from rag.indexer import store

    bg = bluegreen.BlueGreen(store.CLIENT, bluegreen.default_path(),
                             config.BG_KEEP)
    current = BgState.load(bg.bg_path)
    prev_file = _bg_state_prev_path()
    reason = None
    if current is None or not current.previous:
        reason = "no previous committed version recorded"
    elif current.phase == "building":
        reason = "a build cycle is in progress"
    elif not prev_file.exists():
        reason = "the state.prev.json backup is missing"
    if reason:
        print(f"[bluegreen] warning: rollback refused ({reason})", flush=True)
        control.write_ack(trigger, "error", f"no rollback available ({reason})")
        return
    try:
        info = bg.rollback(plan.entries)
    except BlueGreenError as e:
        msg = _safe_message(e)
        print(f"[bluegreen] warning: rollback refused ({msg})", flush=True)
        control.write_ack(trigger, "error", msg)
        return
    _bg_restore_state(state)
    print(f"[bluegreen] rollback done: active={info['active']} "
          f"previous={info['previous']}", flush=True)
    control.write_ack(trigger, "ok",
                      f"blue-green rollback done (version {info['version']}): "
                      f"aliases switched back, indexer state restored")


def _bg_abort(bg, building: dict, state: dict, resumed: bool, backed_up: bool):
    """Abort an open build cycle after an error: drop the builds, restore state.

    The aliases are NOT touched (``fail_cycle`` keeps them on the committed
    versions, so search keeps answering). The state restore runs only when
    the cycle's starting point is known: a fresh cycle backed up its own
    state (``backed_up``), a resume relies on the backup the original cycle
    took (``resumed``); otherwise a stale ``state.prev.json`` from an older
    cycle must not clobber the current state. Failures here are warnings:
    the trigger is acked with the original error either way.
    """
    try:
        from rag.bluegreen import BgState
        st = BgState.load(bg.bg_path)
        if st is not None and st.phase == "building":
            bg.fail_cycle(building)
    except Exception as e:
        print(f"[bluegreen] warning: fail_cycle failed: {_safe_message(e)}", flush=True)
    if backed_up or resumed:
        try:
            _bg_restore_state(state)
        except Exception as e:
            print(f"[bluegreen] warning: state restore failed: {_safe_message(e)}", flush=True)


def _consume_trigger(plan: "ModelPlan", state: dict) -> bool:
    """Process one pending sync command from the control volume, if any.

    Duplicate-safe: a command whose id was already acked never runs again
    (double click, restarted panel). ``full`` resets the source's state entry
    first, so everything is re-embedded; a plain trigger reuses the state
    and only re-checks what changed. The trigger file is removed after
    processing so the next cycle does not see it again.

    Blue-Green (phase 3): ``action`` defaults to ``"sync"`` (older writers
    never carried the field). ``action="bg_rollback"`` switches the aliases
    back to the previous committed versions and restores the state from
    ``state.prev.json`` without running any sync. A ``full`` trigger with
    ``RAG_BLUEGREEN`` on runs as a build cycle (see the ``_bg_*`` helpers):
    the plan entries are redirected onto the fresh physical collections for
    the sync and restored in ``finally``, the commit is one atomic alias
    batch, and a failure drops the builds and restores the pre-build state.
    A pause mid-build leaves the cycle open (``phase=building``) and is acked
    ``partial``: a new full trigger resumes it from the partial state.

    Returns True when a scope=all command was fully processed — the caller
    may then skip its own repository/source loop for this cycle.
    """
    from rag import control

    trigger = control.read_trigger()
    if not trigger or control.is_duplicate(trigger):
        return False
    scope = trigger.get("scope", "all")
    source = trigger.get("source")
    full = bool(trigger.get("full"))
    action = trigger.get("action", "sync")
    print(f"[control] sync command {trigger.get('command_id')} (scope={scope}, "
          f"source={source}, full={full}, action={action})", flush=True)
    try:
        if action == "bg_rollback":
            # a rollback is a complete command on its own: the aliases switch
            # back and the state is restored, no sync runs for it
            _bg_rollback(trigger, state, plan)
            return True
        if scope == "source" and source:
            if ":" in source:
                name, slug = source.split(":", 1)
                # a source disabled from the panel must not be synced by a
                # trigger either: ack the error instead of running it (the
                # panel re-enables the source before triggering again)
                if name in (control.get_disabled_sources() or []):
                    control.write_ack(trigger, "error",
                                      f"source {source!r} disabled by control configuration")
                    return False
                src = next((s for n in source_names()
                            for s in [create_source(n, os.environ)]
                            if s is not None and s.name == name and s.slug == slug), None)
                if src is None:
                    control.write_ack(trigger, "error", f"source {source!r} not found")
                    return False
                if full:
                    state.pop(source, None)
                    save_state(state)
                sync_source_index(plan, state, src)
            else:
                if full:
                    state.pop(source, None)
                    save_state(state)
                sync_repo_index(plan, state, source)
                # history job (TB-63) follows the current-state sync; the
                # control path bypasses claims, as every other step here does
                if settings.HISTORY_ENABLED:
                    try:
                        history.sync_repo_history(plan, state, source)
                    except Exception as e:
                        msg = _safe_message(e)
                        _journal_error("history_sync", msg, source=source)
            # the command may have run into a pause: the work stopped at a safe
            # point, which is not a failure, so the panel must trigger again
            if control.is_paused():
                control.write_ack(trigger, "partial",
                                  "paused mid-command; issue a new trigger after resume")
            else:
                control.write_ack(trigger, "ok")
            return False
        bg = _bg() if full else None
        building: dict = {}
        originals: list = []
        bg_open = False        # the cycle was begun/resumed by THIS call
        bg_backed_up = False   # a fresh backup of this cycle exists
        resumed = False
        if bg is not None:
            building, resumed = _bg_begin_cycle(plan, bg)
            bg_open = True
            if resumed:
                # interrupted cycle: the partial state.json IS the resume
                # point -- no new backup and no clear (skip-unchanged makes
                # the repeat cheap)
                print("[bluegreen] resume: keeping the partial state.json "
                      "(already-indexed files are skipped)", flush=True)
            else:
                _bg_backup_state()
                bg_backed_up = True
                # full reindex: drop the recorded state so every file is re-embedded
                state.clear()
                save_state(state)
            originals = _bg_redirect_entries(plan, building)
        elif full:
            # full reindex (blue-green off): drop the recorded state so every
            # file is re-embedded -- the historical path, byte-for-byte
            state.clear()
            save_state(state)
        try:
            for slug in RAG_REPOS:
                sync_repo_index(plan, state, slug)
                if settings.HISTORY_ENABLED:
                    try:
                        history.sync_repo_history(plan, state, slug)
                    except Exception as e:
                        msg = _safe_message(e)
                        _journal_error("history_sync", msg, source=slug)
            sync_external(plan, state)
        finally:
            # the plan must never keep physical names outside the cycle:
            # after the restore the aliases route writes again
            for entry, name in originals:
                entry["collection"] = name
        if bg is not None:
            if control.is_paused():
                # paused mid-build: the cycle stays open (phase=building) and
                # resumes from the partial state on the next full trigger --
                # no commit and no fail; the aliases still point at the
                # committed versions, so search is unaffected
                control.write_ack(trigger, "partial",
                                  "paused mid-command; issue a new trigger after resume")
                return True
            bg.commit(plan.entries)
            from rag.bluegreen import BgState
            committed = BgState.load(bg.bg_path)
            control.write_ack(trigger, "ok",
                              f"blue-green cycle v{committed.version if committed else '?'} "
                              "committed")
            return True
        if control.is_paused():
            control.write_ack(trigger, "partial",
                              "paused mid-command; issue a new trigger after resume")
        else:
            control.write_ack(trigger, "ok")
        return True
    except Exception as e:
        if bg is not None and bg_open:
            # the cycle did not complete: drop the build collections and put
            # the pre-build state back; the aliases stay on the committed
            # versions, so search never saw the failure
            _bg_abort(bg, building, state, resumed, bg_backed_up)
        msg = _safe_message(e)
        _journal_error("control_sync", msg)
        control.write_ack(trigger, "error", msg)
        return False
    finally:
        control.clear_trigger()
