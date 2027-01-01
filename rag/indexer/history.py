"""History indexing (TB-63): old commits and branches in the same collection.

Opt-in (``RAG_HISTORY_ENABLED``, default off): when off the module is inert
and the index stays byte-for-byte like 0.6.0. When on, each sync cycle
backfills the commits between the recorded branch tips and the current tips,
and a retention pass keeps at most ``RAG_HISTORY_KEEP`` versions per
(branch, path), with an optional age cap (``RAG_HISTORY_MAX_AGE_DAYS``).

History points carry the same access fields (kind/source/repo/kb/path) as the
current ones, so the TB-59 ACL enforcement applies to them without separate
logic; they are additionally marked with ``is_history``/``branch``/``commit_ts``
and get their own point ids (``history_point_id``), so an old version never
overwrites the current one and a re-run of a backfill is an idempotent upsert.

Branch tips advance incrementally: only commits newer than the recorded tip are
backfilled. A force-push (the recorded tip is no longer an ancestor of the new
tip) drops the branch's history points and re-backfills the window; a branch
deleted on origin has its history points removed. The current tip itself is
never written as history: the regular sync indexes it as current points.

Distributed mode: the per-repo job runs under its own file claim
``history:<slug>`` (the same primitives as the sync claims), so exactly one
replica backfills a repo per cycle.

Tenant isolation (ADR-0001): history points carry the same ``kb`` as current
ones, so with ``RAG_TENANT_ISOLATION`` on the job scrolls and deletes run
over the tenant dense collection of the repo's kb (upserts are routed by the
payload field in ``store.upsert_points``); with the feature off the historical
single collection is used byte-for-byte.

Multi-model write (plan item 34): history is embedded and written with the
DEFAULT plan entry only -- the default provider's vectors, the default
entry's dimension and the default entry's collection (which may differ from
the configured ``RAG_COLLECTION`` when the entry carries an explicit one).
The other entries' collections never carry history points; the fan-out
deletes in ``store.delete_ids`` are a harmless no-op there.
"""
from __future__ import annotations

import hashlib
import time
import uuid
from typing import TYPE_CHECKING

from rag import events
from rag.chunking import chunk_point_id, chunk_text, get_encoding, indexable
from rag.indexer import settings
from rag.indexer import store as idx_store
# the REAL store function (tests replace ``history.idx_store`` with a fake, so
# the tenant check must not go through that attribute): reads the flag live
from rag.indexer.store import tenant_enabled
from rag.indexer.sources.gitops import (
    commit_timestamp, ensure_history_clone, git, git_bytes, is_ancestor,
    remote_branches,
)
from rag.indexer.indexing import git_blob_url
from rag.indexer.state import save_state
from rag.kb import kb_for
from rag.secrets import scrub_diagnostic, scrub_secrets

if TYPE_CHECKING:  # pragma: no cover - typing only
    from rag.indexer.models import ModelPlan

# Claim key prefix of the per-repo history job (distributed mode, TB-63).
HISTORY_CLAIM_PREFIX = "history:"


def _journal(event_type: str, body: dict):
    events.append_event("indexing", {
        "type": event_type,
        "run_id": events.current_run(),
        **body,
    })


def _safe_history_message(e: BaseException, limit: int = 300) -> str:
    """The ONE sanitized diagnostic message of a history failure (RAG-46):
    computed once per except block, shared by the journal and stdout, known
    values masked first, truncation AFTER scrubbing. A sanitization failure
    yields a safe code, never the raw text."""
    try:
        raw = f"{type(e).__name__}: {e}"
    except Exception:
        raw = "<exception with an unprintable message>"
    try:
        return scrub_diagnostic(raw)[:limit]
    except Exception:
        return "message withheld (sanitization failed)"


def history_point_id(branch: str, commit: str, text: str) -> str:
    """Content-addressed id of a history chunk: stable per (branch, commit, text).

    Deliberately different from the current point id (``chunk_point_id``): an
    old version must never overwrite the current one, and re-running a backfill
    over the same commit is an idempotent upsert.
    """
    return str(uuid.uuid5(uuid.NAMESPACE_URL,
                          f"history:{branch}:{commit}:{chunk_point_id(text)}"))


def selected_branches(repo_dir, available: list[str]) -> list[str]:
    """Branch names to process, per ``RAG_HISTORY_BRANCHES``.

    Empty = the default branch (the checked-out branch, then "main", then the
    first available); "*" = every remote branch; otherwise the explicit list
    (names missing on origin are skipped).
    """
    raw = settings.HISTORY_BRANCHES
    if isinstance(raw, (list, tuple)):
        wanted = [str(b).strip() for b in raw if str(b).strip()]
    else:
        raw = str(raw).strip()
        if raw == "*":
            return list(available)
        wanted = [b.strip() for b in raw.split(",") if b.strip()]
    if not wanted:
        try:
            head = git(repo_dir, "rev-parse", "--abbrev-ref", "HEAD")
        except RuntimeError:
            head = ""
        if head and head in available:
            return [head]
        if "main" in available:
            return ["main"]
        return available[:1]
    return [b for b in wanted if b in available]


def branch_commits(repo_dir, tip: str, old: str | None = None,
                   depth: int = 50) -> list[tuple[str, int]]:
    """Commits to backfill for a branch: ``(old, tip]`` minus the tip, oldest first.

    The tip commit is indexed as current points by the regular sync, so the
    history covers everything strictly older. ``old`` is the previously
    recorded tip (a normal advance); without it the last ``depth`` commits are
    used (the first backfill over a branch or a force-push re-window).
    """
    if old:
        shas = git(repo_dir, "rev-list", "--reverse", f"{old}..{tip}").split()
    else:
        shas = git(repo_dir, "rev-list", "--reverse",
                   "--max-count", str(depth + 1), tip).split()
    if shas and shas[-1] == tip:
        shas.pop()
    return [(sha, commit_timestamp(repo_dir, sha)) for sha in shas]


def commit_files(repo_dir, sha: str) -> list[str]:
    """Files changed in a commit.

    A root or shallow-boundary commit (no parent object in the clone) is
    treated as "the whole tree changed here": its file versions are the oldest
    available. Merge commits produce an empty diff-tree list without -m, so
    their conflict resolutions are not backfilled (documented limitation).
    """
    parents = git(repo_dir, "rev-list", "--no-walk", "--parents", sha).split()
    if len(parents) <= 1:
        out = git(repo_dir, "ls-tree", "-r", "--name-only", sha)
    else:
        out = git(repo_dir, "diff-tree", "--no-commit-id", "--name-only", "-r", sha)
    return [line for line in out.splitlines() if line]


def backfill_commit(plan: "ModelPlan", slug: str, repo_dir, branch: str,
                    sha: str, ts: int) -> int:
    """One commit: its changed files become history points. Returns the count.

    Same write order as the current path: ALL the embeddings first, then the
    upsert; a file whose content cannot be read at this commit (added later,
    deleted here, too large) is skipped without touching anything else.

    Multi-model write (plan item 34): history stays on the DEFAULT plan entry
    -- the default provider's vectors, the default entry's dimension check and
    the default entry's collection (the other entries never carry history).
    """
    made = 0
    enc = get_encoding()
    kb = kb_for(settings.KB_MAP, settings.KB_DEFAULT, "git", slug)
    entry = plan.default
    provider = plan.default_provider
    for rel in commit_files(repo_dir, sha):
        if not indexable(rel):
            continue
        try:
            raw = git_bytes(repo_dir, "show", f"{sha}:{rel}")
        except RuntimeError:
            continue  # the file does not exist at this commit
        if len(raw) > settings.MAX_FILE_KB * 1024:
            continue
        text = raw.decode("utf-8", errors="ignore")
        text, scrubbed = scrub_secrets(text)
        if scrubbed:
            print(f"[secret-scrub] history {slug}@{sha[:8]}:{rel}: {scrubbed} "
                  f"values replaced with [REDACTED]", flush=True)
        if not text.strip():
            continue
        chunks = chunk_text(text, rel)
        prepared = []  # (id, text, vector)
        for start in range(0, len(chunks), 8):
            batch = chunks[start:start + 8]
            vectors = list(provider.embed(batch))
            for vec, txt in zip(vectors, batch):
                vec = [float(x) for x in vec]
                if len(vec) != entry["dim"]:
                    raise RuntimeError(
                        f"vector {len(vec)} != dim {entry['dim']} of default "
                        f"entry {entry['name']!r} — model and plan diverged")
                prepared.append((history_point_id(branch, sha, txt), txt, vec))
        for start in range(0, len(prepared), 8):
            points = []
            for i, (pid, txt, vec) in enumerate(prepared[start:start + 8], start=start):
                points.append({
                    "id": pid,
                    "vector": vec,
                    "payload": {
                        "kind": "code",
                        "source": "git",
                        "repo": slug,
                        "kb": kb,
                        "path": rel,
                        "url": git_blob_url(slug, sha, rel),
                        "commit": sha,
                        "hash": hashlib.sha256(
                            txt.encode("utf-8", errors="ignore")).hexdigest(),
                        "chunk": i,
                        "title": rel,
                        "text": txt[:8000],
                        "token_count": len(enc.encode_ordinary(txt[:8000])),
                        # history markers (TB-63): the access fields above are
                        # the same as on current points, so the TB-59 enforcement
                        # applies to history without separate logic
                        "is_history": True,
                        "branch": branch,
                        "commit_ts": ts,
                    },
                })
            idx_store.upsert_points(points, collection=entry["collection"])
            made += len(points)
    return made


def _repo_kb(slug: str) -> str:
    """The kb the repo's points are stamped with -- the same resolution the
    write path uses (git points always come from the "git" source)."""
    return kb_for(settings.KB_MAP, settings.KB_DEFAULT, "git", slug)


def _history_collection(slug: str, plan: "ModelPlan | None" = None) -> str:
    """The dense collection the repo's history points live in.

    Tenant isolation (ADR-0001): the tenant pair of the repo's kb -- history
    points carry the same kb field as current ones. Feature off: the DEFAULT
    plan entry's collection when the caller holds the plan (history is written
    with the default entry only), otherwise the configured ``COLLECTION`` --
    the historical single collection.
    """
    if tenant_enabled():
        from rag import tenant
        return tenant.tenant_collection(_repo_kb(slug))
    if plan is not None:
        return plan.default["collection"]
    return settings.COLLECTION


def _delete_history_ids(ids: list[str], slug: str):
    """Delete history point ids, routed to the repo's tenant pair when on.

    Feature off: the plain single-argument call -- ``store.delete_ids`` fans
    the removal out to every planned collection (the history ids live only in
    the default one; the other collections are a harmless no-op).
    """
    if not ids:
        return
    if tenant_enabled():
        idx_store.delete_ids(ids, kb=_repo_kb(slug))
    else:
        idx_store.delete_ids(ids)


def _scroll_history(slug: str, plan: "ModelPlan | None" = None,
                    extra_must: list[dict] | None = None,
                    with_payload: bool = False) -> list[dict]:
    """All history points of a repo (paginated scroll over the dense collection)."""
    flt = {
        "must": [
            {"key": "repo", "match": {"value": slug}},
            {"key": "is_history", "match": {"value": True}},
        ],
    }
    if extra_must:
        flt["must"].extend(extra_must)
    points, offset = [], None
    try:
        while True:
            res = idx_store.STORE.scroll(
                _history_collection(slug, plan), flt=flt, limit=256,
                with_payload=with_payload, offset=offset,
            ).get("result", {})
            points.extend(res.get("points", []))
            offset = res.get("next_page_offset")
            if not offset:
                return points
    except Exception as e:
        # a missing collection (nothing indexed yet) or a store failure is not
        # a history-job failure: the pass simply has nothing to act on, and a
        # partial page only ever leaves unseen points untouched. The error
        # text is sanitized before the log (RAG-46) with the same safe-code
        # contract as every other sink: a scrubbing failure yields the code,
        # never the raw text (review L-6).
        print(f"[history] scroll failed for {slug}: {_safe_history_message(e, 200)}", flush=True)
        return points


def delete_branch_points(slug: str, branch: str, plan: "ModelPlan | None" = None) -> int:
    """Removes every history point of one branch (force-push, branch deleted)."""
    points = _scroll_history(slug, plan=plan, extra_must=[
        {"key": "branch", "match": {"value": branch}},
    ])
    ids = [p["id"] for p in points]
    _delete_history_ids(ids, slug)
    return len(ids)


def delete_repo_history(slug: str, plan: "ModelPlan | None" = None) -> int:
    """Removes every history point of a repo dropped from RAG_REPOS.

    ``sweep_orphans`` never touches history points (they are not orphans of the
    current state), so the removal path in sync_all calls this explicitly.
    """
    points = _scroll_history(slug, plan=plan)
    ids = [p["id"] for p in points]
    _delete_history_ids(ids, slug)
    return len(ids)


def apply_retention(slug: str, plan: "ModelPlan | None" = None) -> dict | None:
    """Prunes the history of a repo down to the retention policy.

    Computed from the index (not state.json): a scroll over the repo's history
    points grouped by (branch, path); per group the newest ``RAG_HISTORY_KEEP``
    versions are kept (ties on the commit second broken by sha, so the result
    is deterministic) and the rest are removed. Points whose ``commit_ts`` is
    older than ``RAG_HISTORY_MAX_AGE_DAYS`` go as well when the cap is set.
    Returns ``{"removed", "kept"}`` or None when there was nothing to do.
    """
    points = _scroll_history(slug, plan=plan, with_payload=True)
    if not points:
        return None
    keep_n = settings.HISTORY_KEEP
    max_age = settings.HISTORY_MAX_AGE_DAYS
    cutoff = int(time.time()) - max_age * 86400 if max_age > 0 else 0
    groups: dict[tuple, list[dict]] = {}
    for p in points:
        pl = p.get("payload") or {}
        groups.setdefault((pl.get("branch", ""), pl.get("path", "")), []).append(p)
    doomed: list[str] = []
    kept = 0
    for group in groups.values():
        group.sort(key=lambda p: (
            -int((p.get("payload") or {}).get("commit_ts") or 0),
            str((p.get("payload") or {}).get("commit") or ""),
        ))
        for rank, p in enumerate(group):
            ts = int((p.get("payload") or {}).get("commit_ts") or 0)
            if rank >= keep_n or (cutoff and ts and ts < cutoff):
                doomed.append(p["id"])
            else:
                kept += 1
    if doomed:
        _delete_history_ids(doomed, slug)
    return {"removed": len(doomed), "kept": kept}


def sync_repo_history(plan: "ModelPlan", state: dict, slug: str) -> dict | None:
    """One history job for a repo: branch tips, backfill, cleanup, retention.

    Returns per-cycle stats ``{"branches", "commits", "points", "removed"}``
    (None when the feature is off or nothing happened). A paused cycle stops at
    a saved batch boundary: a branch whose backfill was interrupted does NOT
    record its new tip, so the next cycle redoes it (the upsert is idempotent).

    The plan drives the DEFAULT entry only (vectors, dimension, collection);
    see the module docstring.
    """
    if not settings.HISTORY_ENABLED:
        return None
    from rag import control
    repo_dir = ensure_history_clone(slug, settings.HISTORY_DEPTH)
    st = state.setdefault(slug, {"commit": "", "files": {}, "failed": {}, "stats": {}})
    hist = st.setdefault("history", {"branches": {}, "backfilled": {}})
    branches = hist.setdefault("branches", {})
    backfilled = hist.setdefault("backfilled", {})

    available = remote_branches(repo_dir)
    stats = {"branches": 0, "commits": 0, "points": 0, "removed": 0}

    # branches deleted on origin: their history points are stale
    for b in [b for b in branches if b not in available]:
        removed = delete_branch_points(slug, b, plan=plan)
        branches.pop(b, None)
        stats["removed"] += removed
        _journal("history_retention", {"repo": slug, "branch": b,
                                       "removed": removed, "reason": "branch deleted"})

    for branch in selected_branches(repo_dir, available):
        if control.is_paused():
            save_state(state)
            return stats if stats["branches"] or stats["removed"] else None
        tip = git(repo_dir, "rev-parse", f"origin/{branch}")
        old_tip = (branches.get(branch) or {}).get("tip") or ""
        if old_tip == tip:
            continue
        if old_tip and is_ancestor(repo_dir, old_tip, tip):
            commits = branch_commits(repo_dir, tip, old=old_tip)
        else:
            # first backfill over the branch, or a force-push: the points of the
            # old window (if any) describe commits that no longer exist
            if old_tip:
                stats["removed"] += delete_branch_points(slug, branch, plan=plan)
            commits = branch_commits(repo_dir, tip, depth=settings.HISTORY_DEPTH)
        started = time.monotonic()
        made = 0
        paused = False
        for sha, ts in commits:
            if control.is_paused():
                paused = True
                break
            try:
                made += backfill_commit(plan, slug, repo_dir, branch, sha, ts)
            except Exception as e:
                # a failing commit does not stop the branch: it is journalled
                # and the branch tip is still recorded (the next advance window
                # starts after it; a re-trigger re-does nothing by design).
                # The message is computed ONCE, sanitized, and feeds both
                # sinks (RAG-46).
                msg = _safe_history_message(e)
                _journal("history_error", {"repo": slug, "branch": branch,
                                           "commit": sha, "error": msg})
                print(f"[{slug}] history {branch}@{sha[:8]}: {msg}", flush=True)
            backfilled[sha] = ts
        if paused:
            # the tip is NOT recorded: the next cycle redoes this branch from
            # the old tip (idempotent upserts, no duplicates)
            save_state(state)
            return stats if stats["branches"] or stats["removed"] else None
        branches[branch] = {"tip": tip}
        stats["branches"] += 1
        stats["commits"] += len(commits)
        stats["points"] += made
        _journal("history_backfill", {"repo": slug, "branch": branch,
                                      "commits": len(commits), "points": made,
                                      "duration_ms": round(
                                          (time.monotonic() - started) * 1000, 1)})
        save_state(state)

    retention = apply_retention(slug, plan=plan)
    if retention and retention.get("removed"):
        stats["removed"] += retention["removed"]
        _journal("history_retention", {"repo": slug,
                                       "removed": retention["removed"],
                                       "kept": retention.get("kept", 0),
                                       "reason": "keep policy"})
    save_state(state)
    return stats if stats["branches"] or stats["removed"] else None