"""Per-source freshness summary for /status (TB-55).

Read-only view of the indexer's state.json (the API container mounts the
repos volume read-only). Additive contract: the ``sources`` section appears
in /status next to the existing keys; an unreadable or missing state file
yields ``null`` — "missing measurement" is never reported as zero.

Fields per source key (git slug or ``name:slug``):
- ``last_attempt_at`` / ``last_attempt_result`` / ``last_attempt_error``
  — the last cycle: ``ok`` | ``partial`` | ``error``, ``null`` while a cycle
  is running or before the first attempt;
- ``last_success_at`` — the last FULLY successful check (a run without
  changes counts); ``null`` until the first success;
- ``documents`` / ``chunks`` / ``failed`` — the last recorded stats.

Timestamps are UTC ISO-8601 as written by the indexer; this module only
forwards them, it does not re-format.

Distributed indexing (plan item 46, TB-58): indexer replicas write
per-worker state files (``state.{WORKER_ID}.json``) next to ``state.json``
on the shared volume. This view merges every ``state.*.json`` found next to
STATE_PATH: the key set is the union (a source may migrate between workers)
and for a key present in several files the entry with the later
``last_attempt_at`` wins. With only ``state.json`` present (the normal
single-worker mode) the behaviour is the historical one.
"""
import json
import os
from pathlib import Path

STATE_PATH = Path(os.environ.get("RAG_REPOS_DIR", "/repos")) / "state.json"


def _read_state(path: Path) -> dict | None:
    """One state file as a dict, or None when missing/unreadable/corrupted."""
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _state_files() -> list[Path]:
    """STATE_PATH plus every per-worker state.*.json next to it.

    ``state.*.json`` never matches ``state.json`` itself (the pattern needs
    a non-empty middle part) nor the ``*.json.tmp`` write-ahead files.
    """
    files = [STATE_PATH]
    try:
        files.extend(sorted(STATE_PATH.parent.glob("state.*.json")))
    except OSError:
        pass
    return files


def _attempt_ts(entry: dict) -> str:
    """The ``last_attempt_at`` stamp of an entry ("" = missing: sorts last)."""
    fr = entry.get("freshness") or {}
    ts = fr.get("last_attempt_at")
    return ts if isinstance(ts, str) else ""


def _key_scope(key: str) -> tuple[str, str]:
    """The (source, repo) a state key describes.

    State keys are git slugs (``owner/repo``) or ``name:slug`` pairs where
    ``name`` is the external source connector (youtrack, kiwi, ...). A bare
    key is therefore a git repository; a keyed one carries its source.
    """
    if ":" in key:
        source, _sep, repo = key.partition(":")
        return source, repo
    return "git", key


def _in_scope(key: str, principal) -> bool:
    """Whether a freshness entry is visible to the principal's scope.

    TB-64 tenant isolation: a scoped key must not learn the corpus structure
    of foreign repositories/sources through /status. A dimension that is None
    on the principal is unrestricted for that dimension (the TB-59 semantics).
    """
    source, repo = _key_scope(key)
    if principal.source is not None and source not in principal.source:
        return False
    if principal.repo is not None and repo not in principal.repo:
        return False
    return True


def sources_summary(principal=None) -> dict | None:
    """{source key: freshness + stats}, or None when the state is unreadable.

    ``principal`` (TB-64): when given, entries outside the principal's
    repo/source scope are hidden -- foreign corpus structure must not leak
    through the status. None keeps the historical unfiltered view.
    """
    merged: dict[str, dict] = {}
    found = False
    for path in _state_files():
        data = _read_state(path)
        if data is None:
            continue  # a corrupted per-worker file is skipped, not fatal
        found = True
        for key, st in data.items():
            if not isinstance(st, dict):
                continue
            cur = merged.get(key)
            # later attempt wins; on a tie the first file read keeps the entry
            if cur is None or _attempt_ts(st) > _attempt_ts(cur):
                merged[key] = st
    if not found:
        return None
    out: dict[str, dict] = {}
    for key, st in merged.items():
        if principal is not None and not _in_scope(key, principal):
            continue  # TB-64: foreign repo/source entries stay hidden
        fr = st.get("freshness") or {}
        stats = st.get("stats") or {}
        out[key] = {
            "last_attempt_at": fr.get("last_attempt_at"),
            "last_attempt_result": fr.get("last_attempt_result"),
            "last_attempt_error": fr.get("last_attempt_error"),
            "last_success_at": fr.get("last_success_at"),
            "documents": stats.get("documents"),
            "chunks": stats.get("chunks"),
            # git stats use failed_files, external sources use failed
            "failed": stats.get("failed", stats.get("failed_files")),
        }
    return out