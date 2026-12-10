"""File-based claim protocol for distributed indexing (plan item 46, TB-58).

Several indexer replicas share one /repos volume; claims make each replica
process a disjoint subset of the sources (git repos + external sources)
without double work and without corrupting the shared state.

A claim is one JSON file ``REPOS_DIR/claims/{safe-key}.json`` with
``{"worker": <id>, "ts": <UTC ISO-8601>}``. The key is the state key of the
source: a repo slug (``owner/repo``) or an external source key
(``name:slug``). Filesystem-unsafe characters (``/``, ``:``) are
percent-encoded, so the claims directory stays flat and portable.

Protocol:
- ``try_claim(key, worker, ttl_sec)`` - atomic acquisition via
  ``os.open(O_CREAT | O_EXCL)``. A fresh claim held by another worker ->
  ``False`` (the source is skipped in this cycle). An expired claim (``ts``
  older than ``ttl_sec``) is taken over atomically (tmp write +
  ``os.replace``) -> ``True``. An unparseable claim file is treated as
  stale: a corrupted file must not block a source forever.
- ``release(key, worker)`` - delete the claim only when it belongs to
  ``worker``; a foreign claim is a no-op.
- ``heartbeat(keys, worker, ttl_sec)`` - refresh ``ts`` of the claims this
  worker still holds; called once per sync cycle.

Race safety: every file operation catches ``OSError``; a failing claim never
breaks the sync cycle - the source is simply skipped this cycle. Two workers
taking over the same expired claim at the same moment may both proceed for
one cycle (the atomic replace makes the on-disk winner deterministic, and
the loser verifies the winner after the replace); this is the documented
trade-off of a lock-free protocol on a shared volume.
"""
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

from rag.indexer.settings import REPOS_DIR

# ts format: the same UTC ISO-8601 as the freshness block in state.json
# (lexicographic order equals chronological order)
_TS_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime(_TS_FORMAT)


def _claim_path(key: str) -> Path:
    """Flat, filesystem-safe path of the claim file for ``key``."""
    return REPOS_DIR / "claims" / f"{quote(key, safe='')}.json"


def _read_claim(key: str) -> dict | None:
    """The claim content, or None when absent/unreadable/corrupted."""
    try:
        data = json.loads(_claim_path(key).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _is_fresh(data: dict, ttl_sec: int) -> bool:
    """True when the claim ``ts`` is within ``ttl_sec`` (an unparseable ts
    counts as stale: a corrupted file must not block the source forever)."""
    ts = data.get("ts")
    if not isinstance(ts, str):
        return False
    try:
        when = datetime.strptime(ts, _TS_FORMAT).replace(tzinfo=timezone.utc)
    except ValueError:
        return False
    age = (datetime.now(timezone.utc) - when).total_seconds()
    return age <= ttl_sec


def _write_atomic(path: Path, payload: dict) -> None:
    """tmp write + os.replace: readers never see a half-written claim.
    Raises OSError on IO failure (callers decide what that means)."""
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload), encoding="utf-8")
    os.replace(str(tmp), str(path))


def try_claim(key: str, worker: str, ttl_sec: int) -> bool:
    """Atomically acquire ``key`` for ``worker``.

    True when the claim is held by ``worker`` after the call (acquired fresh,
    taken over from a stale claim, or already ours). False when another
    worker holds a fresh claim or the claim IO failed - the caller must skip
    the source in this cycle. Never raises.
    """
    path = _claim_path(key)
    payload = {"worker": worker, "ts": _utc_now()}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(payload))
        return True
    except FileExistsError:
        pass  # someone holds a claim: decide below whether it is stale
    except OSError:
        return False
    data = _read_claim(key)
    if data is None:
        # vanished or unreadable between the two steps: take the slot
        try:
            _write_atomic(path, payload)
            return True
        except OSError:
            return False
    if data.get("worker") == worker:
        # our own claim (e.g. after a restart): refresh and keep it
        try:
            _write_atomic(path, payload)
        except OSError:
            pass
        return True
    if _is_fresh(data, ttl_sec):
        return False
    # stale claim of another worker: atomic takeover, then verify we won
    # the replace race (two workers may try the same stale claim at once)
    try:
        _write_atomic(path, payload)
    except OSError:
        return False
    winner = _read_claim(key)
    return bool(winner) and winner.get("worker") == worker


def release(key: str, worker: str) -> bool:
    """Delete the claim when it belongs to ``worker``; a foreign or missing
    claim is a no-op. Never raises."""
    data = _read_claim(key)
    if not data or data.get("worker") != worker:
        return False
    try:
        _claim_path(key).unlink()
        return True
    except OSError:
        return False


def heartbeat(keys, worker: str, ttl_sec: int) -> None:
    """Refresh ``ts`` of the claims ``worker`` still holds. Claims of other
    workers and missing claims are left alone. Never raises: a heartbeat
    failure only lets the claims expire via TTL, the cycle continues."""
    for key in keys:
        data = _read_claim(key)
        if not data or data.get("worker") != worker:
            continue
        try:
            _write_atomic(_claim_path(key), {"worker": worker, "ts": _utc_now()})
        except OSError:
            continue


def claim_owner(key: str) -> str | None:
    """The worker holding ``key``, or None when absent/unreadable. Read-only
    helper for the skip log line; not part of the acquisition protocol."""
    data = _read_claim(key)
    if isinstance(data, dict):
        owner = data.get("worker")
        return owner if isinstance(owner, str) else None
    return None