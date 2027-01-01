"""state.json persistence: the incremental-sync memory of the indexer.

The state maps a repository slug (git) or a ``name:slug`` key (external
sources) to ``{commit, files, failed, stats}``; ``files`` maps a path/doc id
to ``{hash, chunker, chunks, ids}``. Written atomically (tmp + replace) and
on a batch cadence during long re-chunking cycles — a container restart must
not reset what is already done. A corrupted file is not fatal: the indexer
starts from a clean state and the sweep restores the index.

Freshness (TB-55): every source entry also carries a ``freshness`` block —
the time and the result of the last attempt and the time of the last fully
successful check (UTC, ISO-8601; ``null`` until the first success). A cycle
without changes counts as a success and updates ``last_success_at``; a
failure or a partial run (some files/documents failed, the document walk was
interrupted) only updates the attempt fields. The block survives restarts
with the rest of the state and is additive: old entries without it simply
report ``null`` everywhere until their next cycle.

Distributed indexing (plan item 46, TB-58): with ``RAG_DISTRIBUTED`` on,
each replica keeps its OWN state file (``state.{WORKER_ID}.json`` next to
``state.json``) on the shared volume, so replicas never overwrite each
other's progress; ``state_path()`` resolves the location and the API
freshness view merges the per-worker files. There is no silent migration:
the first distributed start begins from a clean per-worker state and the
hash-based indexer re-indexes everything.
"""
import json
from datetime import datetime, timezone
from pathlib import Path

from rag.indexer import settings
from rag.indexer.settings import REPOS_DIR
from rag.secrets import scrub_diagnostic


def state_path() -> Path:
    """Location of the state file: ``state.json`` in single-worker mode,
    ``state.{WORKER_ID}.json`` in distributed mode (plan item 46)."""
    if settings.DISTRIBUTED_ENABLED:
        return REPOS_DIR / f"state.{settings.WORKER_ID}.json"
    return REPOS_DIR / "state.json"


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def mark_attempt(state: dict, key: str):
    """A cycle for ``key`` started: stamp the attempt, the result is "in progress".

    ``last_attempt_result`` becomes null while the cycle runs, so the panel can
    tell "running now" (recent attempt, no result) from "idle since ...".
    """
    st = state.setdefault(key, {"commit": "", "files": {}, "failed": {}, "stats": {}})
    fr = st.setdefault("freshness", {})
    fr["last_attempt_at"] = _utc_now()
    fr["last_attempt_result"] = None
    fr.setdefault("last_attempt_error", None)
    fr.setdefault("last_success_at", None)


def safe_error_text(error: str | None) -> str | None:
    """Sanitized error text for a state record (RAG-46).

    The formats are scrubbed BEFORE the 300-char truncation, so a cut never
    leaves a secret fragment behind. Known secret VALUES are the caller's job
    (the sync loop masks the git token when it builds the message): this
    module is shared with the API freshness view and must never receive the
    indexer's secrets. On a sanitization failure a safe code replaces the
    text instead of the raw one.
    """
    if not error:
        return None
    try:
        out = scrub_diagnostic(str(error))
    except Exception:
        return "[REDACTED: sanitization failed]"
    return out[:300]


def mark_result(state: dict, key: str, result: str, error: str | None = None):
    """Finish the attempt: ``ok`` | ``partial`` | ``error``.

    ``ok`` (a fully successful check, including "nothing changed") also updates
    ``last_success_at``. ``partial``/``error`` only touch the attempt fields.
    The error text is sanitized before it is stored (RAG-46): callers pass the
    message they computed once for their sinks; scrubbing again here is
    harmless and covers a caller that forgets.
    """
    st = state.setdefault(key, {"commit": "", "files": {}, "failed": {}, "stats": {}})
    fr = st.setdefault("freshness", {})
    fr["last_attempt_result"] = result
    fr["last_attempt_error"] = safe_error_text(error)
    if result == "ok":
        fr["last_success_at"] = _utc_now()


def load_state() -> dict:
    sp = state_path()
    if sp.exists():
        try:
            return json.loads(sp.read_text())
        except json.JSONDecodeError:
            print(f"{sp.name} corrupted - starting from a clean state (sweep will restore it)", flush=True)
            return {}
    return {}


def save_state(state: dict):
    sp = state_path()
    tmp = sp.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2))
    tmp.replace(sp)
