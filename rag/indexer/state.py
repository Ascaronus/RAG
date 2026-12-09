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
"""
import json
from datetime import datetime, timezone

from rag.indexer.settings import REPOS_DIR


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


def mark_result(state: dict, key: str, result: str, error: str | None = None):
    """Finish the attempt: ``ok`` | ``partial`` | ``error``.

    ``ok`` (a fully successful check, including "nothing changed") also updates
    ``last_success_at``. ``partial``/``error`` only touch the attempt fields.
    """
    st = state.setdefault(key, {"commit": "", "files": {}, "failed": {}, "stats": {}})
    fr = st.setdefault("freshness", {})
    fr["last_attempt_result"] = result
    fr["last_attempt_error"] = error[:300] if error else None
    if result == "ok":
        fr["last_success_at"] = _utc_now()


def load_state() -> dict:
    sp = REPOS_DIR / "state.json"
    if sp.exists():
        try:
            return json.loads(sp.read_text())
        except json.JSONDecodeError:
            print("state.json corrupted — starting from a clean state (sweep will restore it)", flush=True)
            return {}
    return {}


def save_state(state: dict):
    sp = REPOS_DIR / "state.json"
    tmp = sp.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2))
    tmp.replace(sp)
