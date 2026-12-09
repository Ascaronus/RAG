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
"""
import json
import os
from pathlib import Path

STATE_PATH = Path(os.environ.get("RAG_REPOS_DIR", "/repos")) / "state.json"


def sources_summary() -> dict | None:
    """{source key: freshness + stats}, or None when the state is unreadable."""
    try:
        state = json.loads(STATE_PATH.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(state, dict):
        return None
    out: dict[str, dict] = {}
    for key, st in state.items():
        if not isinstance(st, dict):
            continue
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
