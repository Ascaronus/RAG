"""Panel-side indexer progress view: heartbeat, pause, active command, events.

A read-only aggregation over the control plane and the event journal — there
is NO queue of its own: the indexer is a poll loop, and the only backlog is a
pending ``trigger.json`` (shown here as ``active_command`` until the indexer
acks it by command_id).

Liveness (``alive``): a heartbeat older than ``STALENESS_FACTOR`` times the
effective sync interval is stale — the indexer sleeps ``interval_sec`` between
cycles, so two missed beats mean the loop is not turning. The interval follows
the same priority as the indexer itself: control file > env
(``RAG_SYNC_INTERVAL_SEC``/``RAG_POLL_SECONDS``) > code default. A missing
heartbeat (or an unparseable timestamp) is never reported as alive: a missing
measurement is not zero.

The response carries ids, timestamps and counters only — the progress events
are numeric by construction (``rag.indexer.sync._journal_progress``) and the
journal itself never stores document texts.
"""
import os
from datetime import datetime, timezone

from rag import control, events

# Liveness threshold: heartbeat age > STALENESS_FACTOR * interval_sec is stale.
STALENESS_FACTOR = 2
DEFAULT_INTERVAL_SEC = 300

# The run_progress event fields the panel shows (numeric/ids only).
_PROGRESS_FIELDS = ("ts", "run_id", "phase", "processed", "added", "updated",
                    "skipped", "errors", "total")
_RECENT_LIMIT = 10


def _sync_interval_sec() -> int:
    """The effective sync interval for the liveness threshold.

    The same priority as the indexer's own schedule: control file > env >
    code default. A malformed value falls back to the default (the panel must
    not crash on a hand-edited file or env)."""
    sched = control.get_schedule()
    if sched and isinstance(sched.get("interval_sec"), int):
        return sched["interval_sec"]
    raw = (os.environ.get("RAG_SYNC_INTERVAL_SEC")
           or os.environ.get("RAG_POLL_SECONDS") or "").strip()
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_INTERVAL_SEC
    return value if value > 0 else DEFAULT_INTERVAL_SEC


def _heartbeat_age_sec(heartbeat: dict) -> int | None:
    """Whole seconds since the heartbeat timestamp, or None when unparseable."""
    ts = heartbeat.get("ts")
    if not isinstance(ts, str):
        return None
    try:
        when = datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ").replace(
            tzinfo=timezone.utc)
    except ValueError:
        return None
    age = (datetime.now(timezone.utc) - when).total_seconds()
    return int(age) if age > 0 else 0


def _recent_progress() -> list[dict]:
    """The last run_progress events of the indexing stream, newest first."""
    out: list[dict] = []
    for ev in events.read_events("indexing"):
        if ev.get("type") != "run_progress":
            continue
        out.append({field: ev.get(field) for field in _PROGRESS_FIELDS})
    out.reverse()
    return out[:_RECENT_LIMIT]


def progress_view() -> dict:
    """The whole progress payload (the GET /control/progress response).

    ``paused`` is read live from pause.json (the ground truth), not from the
    heartbeat snapshot; ``active_command`` is the pending trigger.json while
    its command_id has not been acked yet; ``recent_progress`` is capped at
    ``_RECENT_LIMIT`` events."""
    heartbeat = events.read_heartbeat()
    if not isinstance(heartbeat, dict):
        heartbeat = None  # a corrupt heartbeat file is "no heartbeat"
    age = _heartbeat_age_sec(heartbeat) if heartbeat else None
    alive = (heartbeat is not None and age is not None
             and age <= STALENESS_FACTOR * _sync_interval_sec())
    trigger = control.read_trigger()
    active = trigger if trigger and not control.is_duplicate(trigger) else None
    return {
        "heartbeat": heartbeat,
        "heartbeat_age_sec": age,
        "alive": alive,
        "last_run": (heartbeat or {}).get("run_id"),
        "paused": control.is_paused(),
        "active_command": active,
        "recent_progress": _recent_progress(),
    }
