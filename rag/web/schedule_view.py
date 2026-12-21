"""Panel schedule view: the effective schedule + the control-file writer.

Backs ``GET/PUT /control/schedule`` (the routes live in ``rag/web/main.py``).
The effective view merges three layers per field, in the documented priority:

- the ``schedule.json`` control file (the panel is the only writer;
  ``control.get_schedule()`` returns only the VALID fields — a missing or
  broken file falls back, per field, to the next layer);
- the environment (``schedule.resolve_schedule_env(os.environ)`` — the same
  rules as ``rag.indexer.settings``);
- the code default (300 / no window / run on start).

``PUT`` is a partial update: only the fields present in the request body are
touched; a ``null`` value REMOVES the field from the file (the layer below —
env — applies again), while ``""`` for ``window`` is an explicit "no window"
override. The file is written atomically (``control._write_json``) with
``version: 1`` and the ``updated_at``/``updated_by`` stamps; the reader's TTL
cache entry is dropped right after the write so the next GET reflects it
immediately instead of waiting for the stat TTL to expire.
"""
import os

from fastapi import HTTPException

from rag import control
from rag.indexer.schedule import parse_window, resolve_schedule_env

# the overridable schedule fields (the schedule.json contract)
FIELDS = ("interval_sec", "window", "sync_on_start")


def _invalidate_config_cache(name: str):
    """Drop the control reader's cache entry after a panel write.

    The reader re-stats by TTL (5 s); without the drop a GET right after the
    PUT could still serve the pre-write state for up to one TTL window."""
    with control._config_cache_lock:
        control._config_cache.pop(str(control.CONTROL_DIR / name), None)


def effective_schedule() -> dict:
    """The effective schedule: ``{field: {value, source}}`` + updated stamps.

    ``source`` is "control" when ``schedule.json`` carries a valid value for
    the field, else "env"/"default" as resolved from the environment.
    ``updated`` mirrors the file's ``updated_at``/``updated_by`` stamps
    (None when there is no valid file)."""
    env_values = resolve_schedule_env(os.environ)
    override = control.get_schedule()
    out: dict = {}
    for field in FIELDS:
        if override and field in override:
            out[field] = {"value": override[field], "source": "control"}
        else:
            out[field] = {"value": env_values[field]["value"],
                          "source": env_values[field]["source"]}
    updated = None
    if override is not None:
        updated = {"updated_at": override.get("updated_at"),
                   "updated_by": override.get("updated_by")}
    return {**out, "updated": updated}


def update_schedule(body, by: str) -> dict:
    """Partial update of ``schedule.json``; returns the new effective view.

    Validations (400): at least one known field must be present;
    ``interval_sec`` a positive integer (a boolean is not an integer);
    ``window`` a ``HH:MM-HH:MM`` spec or ``""`` (explicit no-window);
    ``sync_on_start`` a boolean. A ``null`` value removes the field from the
    file (env applies again); the fields not present keep their previous
    values. ``by`` stamps ``updated_by``; the caller writes the audit entry."""
    given = body.model_fields_set & set(FIELDS)
    if not given:
        raise HTTPException(
            status_code=400,
            detail="at least one of interval_sec/window/sync_on_start is required")
    existing = control.get_schedule() or {}
    changes: dict = {}
    if "interval_sec" in given:
        value = body.interval_sec
        if value is not None and (isinstance(value, bool)
                                  or not isinstance(value, int) or value <= 0):
            raise HTTPException(status_code=400,
                                detail="interval_sec must be a positive integer")
        changes["interval_sec"] = value
    if "window" in given:
        value = body.window
        if value is not None:
            if not isinstance(value, str):
                raise HTTPException(status_code=400,
                                    detail="window must be a string or null")
            value = value.strip()
            if value and parse_window(value) is None:
                raise HTTPException(status_code=400,
                                    detail="window must be 'HH:MM-HH:MM'")
        changes["window"] = value
    if "sync_on_start" in given:
        value = body.sync_on_start
        if value is not None and not isinstance(value, bool):
            raise HTTPException(status_code=400,
                                detail="sync_on_start must be a boolean or null")
        changes["sync_on_start"] = value
    data: dict = {"version": 1,
                  **{f: existing[f] for f in FIELDS if f in existing},
                  "updated_at": control.utc_now(), "updated_by": by}
    for field, value in changes.items():
        if value is None:
            data.pop(field, None)  # null: remove the override, env applies
        else:
            data[field] = value
    control._write_json("schedule.json", data)
    _invalidate_config_cache("schedule.json")
    return effective_schedule()
