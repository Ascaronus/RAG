"""Append-only event journal (TB-55): one JSON object per line, daily files.

Why JSONL on a shared volume and not SQLite: every service appends to its own
stream file (one writer per file — no cross-container locking), the panel
reads them sequentially, and the files survive container restarts for the
retention window. Rotation is by date (``{stream}-{YYYYMMDD}.jsonl``); the
writer prunes files older than ``RAG_EVENTS_RETENTION_DAYS`` (default 7).

Streams and their writers (named after the writer, one stream per container):
- ``api``      — the API: one ``search`` event per /search call (including
  zero-result and error cases), ``embed_search`` events and API-level
  ``error`` events;
- ``indexing`` — the indexer: ``doc_upsert`` (added/updated only — unchanged
  documents are never journaled), ``embed_index``, ``run_progress`` and
  cycle-level ``error`` events.

Hard rules (TB-55):
- never write keys, tokens, authorization headers or full document texts;
  query texts are stored as a scrubbed, truncated PREVIEW only — access to
  full texts is a separate right that this journal does not grant;
- EVERY string field of an event (``message``, ``error``, ``url``, ``title``
  and nested values alike) is sanitized before it reaches the disk (RAG-46):
  the preview scrub alone never protected the other fields. The journal is
  shared by the api and indexing streams and knows no service's secret
  VALUES — only the format recognition applies here; each service masks its
  known values earlier, when it builds the message;
- event writing must never break the service: IO errors are logged to stderr
  and swallowed;
- a missing measurement is never reported as zero: readers return ``None``
  when a stream/file is absent.

The heartbeat lives in ``{EVENTS_DIR}/heartbeat.json`` (atomic overwrite),
not in state.json: state keys without ``:`` are swept as removed repositories
and state keys with ``:`` as deactivated sources, so a heartbeat key there
would be deleted every cycle.

Timestamps are UTC ISO-8601 (``2026-12-09T10:00:00Z``) — the same format as
the freshness block in state.json, so lexicographic comparison equals
chronological one.
"""
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

EVENTS_DIR = Path(os.environ.get("RAG_EVENTS_DIR", "/events"))
RETENTION_DAYS = int(os.environ.get("RAG_EVENTS_RETENTION_DAYS", "7"))

# query preview length in the journal (the full text is never stored)
PREVIEW_CHARS = 120

STREAMS = ("api", "indexing")

# the run context of the indexer process: one id per sync cycle, read by the
# embed/upsert/progress emitters without threading it through every call
_run_id: str = ""


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def set_run(run_id: str):
    global _run_id
    _run_id = run_id


def current_run() -> str:
    return _run_id


def new_run_id() -> str:
    import uuid

    return f"run-{uuid.uuid4().hex[:12]}"


def preview(text: str, limit: int = PREVIEW_CHARS) -> str:
    """A scrubbed, truncated preview of a query text for the journal.

    Secret-like values are replaced before truncation (a key pasted into a
    query must not reach the journal), and the result is capped — the full
    text is never stored.
    """
    from rag.secrets import scrub_secrets

    out, _ = scrub_secrets(str(text or ""))
    return out[:limit]


def _day_file(stream: str, when: datetime | None = None) -> Path:
    when = when or datetime.now(timezone.utc)
    return EVENTS_DIR / f"{stream}-{when.strftime('%Y%m%d')}.jsonl"


def _withhold_all(obj):
    """Recursive last-resort withhold: EVERY string value is replaced, at any
    nesting depth. The scrub_structure failure path must not leave nested
    texts raw (review L-5): the event shape is kept, the free texts are not."""
    if isinstance(obj, str):
        return "[REDACTED]"
    if isinstance(obj, dict):
        return {k: _withhold_all(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_withhold_all(v) for v in obj]
    return obj


def append_event(stream: str, event: dict) -> bool:
    """Append one event to the daily file of ``stream``. Never raises.

    Every string value of the event is sanitized BEFORE it reaches the disk
    (RAG-46): the preview scrub protected the query text only, while ``error``,
    ``message``, ``url`` and nested values travel through untouched. The
    journal is shared by the api and indexing streams and knows no service's
    secret VALUES, so only the format recognition applies here; each service
    masks its known values earlier, when it builds the message. A failure of
    the sanitization itself must not break the journal nor leak: the free-text
    values are then withheld and the event shape is kept.
    """
    try:
        EVENTS_DIR.mkdir(parents=True, exist_ok=True)
        event = dict(event)
        event.setdefault("ts", utc_now())
        try:
            from rag.secrets import scrub_structure

            event = scrub_structure(event)
        except Exception:
            event = _withhold_all(event)
        with _day_file(stream).open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False, default=str) + "\n")
        return True
    except OSError as e:
        print(f"[events] append failed ({stream}): {e}", file=sys.stderr, flush=True)
        return False


def read_events(stream: str, since_iso: str | None = None) -> list[dict]:
    """Events of ``stream`` with ``ts >= since_iso`` (None = all retained).

    A missing file or directory yields an empty list — the reader decides
    what "no data" means (the metrics service reports null, not zero).
    """
    if stream not in STREAMS:
        raise ValueError(f"unknown stream: {stream}")
    out: list[dict] = []
    if not EVENTS_DIR.is_dir():
        return out
    for path in sorted(EVENTS_DIR.glob(f"{stream}-*.jsonl")):
        if since_iso:
            day = path.stem.rsplit("-", 1)[-1]  # YYYYMMDD
            since_day = since_iso[:10].replace("-", "")
            if day < since_day:
                continue
        try:
            with path.open(encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        ev = json.loads(line)
                    except ValueError:
                        continue  # a torn last line (crash mid-write) is skipped
                    if since_iso and ev.get("ts", "") < since_iso:
                        continue
                    out.append(ev)
        except OSError as e:
            print(f"[events] read failed ({path}): {e}", file=sys.stderr, flush=True)
    return out


def prune_old(now: datetime | None = None):
    """Delete daily files older than the retention window. Never raises."""
    now = now or datetime.now(timezone.utc)
    if not EVENTS_DIR.is_dir():
        return
    cutoff = (now.timestamp() - RETENTION_DAYS * 86400)
    for path in list(EVENTS_DIR.glob("*.jsonl")):
        try:
            if path.stat().st_mtime < cutoff:
                path.unlink()
        except OSError as e:
            print(f"[events] prune failed ({path}): {e}", file=sys.stderr, flush=True)


def write_heartbeat(info: dict):
    """Atomic overwrite of heartbeat.json (the indexer liveness signal)."""
    try:
        EVENTS_DIR.mkdir(parents=True, exist_ok=True)
        path = EVENTS_DIR / "heartbeat.json"
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"ts": utc_now(), **info}, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
    except OSError as e:
        print(f"[events] heartbeat write failed: {e}", file=sys.stderr, flush=True)


def read_heartbeat() -> dict | None:
    """The last heartbeat, or None when absent/unreadable (missing != zero)."""
    path = EVENTS_DIR / "heartbeat.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
