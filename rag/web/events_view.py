"""Event journal views for the panel (TB-55), with the sensitive right.

Three views: search events (time, channel, preview, filters, duration,
result count, first source — including zero-result and error cases), recent
additions (doc_upsert added/updated only) and the error log (with
request_id/run_id for cross-referencing with the server log).

The ``sensitive`` per-user right (checked here, on the server) unlocks the
full query previews and the error texts. Without it the events are returned
with ``query_preview``/``error``/``message`` replaced by ``"[redacted]"`` —
the shape stays identical so the frontend does not branch on the right.
The journal itself stores only scrubbed, truncated previews; this layer adds
the access control on top.
"""
from fastapi import Depends, HTTPException, Query, Request

from rag import events
from rag.web.auth import current_user

REDACTED = "[redacted]"

# principal is the API key NAME (secret-free by design), not a secret: it
# stays visible without the sensitive right, like the ids and timestamps
_SEARCH_KEYS = ("ts", "request_id", "channel", "principal", "query_preview",
                "filters", "duration_ms", "results", "hybrid", "first_source",
                "first_url", "ok", "error")
# title/url are display identifiers (a heading and a link), not content:
# they stay visible without the sensitive right, like the ids and timestamps
_UPSERT_KEYS = ("ts", "run_id", "op", "source", "path", "chunks", "title", "url")
_ERROR_KEYS = ("ts", "component", "operation", "source", "message",
               "request_id", "run_id")


def _user(request: Request) -> dict:
    user = current_user(request)
    if user is None:
        raise HTTPException(status_code=401, detail="authentication required")
    return user


def _redact(event: dict, keys: tuple, sensitive: bool) -> dict:
    out = {k: event.get(k) for k in keys if k in event}
    if not sensitive:
        for k in ("query_preview", "error", "message"):
            if k in out and out[k] is not None:
                out[k] = REDACTED
    return out


def search_events(request: Request, limit: int = Query(100, ge=1, le=1000),
                  since: str | None = None) -> list[dict]:
    user = _user(request)
    evs = events.read_events("api", since)
    evs = [e for e in evs if e.get("type") == "search"]
    return [_redact(e, _SEARCH_KEYS, user["sensitive"]) for e in evs[-limit:]][::-1]


def recent_additions(request: Request, limit: int = Query(50, ge=1, le=1000)) -> list[dict]:
    user = _user(request)
    evs = events.read_events("indexing")
    evs = [e for e in evs if e.get("type") == "doc_upsert"]
    return [_redact(e, _UPSERT_KEYS, user["sensitive"]) for e in evs[-limit:]][::-1]


def error_log(request: Request, limit: int = Query(100, ge=1, le=1000)) -> list[dict]:
    user = _user(request)
    evs = events.read_events("api") + events.read_events("indexing")
    evs = [e for e in evs if e.get("type") == "error"]
    evs.sort(key=lambda e: e.get("ts", ""))
    return [_redact(e, _ERROR_KEYS, user["sensitive"]) for e in evs[-limit:]][::-1]