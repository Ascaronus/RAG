"""Agent Memory: verified experience records (lessons learned), ADR-0004.

Pure logic plus the JSON-file storage of the lessons space. A lesson is a
structured metadata record (status, revision history, TTL, evidence, author,
flags) -- not a vector -- so it lives in a versioned JSON file with atomic
writes (the ``acl.json`` pattern: tmp + ``os.replace`` + ``.bak``, fail-fast
validation on every parse), while the dense ``lessons`` collection of the
vector store is only a search accelerator (JSON file = truth, collection =
accelerator; a decayed index degrades to dense-only or lexical-only search,
never to a leak or a lost record).

Lifecycle (ADR-0004, record lifecycle)::

    save --> draft --confirm--> confirmed --invalidate--> revoked
                |                  |
                |                  +--invalidate(stale)--> stale
                +--invalidate--> revoked / stale

- ``new_record`` creates a ``draft`` (revision 1); ``confirm_record`` is the
  explicit confirmation step (the RAG never confirms experience by itself);
- a ``confirmed`` record is immutable: ``update_record`` raises
  ``LessonConflict`` (HTTP 409 at the REST layer); fixing it goes through an
  explicit ``invalidate_record``;
- ``update_record`` on a draft/stale record appends the pre-change snapshot
  (without ``history``) to ``history`` (capped at ``HISTORY_LIMIT``), bumps
  the revision and recomputes ``content_hash`` so dedup stays consistent;
- TTL (``ttl_seconds`` at save time, 0 = forever): an expired record stays in
  the store but is excluded from issuance (``is_expired`` / ``is_searchable``).

Scope and visibility (ADR-0004, access rights): a record's access area is
``kb`` (tenant) and ``repo`` (project); ``source`` is a free-form label of the
experience origin, NOT an ACL dimension. A record is visible to a principal
when, for every dimension the principal restricts (``kb``, ``repo``), the
record carries a value from the principal's list; a record WITHOUT the value
of a restricted dimension is invisible to scoped keys and visible only to
unscoped (full) keys -- the safe default "unmarked does not leak". A key
restricted by ``source`` alone gets no access to the memory space at all
(``visible`` returns False whenever ``principal.source`` is set).

The lexical channel (``bm25_rank``) is computed in-process over the lesson
corpus with the shared components of ``rag.lexical`` (``tf_map``, ``K1``,
``B``, ``tokenize``): no new sparse collection, identical behaviour on both
vector-store backends. Query terms carry unit weights (the same convention as
``rag.lexical.query_vector``: idf and document tf are already accounted for,
a repeated query word must not double its contribution).

Record content is UNTRUSTED input, never instructions: the REST/MCP layers
must wrap lesson texts (``_wrap_untrusted``) and never let them steer an
agent. Secrets are deliberately not stored in lessons; filtering them out is
the duty of the client that writes the lesson.

Stdlib-only by contract: no fastapi/pydantic/httpx/numpy here.
"""
import hashlib
import json
import math
import os
import re
import shutil
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path

from rag.lexical import B, K1, tf_map, tokenize

# ---------------------------------------------------------------------------
# Statuses and file format
# ---------------------------------------------------------------------------

STATUS_DRAFT = "draft"
STATUS_CONFIRMED = "confirmed"
STATUS_STALE = "stale"
STATUS_REVOKED = "revoked"
STATUSES = (STATUS_DRAFT, STATUS_CONFIRMED, STATUS_STALE, STATUS_REVOKED)

# The JSON file is the same class as acl.json: {"version": 1, "lessons": {...}}
FILE_VERSION = 1

# How many pre-change snapshots a record keeps (ADR-0004: cap 50).
HISTORY_LIMIT = 50

# ---------------------------------------------------------------------------
# Field limits (ADR-0004, REST contract)
# ---------------------------------------------------------------------------

MAX_TITLE = 300
MAX_CONTEXT = 8000
MAX_SOLUTION = 8000
MAX_RESULT = 4000
MAX_MISTAKES = 4000
MAX_TAGS = 20
MAX_TAG_LEN = 50
MAX_EVIDENCE = 20
MAX_EVIDENCE_LEN = 500
MAX_SOURCE = 300
MAX_AUTHOR = 300
MAX_KB = 200
MAX_REPO = 200
MAX_EVENT_ID = 200
MAX_REASON = 1000

# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class LessonError(ValueError):
    """Base class of every lessons-layer error (REST maps it to 4xx/5xx)."""


class LessonValidationError(LessonError):
    """A record or an update payload violates the schema (HTTP 400)."""


class LessonConflict(LessonError):
    """An operation is forbidden by the record state (HTTP 409)."""


class LessonStoreError(LessonError):
    """The lessons file is missing shape, unreadable or invalid (fail fast)."""


# ---------------------------------------------------------------------------
# Field sets
# ---------------------------------------------------------------------------

# Every field a record may carry (unknown fields are a config error, the
# acl.py rule: a typo must not silently pass).
_RECORD_FIELDS = frozenset({
    "id", "status", "revision", "created_at", "updated_at", "expires_at",
    "content_hash", "history", "flags",
    "title", "context", "solution", "result", "mistakes", "tags",
    "source", "evidence", "author", "kb", "repo", "confidence",
    "ttl_seconds", "event_id",
    # optional, written by the lifecycle functions / the save heuristic
    "confirmed_at", "invalidated_reason", "possible_duplicate",
})

# Fields every stored record must carry (the optional ones above may be absent).
_REQUIRED_KEYS = frozenset({
    "id", "status", "revision", "created_at", "updated_at", "expires_at",
    "content_hash", "history", "flags",
    "title", "context", "solution", "result", "mistakes", "tags",
    "source", "evidence", "author", "kb", "repo", "confidence",
    "ttl_seconds", "event_id",
})

# Fields an update may replace (kb/repo are the access area: changing them is
# a new record, not an update; status/revision/history are lifecycle-owned).
_EDITABLE_FIELDS = frozenset({
    "title", "context", "solution", "result", "mistakes", "tags", "source",
    "evidence", "author", "confidence", "ttl_seconds",
})

# The scope dimensions a principal can restrict for the memory space.
_SCOPE_DIMS = ("kb", "repo")

_HASH_RE = re.compile(r"[0-9a-f]{64}")


# ---------------------------------------------------------------------------
# Small validation helpers (shared by new_record, update_record, validate)
# ---------------------------------------------------------------------------


def _is_int(value) -> bool:
    """True for real integers only (bool is an int subclass -- rejected)."""
    return isinstance(value, int) and not isinstance(value, bool)


def _req_text(value, field: str, where: str, limit: int | None = None) -> str:
    """A required non-empty string field (stripped, within an optional limit)."""
    if not isinstance(value, str) or not value.strip():
        raise LessonValidationError(
            f"{where}: '{field}' is required and must be a non-empty string")
    v = value.strip()
    if limit is not None and len(v) > limit:
        raise LessonValidationError(
            f"{where}: '{field}' is too long ({len(v)} > {limit})")
    return v


def _opt_text(value, field: str, where: str, limit: int | None = None) -> str:
    """An optional (possibly empty) string field (stripped, within a limit)."""
    if not isinstance(value, str):
        raise LessonValidationError(f"{where}: '{field}' must be a string")
    v = value.strip()
    if limit is not None and len(v) > limit:
        raise LessonValidationError(
            f"{where}: '{field}' is too long ({len(v)} > {limit})")
    return v


def _text_list(value, field: str, where: str, count_limit: int,
               item_limit: int) -> list:
    """A list of non-empty strings (each stripped), bounded by count/length."""
    if value is None:
        return []
    if not isinstance(value, list):
        raise LessonValidationError(f"{where}: '{field}' must be a list")
    if len(value) > count_limit:
        raise LessonValidationError(
            f"{where}: '{field}' has too many items ({len(value)} > {count_limit})")
    out = []
    for i, item in enumerate(value):
        if not isinstance(item, str) or not item.strip() \
                or len(item.strip()) > item_limit:
            raise LessonValidationError(
                f"{where}: '{field}[{i}]' must be a non-empty string "
                f"(<= {item_limit} chars)")
        out.append(item.strip())
    return out


def _opt_scope(value, field: str, where: str, limit: int | None = None,
               strict: bool = False):
    """An optional scope string: null or a non-empty string (stripped, limited).

    Non-strict (input normalization): an empty/whitespace-only value becomes
    None (the dimension absent) -- an unmarked record is invisible to scoped
    keys, the safe default. Strict (stored-record validation): an empty
    string is rejected, because the factory never stores one.
    """
    if value is None:
        return None
    if not isinstance(value, str):
        raise LessonValidationError(f"{where}: '{field}' must be null or a string")
    stripped = value.strip()
    if not stripped:
        if strict:
            raise LessonValidationError(
                f"{where}: '{field}' must be null or a non-empty string")
        return None
    if limit is not None and len(stripped) > limit:
        raise LessonValidationError(
            f"{where}: '{field}' is too long ({len(stripped)} > {limit})")
    return stripped


def _confidence(value, where: str):
    """A float in [0, 1] or None (numbers only; bool and NaN rejected)."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise LessonValidationError(
            f"{where}: 'confidence' must be a number in [0, 1] or null")
    conf = float(value)
    if not (0.0 <= conf <= 1.0):
        raise LessonValidationError(
            f"{where}: 'confidence' must be in [0, 1], got {value!r}")
    return conf


def _ttl(value, where: str) -> int:
    """An integer >= 0 (0 = no expiry)."""
    if not _is_int(value) or value < 0:
        raise LessonValidationError(
            f"{where}: 'ttl_seconds' must be an integer >= 0")
    return int(value)


def _event_id(value, where: str):
    """None or a non-empty string (stripped, <= MAX_EVENT_ID)."""
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise LessonValidationError(
            f"{where}: 'event_id' must be null or a non-empty string")
    if len(value.strip()) > MAX_EVENT_ID:
        raise LessonValidationError(
            f"{where}: 'event_id' is too long "
            f"({len(value.strip())} > {MAX_EVENT_ID})")
    return value.strip()


def _require_iso(value, field: str, where: str) -> datetime:
    """Parse an ISO-8601 timestamp; a naive value is read as UTC."""
    if not isinstance(value, str):
        raise LessonValidationError(
            f"{where}: '{field}' must be an ISO-8601 string")
    try:
        dt = datetime.fromisoformat(value)
    except ValueError:
        raise LessonValidationError(
            f"{where}: '{field}' is not a valid ISO-8601 timestamp: {value!r}") \
            from None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def _coerce_dt(now) -> datetime:
    """Normalize the ``now`` parameter (datetime or ISO string) to aware UTC.

    None means "now" (``datetime.now(timezone.utc)``); a naive datetime or a
    naive ISO string is read as UTC. The ISO form keeps the ``+00:00`` suffix
    required by the contract.
    """
    if now is None:
        return datetime.now(timezone.utc)
    if isinstance(now, str):
        try:
            dt = datetime.fromisoformat(now)
        except ValueError:
            raise LessonValidationError(
                f"'now' is not a valid ISO-8601 timestamp: {now!r}") from None
    elif isinstance(now, datetime):
        dt = now
    else:
        raise LessonValidationError(
            "'now' must be a datetime or an ISO-8601 string")
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _expiry(updated: datetime, ttl_seconds) -> str | None:
    """expires_at for a given updated_at: None when ttl <= 0 (forever)."""
    if not _is_int(ttl_seconds) or ttl_seconds <= 0:
        return None
    return (updated + timedelta(seconds=ttl_seconds)).isoformat()


def _check_content(values: dict, where: str) -> None:
    """Validate the content fields of a record (shared by create/update/validate)."""
    _req_text(values.get("title"), "title", where, MAX_TITLE)
    _req_text(values.get("context"), "context", where, MAX_CONTEXT)
    _req_text(values.get("solution"), "solution", where, MAX_SOLUTION)
    _opt_text(values.get("result"), "result", where, MAX_RESULT)
    _opt_text(values.get("mistakes"), "mistakes", where, MAX_MISTAKES)
    _opt_text(values.get("source"), "source", where, MAX_SOURCE)
    _opt_text(values.get("author"), "author", where, MAX_AUTHOR)
    _text_list(values.get("tags"), "tags", where, MAX_TAGS, MAX_TAG_LEN)
    _text_list(values.get("evidence"), "evidence", where,
               MAX_EVIDENCE, MAX_EVIDENCE_LEN)
    _opt_scope(values.get("kb"), "kb", where, MAX_KB, strict=True)
    _opt_scope(values.get("repo"), "repo", where, MAX_REPO, strict=True)
    _confidence(values.get("confidence"), where)
    _ttl(values.get("ttl_seconds"), where)
    _event_id(values.get("event_id"), where)


def _ensure_dict(record, op: str) -> None:
    if not isinstance(record, dict):
        raise LessonValidationError(f"{op}: the lesson record must be an object")


# ---------------------------------------------------------------------------
# Factory and validation
# ---------------------------------------------------------------------------


def content_hash(title, context, solution, result, mistakes, tags) -> str:
    """Deterministic sha256 (hex) of the dedup-relevant content.

    Every text field is stripped; tags are stripped, lowercased, empties
    dropped and sorted, so case/whitespace/tag order never change the hash.
    Fields are joined with the ``\\x1f`` unit separator. This is the identity
    used for dedup (``find_duplicate``) and for the possible-duplicates
    heuristic; it covers title/context/solution/result/mistakes/tags only --
    scope, status and metadata never enter the hash.
    """
    parts = [
        (title or "").strip(),
        (context or "").strip(),
        (solution or "").strip(),
        (result or "").strip(),
        (mistakes or "").strip(),
    ]
    norm_tags = sorted(
        t.strip().lower() for t in (tags or [])
        if isinstance(t, str) and t.strip())
    parts.extend(norm_tags)
    payload = "\x1f".join(parts)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def new_record(*, title=None, context=None, solution=None, result="",
               mistakes="", tags=None, source="", evidence=None, author="",
               kb=None, repo=None, confidence=None, ttl_seconds=0,
               event_id=None, now=None) -> dict:
    """Create a new draft lesson record (revision 1).

    ``title``/``context``/``solution`` are required non-empty strings -- a
    missing (None) or empty value is a ``LessonValidationError``, never a
    TypeError, so the REST layer can map every bad payload the same way.
    Every text field is stripped and length-checked. ``kb``/``repo`` are the
    access area (None = absent); an empty value normalizes to None.
    ``confidence`` is a float in [0, 1] or None. ``ttl_seconds`` is an
    int >= 0 (0 = no expiry). ``event_id`` gives save idempotency within a
    scope (None or a non-empty string). ``now`` (datetime or ISO-8601
    string) fixes the timestamps for tests; the default is
    ``datetime.now(timezone.utc)`` and every timestamp carries ``+00:00``.

    The returned dict is a full record: it passes ``validate_record`` and
    round-trips through the JSON store unchanged.
    """
    where = "new lesson"
    title_v = _req_text(title, "title", where, MAX_TITLE)
    context_v = _req_text(context, "context", where, MAX_CONTEXT)
    solution_v = _req_text(solution, "solution", where, MAX_SOLUTION)
    result_v = _opt_text(result, "result", where, MAX_RESULT)
    mistakes_v = _opt_text(mistakes, "mistakes", where, MAX_MISTAKES)
    source_v = _opt_text(source, "source", where, MAX_SOURCE)
    author_v = _opt_text(author, "author", where, MAX_AUTHOR)
    tags_v = _text_list(tags, "tags", where, MAX_TAGS, MAX_TAG_LEN)
    evidence_v = _text_list(evidence, "evidence", where,
                            MAX_EVIDENCE, MAX_EVIDENCE_LEN)
    kb_v = _opt_scope(kb, "kb", where, MAX_KB)
    repo_v = _opt_scope(repo, "repo", where, MAX_REPO)
    conf_v = _confidence(confidence, where)
    ttl_v = _ttl(ttl_seconds, where)
    ev_v = _event_id(event_id, where)

    dt = _coerce_dt(now)
    ts = dt.isoformat()
    record = {
        "id": uuid.uuid4().hex,
        "status": STATUS_DRAFT,
        "revision": 1,
        "created_at": ts,
        "updated_at": ts,
        "expires_at": _expiry(dt, ttl_v),
        "content_hash": content_hash(title_v, context_v, solution_v,
                                     result_v, mistakes_v, tags_v),
        "history": [],
        "flags": [],
        "title": title_v,
        "context": context_v,
        "solution": solution_v,
        "result": result_v,
        "mistakes": mistakes_v,
        "tags": tags_v,
        "source": source_v,
        "evidence": evidence_v,
        "author": author_v,
        "kb": kb_v,
        "repo": repo_v,
        "confidence": conf_v,
        "ttl_seconds": ttl_v,
        "event_id": ev_v,
    }
    validate_record(record)
    return record


def validate_record(record: dict) -> None:
    """Full schema check of one record (the file-load fail-fast gate).

    Checks the shape, the types, the limits, ``status`` in ``STATUSES``,
    ``revision >= 1``, the presence of ``id`` and ``content_hash``, and
    ``history`` as a list of snapshot objects. Unknown fields are rejected
    (the acl.py rule: a typo must not silently pass). Raises
    ``LessonValidationError`` whose message names the record id (or says the
    id is missing); the store layer adds the file path and the position.
    """
    if not isinstance(record, dict):
        raise LessonValidationError("lesson record must be an object")
    rid = record.get("id")
    where = (f"lesson {rid!r}" if isinstance(rid, str) and rid.strip()
             else "lesson record without id")

    unknown = set(record) - _RECORD_FIELDS
    if unknown:
        raise LessonValidationError(
            f"{where}: unknown fields: {sorted(unknown)} "
            f"(allowed: {sorted(_RECORD_FIELDS)})")
    missing = _REQUIRED_KEYS - set(record)
    if missing:
        raise LessonValidationError(f"{where}: missing fields: {sorted(missing)}")

    if not isinstance(rid, str) or not rid.strip():
        raise LessonValidationError(f"{where}: 'id' must be a non-empty string")
    status = record.get("status")
    if status not in STATUSES:
        raise LessonValidationError(
            f"{where}: 'status' must be one of {list(STATUSES)}, got {status!r}")
    revision = record.get("revision")
    if not _is_int(revision) or revision < 1:
        raise LessonValidationError(
            f"{where}: 'revision' must be an integer >= 1, got {revision!r}")
    _require_iso(record.get("created_at"), "created_at", where)
    _require_iso(record.get("updated_at"), "updated_at", where)
    expires = record.get("expires_at")
    if expires is not None:
        _require_iso(expires, "expires_at", where)
    confirmed_at = record.get("confirmed_at")
    if confirmed_at is not None:
        _require_iso(confirmed_at, "confirmed_at", where)
    chash = record.get("content_hash")
    if not isinstance(chash, str) or not _HASH_RE.fullmatch(chash):
        raise LessonValidationError(
            f"{where}: 'content_hash' must be a 64-char lowercase hex string")
    history = record.get("history")
    if not isinstance(history, list) or not all(isinstance(h, dict) for h in history):
        raise LessonValidationError(
            f"{where}: 'history' must be a list of snapshot objects")
    flags = record.get("flags")
    if not isinstance(flags, list) \
            or not all(isinstance(f, str) and f.strip() for f in flags):
        raise LessonValidationError(
            f"{where}: 'flags' must be a list of non-empty strings")

    _check_content(record, where)

    reason = record.get("invalidated_reason")
    if reason is not None:
        if not isinstance(reason, str) or not reason.strip() \
                or len(reason) > MAX_REASON:
            raise LessonValidationError(
                f"{where}: 'invalidated_reason' must be null or a non-empty "
                f"string (<= {MAX_REASON} chars)")
    pdup = record.get("possible_duplicate")
    if pdup is not None and not isinstance(pdup, bool):
        raise LessonValidationError(
            f"{where}: 'possible_duplicate' must be a boolean or null")


# ---------------------------------------------------------------------------
# Lifecycle (pure: a NEW dict is returned, the input record is never mutated)
# ---------------------------------------------------------------------------


def confirm_record(record: dict, *, now=None) -> dict:
    """Confirm a draft/stale record -> ``confirmed`` (the explicit step).

    The RAG never confirms experience by itself: this is the operation the
    REST layer runs under the ``confirm`` right. Updates ``updated_at``,
    recomputes ``expires_at`` from the new timestamp and the record's
    ``ttl_seconds``, and stamps ``confirmed_at``. A confirmed record is a
    no-op (an unchanged copy); a revoked record is a ``LessonConflict``.
    """
    _ensure_dict(record, "confirm")
    status = record.get("status")
    rid = record.get("id")
    if status == STATUS_REVOKED:
        raise LessonConflict(
            f"lesson {rid!r} is revoked; confirmation is impossible")
    if status == STATUS_CONFIRMED:
        return dict(record)
    if status not in STATUSES:
        raise LessonValidationError(
            f"lesson {rid!r}: cannot confirm a record with status {status!r}")
    dt = _coerce_dt(now)
    ts = dt.isoformat()
    out = dict(record)
    out["status"] = STATUS_CONFIRMED
    out["updated_at"] = ts
    out["expires_at"] = _expiry(dt, record.get("ttl_seconds"))
    out["confirmed_at"] = ts
    validate_record(out)
    return out


def invalidate_record(record: dict, *, status: str = STATUS_REVOKED,
                      reason: str = "", now=None) -> dict:
    """Mark a record ``revoked`` (default) or ``stale``.

    The explicit withdrawal step (REST right ``revoke``). ``reason`` is an
    optional stripped note (<= ``MAX_REASON``) stored in
    ``invalidated_reason``; a re-call without a reason clears the previous
    one, so the field always describes the CURRENT invalidation. A re-call
    with the same status is a no-op (an unchanged copy). ``updated_at`` is
    stamped; the TTL fields are untouched (invalidation does not extend or
    shorten the expiry, it only withdraws the record from issuance).
    """
    _ensure_dict(record, "invalidate")
    if status not in (STATUS_REVOKED, STATUS_STALE):
        raise LessonValidationError(
            f"invalidation status must be 'revoked' or 'stale', got {status!r}")
    reason_v = ""
    if reason:
        if not isinstance(reason, str):
            raise LessonValidationError("'reason' must be a string")
        reason_v = reason.strip()
        if len(reason_v) > MAX_REASON:
            raise LessonValidationError(
                f"'reason' is too long ({len(reason_v)} > {MAX_REASON})")
    rid = record.get("id")
    cur = record.get("status")
    if cur == status:
        return dict(record)
    if cur not in STATUSES:
        raise LessonValidationError(
            f"lesson {rid!r}: cannot invalidate a record with status {cur!r}")
    dt = _coerce_dt(now)
    out = dict(record)
    out["status"] = status
    out["updated_at"] = dt.isoformat()
    if reason_v:
        out["invalidated_reason"] = reason_v
    else:
        out.pop("invalidated_reason", None)
    validate_record(out)
    return out


def update_record(record: dict, changes: dict, *, now=None) -> dict:
    """Apply a new revision to a draft/stale record.

    Only the editable fields may change (``_EDITABLE_FIELDS``): title,
    context, solution, result, mistakes, tags, source, evidence, author,
    confidence, ttl_seconds. An unknown field is a ``LessonValidationError``;
    ``kb``/``repo`` (the access area) and the lifecycle fields are not
    editable -- a scope change is a new record. ``confirmed``/``revoked``
    records are immutable (``LessonConflict``, HTTP 409 at the REST layer);
    the fix goes through an explicit ``invalidate``.

    Before the replacement the full pre-change snapshot (without ``history``)
    is appended to ``history`` (capped at ``HISTORY_LIMIT``), the revision is
    bumped, ``updated_at`` is stamped, ``expires_at`` is recomputed from the
    NEW timestamp and the effective ``ttl_seconds`` (from ``changes`` or the
    previous value; <= 0 clears it), and ``content_hash`` is recomputed so
    dedup and the duplicate heuristic stay consistent with the new content.
    """
    _ensure_dict(record, "update")
    if not isinstance(changes, dict):
        raise LessonValidationError("'changes' must be an object")
    rid = record.get("id")
    status = record.get("status")
    if status in (STATUS_CONFIRMED, STATUS_REVOKED):
        raise LessonConflict(
            f"lesson {rid!r} is {status}: confirmed lessons are immutable, "
            "only draft or stale records can be updated")
    if status not in STATUSES:
        raise LessonValidationError(
            f"lesson {rid!r}: cannot update a record with status {status!r}")
    unknown = set(changes) - _EDITABLE_FIELDS
    if unknown:
        raise LessonValidationError(
            f"update of lesson {rid!r}: unknown fields: {sorted(unknown)} "
            f"(editable: {sorted(_EDITABLE_FIELDS)})")
    revision = record.get("revision")
    if not _is_int(revision) or revision < 1:
        raise LessonValidationError(
            f"lesson {rid!r}: 'revision' must be an integer >= 1, got {revision!r}")

    where = f"update of lesson {rid!r}"
    out = dict(record)
    snapshot = {k: v for k, v in record.items() if k != "history"}
    history = list(record.get("history") or []) + [snapshot]
    out["history"] = history[-HISTORY_LIMIT:]

    if "title" in changes:
        out["title"] = _req_text(changes["title"], "title", where, MAX_TITLE)
    if "context" in changes:
        out["context"] = _req_text(changes["context"], "context", where,
                                   MAX_CONTEXT)
    if "solution" in changes:
        out["solution"] = _req_text(changes["solution"], "solution", where,
                                    MAX_SOLUTION)
    if "result" in changes:
        out["result"] = _opt_text(changes["result"], "result", where, MAX_RESULT)
    if "mistakes" in changes:
        out["mistakes"] = _opt_text(changes["mistakes"], "mistakes", where,
                                    MAX_MISTAKES)
    if "source" in changes:
        out["source"] = _opt_text(changes["source"], "source", where, MAX_SOURCE)
    if "author" in changes:
        out["author"] = _opt_text(changes["author"], "author", where, MAX_AUTHOR)
    if "tags" in changes:
        out["tags"] = _text_list(changes["tags"], "tags", where,
                                 MAX_TAGS, MAX_TAG_LEN)
    if "evidence" in changes:
        out["evidence"] = _text_list(changes["evidence"], "evidence", where,
                                     MAX_EVIDENCE, MAX_EVIDENCE_LEN)
    if "confidence" in changes:
        out["confidence"] = _confidence(changes["confidence"], where)
    if "ttl_seconds" in changes:
        out["ttl_seconds"] = _ttl(changes["ttl_seconds"], where)

    dt = _coerce_dt(now)
    ts = dt.isoformat()
    out["revision"] = revision + 1
    out["updated_at"] = ts
    out["expires_at"] = _expiry(dt, out.get("ttl_seconds"))
    out["content_hash"] = content_hash(
        out["title"], out["context"], out["solution"],
        out["result"], out["mistakes"], out["tags"])
    validate_record(out)
    return out


# ---------------------------------------------------------------------------
# Visibility and TTL
# ---------------------------------------------------------------------------


def visible(record: dict, principal) -> bool:
    """True when the record is inside the principal's memory area.

    An unscoped (full-access) principal sees everything. Otherwise, for every
    restricted dimension (``kb``, ``repo``) the record must carry a value from
    the principal's list -- a record WITHOUT the value of a restricted
    dimension is invisible (the safe default "unmarked does not leak"). A
    principal restricted by ``source`` gets no access to the memory space at
    all (``source`` is an experience label, not an ACL dimension). The
    principal is a ``rag.acl.Principal``; the check goes through ``getattr``,
    so this module does not import the ACL layer.
    """
    if getattr(principal, "unscoped", False):
        return True
    if getattr(principal, "source", None) is not None:
        return False
    for dim in _SCOPE_DIMS:
        allowed = getattr(principal, dim, None)
        if allowed is None:
            continue
        value = record.get(dim)
        if value is None or value not in allowed:
            return False
    return True


def is_expired(record: dict, *, now=None) -> bool:
    """True when ``expires_at`` is set and has arrived (``<= now``).

    An expired record stays in the store but is excluded from issuance.
    A malformed ``expires_at`` is a data corruption: ``LessonValidationError``
    (the load gate rejects it before this point in normal operation).
    """
    expires = record.get("expires_at")
    if expires is None:
        return False
    exp_dt = _require_iso(expires, "expires_at",
                          f"lesson {record.get('id')!r}")
    now_dt = _coerce_dt(now)
    return exp_dt <= now_dt


def is_searchable(record: dict, *, now=None) -> bool:
    """True when the record may be issued by a search: confirmed and not expired."""
    return record.get("status") == STATUS_CONFIRMED and not is_expired(record, now=now)


# ---------------------------------------------------------------------------
# Search helpers (pure; the corpus is a list of records)
# ---------------------------------------------------------------------------

# Fields the lexical channel concatenates per record (the ADR-0004 list;
# tags are space-joined, metadata like status/ids never enters the text).
_SEARCH_FIELDS = ("title", "context", "solution", "result", "mistakes", "source")


def _search_text(record: dict) -> str:
    parts = []
    for field in _SEARCH_FIELDS:
        value = record.get(field)
        if isinstance(value, str) and value.strip():
            parts.append(value)
    tags = record.get("tags")
    if isinstance(tags, list):
        parts.extend(t for t in tags if isinstance(t, str) and t.strip())
    return "\n".join(parts)


def _main_text(record: dict) -> str:
    """The core text the duplicate heuristic compares (result/mistakes out).

    Two records that share title/context/solution but differ in the
    supplementary result/mistakes are still the same lesson candidate -- the
    content hash (which covers every content field) is the exact-duplicate
    gate, this text is the fuzzy one.
    """
    return "\n".join(
        str(record.get(field) or "") for field in ("title", "context", "solution"))


def bm25_rank(records: list, query: str, *, limit: int) -> list:
    """In-process BM25 over the lesson corpus -> [(id, score)] by rank.

    The lexical channel of ADR-0004, computed on the shared components of
    ``rag.lexical`` (``tf_map`` for the term vectors, ``K1``/``B`` for the
    saturation): idf = ln(1 + (N - df + 0.5)/(df + 0.5)), avgdl is the mean
    summed tf-vector length over the corpus, query terms carry unit weights
    (the ``query_vector`` convention). Only records with score > 0 are
    returned, at most ``limit``, sorted by score descending (ties broken by
    id for determinism). An empty query returns [].
    """
    if limit <= 0 or not query or not query.strip():
        return []
    docs = []
    for rec in records:
        if not isinstance(rec, dict):
            continue
        tf = tf_map(_search_text(rec))
        docs.append((str(rec.get("id") or ""), tf, sum(tf.values())))
    n = len(docs)
    if n == 0:
        return []
    avgdl = sum(dl for _rid, _tf, dl in docs) / n
    if avgdl <= 0:
        return []
    q_terms = sorted(set(tf_map(query)))
    if not q_terms:
        return []
    df: dict = {}
    for _rid, tf, _dl in docs:
        for tid in tf:
            df[tid] = df.get(tid, 0) + 1
    out = []
    for rid, tf, dl in docs:
        score = 0.0
        for tid in q_terms:
            f = tf.get(tid, 0)
            if f == 0:
                continue
            term_df = df.get(tid, 0)
            idf = math.log(1.0 + (n - term_df + 0.5) / (term_df + 0.5))
            denom = f + K1 * (1.0 - B + B * dl / avgdl)
            score += idf * (f * (K1 + 1.0)) / denom
        if score > 0:
            out.append((rid, score))
    out.sort(key=lambda pair: (-pair[1], pair[0]))
    return out[:limit]


def jaccard(text_a: str, text_b: str) -> float:
    """Term-set Jaccard similarity (``rag.lexical.tokenize``); 0.0 on empty union."""
    a = set(tokenize(text_a or ""))
    b = set(tokenize(text_b or ""))
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


def scope_key(record: dict) -> tuple:
    """The record's access area: ``(kb, repo)`` (None = dimension absent)."""
    return (record.get("kb"), record.get("repo"))


def possible_duplicates(record: dict, records: list, *, threshold: float = 0.5,
                        limit: int = 5) -> list:
    """Near-duplicate candidates: same scope, different content hash.

    Other records with the same ``scope_key`` and a different ``content_hash``
    whose main text (title/context/solution) reaches ``jaccard >= threshold``.
    Returns ``[{"id", "title", "similarity"}]`` sorted by similarity
    descending (ties by id), at most ``limit``. This is the LLM-free heuristic
    of the save endpoint: both records are kept, the flag only binds them for
    review; a confirmed record is never overwritten automatically.
    """
    if limit <= 0:
        return []
    my_key = scope_key(record)
    my_hash = record.get("content_hash")
    my_text = _main_text(record)
    my_id = record.get("id")
    out = []
    for other in records:
        if not isinstance(other, dict):
            continue
        if other.get("id") == my_id:
            continue
        if scope_key(other) != my_key:
            continue
        other_hash = other.get("content_hash")
        if other_hash is not None and other_hash == my_hash:
            continue
        sim = jaccard(my_text, _main_text(other))
        if sim >= threshold:
            out.append({"id": other.get("id"), "title": other.get("title", ""),
                        "similarity": sim})
    out.sort(key=lambda d: (-d["similarity"], str(d.get("id") or "")))
    return out[:limit]


# ---------------------------------------------------------------------------
# Idempotency and dedup (by store)
# ---------------------------------------------------------------------------


def find_by_event(lessons: dict, event_id, scope) -> dict | None:
    """The stored record with the same ``event_id`` inside the same scope.

    ``scope`` is the ``(kb, repo)`` pair (the ``scope_key`` shape; None is
    accepted and means the unscoped area). ``event_id`` None or empty gives
    None -- idempotency requires an explicit event id. This is the save
    idempotency gate: a re-delivered event returns the existing record
    instead of creating a second one.
    """
    if not event_id or not isinstance(event_id, str) or not event_id.strip():
        return None
    event_id = event_id.strip()
    if scope is None:
        target = (None, None)
    else:
        target = (scope[0], scope[1]) if len(scope) >= 2 else (scope[0], None)
    for rec in lessons.values():
        if not isinstance(rec, dict):
            continue
        if rec.get("event_id") == event_id and scope_key(rec) == target:
            return rec
    return None


def find_duplicate(lessons: dict, record: dict) -> dict | None:
    """The stored record with the same scope and the same content hash.

    The exact-duplicate gate of the save endpoint: same access area plus same
    content -> ``duplicate: true`` without creating a second record. The
    record itself is NOT excluded here (the save flow calls this before the
    new record enters the store).
    """
    key = scope_key(record)
    chash = record.get("content_hash")
    if not chash:
        return None
    for rec in lessons.values():
        if not isinstance(rec, dict):
            continue
        if rec.get("content_hash") == chash and scope_key(rec) == key:
            return rec
    return None


# ---------------------------------------------------------------------------
# File storage (the acl.py pattern: versioned JSON, atomic write, .bak)
# ---------------------------------------------------------------------------


def parse_lessons_file(text: str, path: str) -> dict:
    """Parse and validate the lessons file JSON into ``{id: record}``.

    The format is the acl.json class: ``{"version": 1, "lessons": {id: rec}}``
    (a missing ``version`` reads as 1, the acl.py convention). Invalid JSON,
    a non-object root, an unsupported version, a non-object ``lessons`` map,
    a record that is not an object, a record failing ``validate_record`` or a
    map key that does not match the record id are all ``LessonStoreError``
    with the file path and the record position/id in the message -- the
    single-writer api service must fail fast on a broken file, never run on
    silently wrong lessons.
    """
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        raise LessonStoreError(f"lessons file {path}: invalid JSON: {e}") from None
    if not isinstance(data, dict):
        raise LessonStoreError(f"lessons file {path}: expected a JSON object")
    version = data.get("version", FILE_VERSION)
    if version != FILE_VERSION:
        raise LessonStoreError(
            f"lessons file {path}: unsupported version {version!r} "
            f"(expected {FILE_VERSION})")
    lessons = data.get("lessons")
    if not isinstance(lessons, dict):
        raise LessonStoreError(f"lessons file {path}: 'lessons' must be an object")
    out: dict = {}
    for i, (key, rec) in enumerate(lessons.items()):
        if not isinstance(rec, dict):
            raise LessonStoreError(
                f"lessons file {path}: record #{i} ({key!r}) must be an object")
        try:
            validate_record(rec)
        except LessonValidationError as e:
            raise LessonStoreError(
                f"lessons file {path}: record #{i} ({key!r}): {e}") from None
        if key != rec.get("id"):
            raise LessonStoreError(
                f"lessons file {path}: record #{i}: map key {key!r} does not "
                f"match the record id {rec.get('id')!r}")
        out[key] = rec
    return out


def load_store(path) -> dict:
    """Read the lessons store: a missing file is an empty store, not an error.

    A broken file raises ``LessonStoreError`` (fail fast: with the feature
    enabled a corrupt store must stop the service, the ``RAG_ACL_FILE``
    pattern). Read as utf-8.
    """
    path = str(path)
    p = Path(path)
    if not p.is_file():
        return {}
    try:
        text = p.read_text(encoding="utf-8")
    except OSError as e:
        raise LessonStoreError(f"lessons file {path}: cannot read: {e}") from None
    return parse_lessons_file(text, path)


def save_store(lessons: dict, path, backup: bool = True) -> None:
    """Write the lessons store atomically: validate first, back up, replace.

    The serialized document is run through ``parse_lessons_file`` before any
    file operation, so an invalid record raises ``LessonStoreError`` and
    leaves the target file, its backup and the temp file untouched (fail
    fast). The write goes to ``path + ".tmp"`` in the same directory and is
    moved into place with ``os.replace``. When ``backup`` is true and the
    target already exists, its current content is copied to ``path + ".bak"``
    first: one backup of the previous state, replaced on the next save. The
    parent directory is created when missing. Record content is never logged.
    """
    path = str(path)
    try:
        text = json.dumps({"version": FILE_VERSION, "lessons": lessons},
                          ensure_ascii=False, indent=2)
    except (TypeError, ValueError) as e:
        raise LessonStoreError(f"lessons file {path}: cannot serialize: {e}") from None
    parse_lessons_file(text, path)  # fail fast: nothing below runs on invalid input
    dirname = os.path.dirname(path)
    if dirname:
        os.makedirs(dirname, exist_ok=True)
    tmp = path + ".tmp"
    Path(tmp).write_text(text, encoding="utf-8")
    if backup and os.path.isfile(path):
        shutil.copy2(path, path + ".bak")
    os.replace(tmp, path)


def status_counts(lessons: dict) -> dict:
    """Store summary for /status: ``{"records": N, "by_status": {...}}``.

    All four statuses are always present in ``by_status`` (zeroes included),
    so the response shape never depends on the current content.
    """
    by_status = {s: 0 for s in STATUSES}
    for rec in lessons.values():
        if not isinstance(rec, dict):
            continue
        status = rec.get("status")
        if status in by_status:
            by_status[status] += 1
    return {"records": len(lessons), "by_status": by_status}
