"""Indexing schedule: the activity-window arithmetic (plan item 20).

Pure functions over ``(now, spec)`` — no env reads, no IO, no clock access:
the poll loop in ``rag.indexer.main`` passes the values from
``rag.indexer.settings`` (``RAG_SYNC_WINDOW``, ``RAG_SYNC_INTERVAL_SEC``),
and the tests pass fixed datetimes. Keeping the arithmetic here makes the
window behaviour (including overnight windows like ``22:00-06:00``) unit
testable without touching the loop.

Semantics:
- an empty or invalid spec means "no restriction" (fail-open: a typo in the
  window must never silently stop the indexing);
- the window is compared at minute granularity in the indexer's LOCAL time;
- ``start == end`` is a degenerate 24h window (always allowed);
- ``seconds_until_window_open`` never returns a time inside the window, so a
  sleep computed from it can only land slightly late, never early.

:func:`resolve_schedule_env` extends the same purity to the env layer of the
schedule (control file > env > code default): it reads only the mapping it is
given, so the web panel and the indexer loop resolve through it with their own
environ and the tests pass fixed dicts.
"""
import re
from collections.abc import Mapping
from datetime import datetime

_WINDOW_RE = re.compile(r"(\d{1,2}):(\d{2})-(\d{1,2}):(\d{2})")


def parse_window(spec: str) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """``"HH:MM-HH:MM"`` -> ``((h1, m1), (h2, m2))``; empty or invalid -> None.

    Invalid means: not the exact shape, or out-of-range hour/minute. Callers
    treat None as "no window" (the schedule does not restrict anything).
    """
    spec = (spec or "").strip()
    if not spec:
        return None
    m = _WINDOW_RE.fullmatch(spec)
    if not m:
        return None
    h1, m1, h2, m2 = (int(g) for g in m.groups())
    if h1 > 23 or m1 > 59 or h2 > 23 or m2 > 59:
        return None
    return (h1, m1), (h2, m2)


def _minutes_of_day(now: datetime) -> int:
    return now.hour * 60 + now.minute


def window_allows(now: datetime, spec: str) -> bool:
    """True when a cycle may start at ``now`` (local time) under the window.

    An empty/invalid spec always allows. A window whose start is after its end
    spans midnight (``22:00-06:00`` covers 22:00..23:59 and 00:00..05:59).
    The end boundary itself is exclusive: ``09:00-17:00`` allows 16:59, not
    17:00.
    """
    w = parse_window(spec)
    if w is None:
        return True
    (h1, m1), (h2, m2) = w
    start, end = h1 * 60 + m1, h2 * 60 + m2
    cur = _minutes_of_day(now)
    if start == end:
        return True  # degenerate 24h window
    if start < end:
        return start <= cur < end
    return cur >= start or cur < end  # overnight


def seconds_until_window_open(now: datetime, spec: str) -> int:
    """Seconds until the next window start; 0 when inside (or no window).

    Minute granularity, rounded up to the whole minute: the caller may only
    wake up at or after the boundary, never before it.
    """
    w = parse_window(spec)
    if w is None:
        return 0
    (h1, m1), (h2, m2) = w
    start, end = h1 * 60 + m1, h2 * 60 + m2
    if start == end:
        return 0
    if window_allows(now, spec):
        return 0
    cur = _minutes_of_day(now)
    return ((start - cur) % 1440) * 60


def resolve_interval_sec(raw: str, poll_seconds: int) -> int:
    """``RAG_SYNC_INTERVAL_SEC`` resolution (plan item 20).

    Unset, empty, non-numeric or non-positive values fall back to the legacy
    ``RAG_POLL_SECONDS`` — the backward-compatible default; a positive value
    wins.
    """
    try:
        value = int(str(raw).strip())
    except ValueError:
        value = 0
    return value if value > 0 else poll_seconds


def _optional_int(raw: str) -> int | None:
    """An int from an env value, or None when unset/empty/unparseable.

    ``rag.indexer.settings`` fails fast on an unparseable ``RAG_POLL_SECONDS``
    at import; the resolver degrades such a value to "unset" instead of
    crashing the panel GET that only reports the effective schedule.
    """
    try:
        return int(str(raw).strip())
    except (TypeError, ValueError):
        return None


def resolve_schedule_env(env: Mapping[str, str]) -> dict:
    """The schedule as the environment defines it, with source attribution.

    The env layer of the documented priority (control file > env > code
    default — the consumer merges the layers; this function is the env part
    only). The rules mirror ``rag.indexer.settings`` field for field:

    - ``interval_sec``: ``RAG_SYNC_INTERVAL_SEC`` (positive int) over the
      legacy ``RAG_POLL_SECONDS``; the code default is 300. ``source`` is
      "env" when the value came from one of the two variables, else
      "default";
    - ``window``: the raw ``RAG_SYNC_WINDOW`` spec string, or None when
      unset/empty ("no restriction");
    - ``sync_on_start``: ``RAG_SYNC_ON_START`` — only ``0``/``false``/``no``
      (case-insensitive) defer the first cycle; unset/empty means "run on
      start". ``source`` is "env" when the variable is non-empty.

    Pure: reads only the mapping passed in, no clock, no IO.
    """
    sync_value = _optional_int(env.get("RAG_SYNC_INTERVAL_SEC", ""))
    poll_value = _optional_int(env.get("RAG_POLL_SECONDS", ""))
    if sync_value is not None and sync_value > 0:
        interval, interval_source = sync_value, "env"
    elif poll_value is not None:
        interval, interval_source = poll_value, "env"
    else:
        interval, interval_source = 300, "default"
    window_raw = (env.get("RAG_SYNC_WINDOW") or "").strip()
    on_start_raw = (env.get("RAG_SYNC_ON_START") or "").strip()
    return {
        "interval_sec": {"value": interval, "source": interval_source},
        "window": {"value": window_raw or None,
                   "source": "env" if window_raw else "default"},
        "sync_on_start": {"value": on_start_raw.lower() not in ("0", "false", "no"),
                          "source": "env" if on_start_raw else "default"},
    }

