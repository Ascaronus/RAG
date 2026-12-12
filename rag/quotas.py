"""Per-principal rate limits and token quotas, tenant point cap (TB-64 item 4).

Multi-tenant protection against the "noisy neighbour": one API key
(principal) cannot flood the REST API with requests (``RAG_RATE_LIMIT_RPM``)
nor consume an unbounded amount of response tokens per UTC day
(``RAG_QUOTA_TOKENS_PER_DAY``), and one tenant (kb) cannot grow its dense
collection past a point cap (``RAG_TENANT_MAX_POINTS``, honored only with
``RAG_TENANT_ISOLATION`` on).

Every feature is behind an int setting, ``0`` = off (the default): with the
values off this module creates no state, keeps no counters and issues no
storage query, so the system behaves byte-for-byte like before the feature.

State is in-memory and per process: not shared between replicas, not
persisted across restarts -- the accepted trade-off of a guard, not an
accounting system. Thread safety is by construction: every state mutation
happens under ``_lock`` (the API serves one event loop, so the lock is never
contended in practice, but the state stays safe if another thread ever
touches it).

Config is read at CALL time through ``rag.config`` attribute access (the
``rag.tenant`` pattern): tests patch the module attributes
(``rag.config.RATE_LIMIT_RPM``, ``QUOTA_TOKENS_PER_DAY``,
``TENANT_MAX_POINTS``, ``TENANT_ISOLATION``) and the values must be honored
live. The clocks are seams too: :func:`_now` (wall clock: the minute bucket
and the UTC day) and :func:`_mono` (monotonic: the count cache TTL).
"""
import math
import threading
import time

from rag import config

# Rate-limit buckets and the daily token consumption are keyed by the
# principal name (the secret-free identifier of the API key; env keys resolve
# to a legacy fingerprint, ACL keys to their configured name).
#
# _rate_state:   principal -> (epoch_minute, requests in the minute)
# _token_state:  principal -> (utc_day, tokens used on the day)
# _tenant_counts: kb -> (monotonic time of the fetch, point count)
_lock = threading.Lock()
_rate_state: dict[str, tuple[int, int]] = {}
_token_state: dict[str, tuple[int, int]] = {}
_tenant_counts: dict[str, tuple[float, int]] = {}

# The tenant point count is re-fetched at most once per this TTL, so a busy
# indexer does not run a Qdrant count on every batch.
TENANT_COUNT_CACHE_TTL = 300.0


def _now() -> float:
    """Wall-clock seconds since the epoch (test seam: patched to move the
    minute bucket and the UTC day deterministically)."""
    return time.time()


def _mono() -> float:
    """Monotonic clock for the TTL cache (test seam)."""
    return time.monotonic()


def check_rate_limit(principal: str) -> tuple[bool, int]:
    """Register one request of the principal; returns ``(allowed, retry_after)``.

    Feature off (``RAG_RATE_LIMIT_RPM`` = 0, the default): always allowed,
    ``retry_after`` 0, no state created. Feature on: a fixed one-minute
    bucket -- the counter is keyed by the epoch minute (``now // 60``) and
    restarts on the minute change. A request that would exceed the limit is
    rejected without being counted; ``retry_after`` is then the seconds until
    the end of the current bucket (always 1..60).
    """
    rpm = int(getattr(config, "RATE_LIMIT_RPM", 0) or 0)
    if rpm <= 0:
        return True, 0
    now = _now()
    bucket = int(now // 60)
    with _lock:
        entry = _rate_state.get(principal)
        if entry is None or entry[0] != bucket:
            _rate_state[principal] = (bucket, 1)  # new minute: fresh counter
            return True, 0
        if entry[1] >= rpm:
            retry_after = int(math.ceil((bucket + 1) * 60 - now))
            return False, max(1, retry_after)
        _rate_state[principal] = (bucket, entry[1] + 1)
        return True, 0


def token_quota_exceeded(principal: str) -> bool:
    """True when the principal already spent the current UTC day's quota.

    Feature off (``RAG_QUOTA_TOKENS_PER_DAY`` = 0, the default): False, no
    state touched. The consumption is the sum of the ``tokens`` fields of the
    /search responses delivered to the principal (recorded via
    :func:`record_tokens`); the UTC-day change resets it -- the state carries
    the day it belongs to and a stale day reads as zero.
    """
    quota = int(getattr(config, "QUOTA_TOKENS_PER_DAY", 0) or 0)
    if quota <= 0:
        return False
    day = int(_now() // 86400)
    with _lock:
        entry = _token_state.get(principal)
        used = entry[1] if entry is not None and entry[0] == day else 0
    return used >= quota


def record_tokens(principal: str, n: int) -> None:
    """Add ``n`` delivered response tokens to the principal's day consumption.

    Feature off (default): no-op -- the feature must not create any state.
    The API calls this after a successful /search with the response's
    ``tokens`` field. A non-positive ``n`` is ignored.
    """
    if int(getattr(config, "QUOTA_TOKENS_PER_DAY", 0) or 0) <= 0:
        return
    n = int(n or 0)
    if n <= 0:
        return
    day = int(_now() // 86400)
    with _lock:
        entry = _token_state.get(principal)
        used = entry[1] if entry is not None and entry[0] == day else 0
        _token_state[principal] = (day, used + n)


def tenant_capacity_reached(kb: str, count: int) -> bool:
    """True when the tenant's dense collection already holds ``count >= cap``.

    The cap (``RAG_TENANT_MAX_POINTS``) is honored only with tenant isolation
    on (``RAG_TENANT_ISOLATION``): with isolation off the variable is ignored
    and this is always False. ``kb`` names the tenant being checked -- the
    callers log it (the indexer's ``[quota]`` line) and it keys the per-tenant
    count cache (:func:`tenant_count_cached`).
    """
    if not getattr(config, "TENANT_ISOLATION", False):
        return False
    cap = int(getattr(config, "TENANT_MAX_POINTS", 0) or 0)
    if cap <= 0:
        return False
    return int(count) >= cap


def tenant_count_cached(kb: str, fetch) -> int | None:
    """The tenant point count for ``kb``, re-fetched at most once per TTL.

    ``fetch`` is the caller's count callable (the indexer runs a Qdrant count
    on the tenant collection); it returns the count, or None when the
    collection is unreadable. A None result is never cached -- the next batch
    retries the count and a metrics failure does not block the write. A
    numeric result is cached for ``TENANT_COUNT_CACHE_TTL`` seconds. The
    cache is in-memory per process; :func:`reset_state` clears it (tests must
    not see a previous test's counts).
    """
    now = _mono()
    with _lock:
        entry = _tenant_counts.get(kb)
        if entry is not None and now - entry[0] < TENANT_COUNT_CACHE_TTL:
            return entry[1]
    count = fetch()
    if count is None:
        return None
    with _lock:
        _tenant_counts[kb] = (now, int(count))
    return int(count)


def reset_state() -> None:
    """Clear every in-memory quota state (rate buckets, day consumption,
    tenant count cache). Tests call it between cases; a process restart is
    the production equivalent -- the state is never persisted."""
    with _lock:
        _rate_state.clear()
        _token_state.clear()
        _tenant_counts.clear()