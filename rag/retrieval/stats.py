"""In-memory retrieval statistics (process-local, like the query cache).

Counters for provider selection, outcomes, breaker events and request-level
partial/all-failed answers — deliberately SEPARATE from the HTTP client
counters (rag.http_client.stats): one HTTP attempt may be retried inside the
client, while the retrieval layer counts the routing decision. The snapshot
feeds ``GET /retrieval/providers`` and the ``retrieval`` section of
``/status``; the routing audit trail lives in the event journal
(``retrieval_route`` events), never in these numbers.
"""
import threading

_lock = threading.Lock()
_providers: dict[str, dict] = {}
_requests: dict[str, int] = {"requests": 0, "partial": 0, "all_failed": 0}

_PROVIDER_FIELDS = (
    "selected", "ok", "empty", "error", "skipped",
    "breaker_opened", "breaker_restored",
)


def _entry(name: str) -> dict:
    entry = _providers.get(name)
    if entry is None:
        entry = {key: 0 for key in _PROVIDER_FIELDS}
        entry["ms_sum"] = 0.0
        entry["ms_count"] = 0
        entry["ms_avg"] = 0.0
        _providers[name] = entry
    return entry


def record_provider(name: str, status: str, elapsed_ms: float = 0.0):
    """One provider's outcome of one search."""
    with _lock:
        entry = _entry(name)
        entry["selected"] += 1
        if status in ("ok", "empty", "error", "skipped"):
            entry[status] += 1
        if status in ("ok", "empty"):
            entry["ms_sum"] += elapsed_ms
            entry["ms_count"] += 1
            entry["ms_avg"] = round(entry["ms_sum"] / entry["ms_count"], 1)


def record_breaker(name: str, event: str):
    """A breaker transition: ``opened`` or ``restored``."""
    with _lock:
        key = f"breaker_{event}"
        if key in _PROVIDER_FIELDS:
            _entry(name)[key] += 1


def record_request(partial: bool, all_failed: bool):
    """One multi-provider search request."""
    with _lock:
        _requests["requests"] += 1
        if partial:
            _requests["partial"] += 1
        if all_failed:
            _requests["all_failed"] += 1


def snapshot() -> dict:
    """A copy of all counters (safe to serialize; no request data)."""
    with _lock:
        return {
            "providers": {name: dict(entry)
                          for name, entry in sorted(_providers.items())},
            "requests": dict(_requests),
        }


def reset():
    """Drop every counter (tests)."""
    with _lock:
        _providers.clear()
        _requests.update({"requests": 0, "partial": 0, "all_failed": 0})
