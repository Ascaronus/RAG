"""Metrics aggregation over the event journal (TB-55).

Request metrics per period (1h / 24h / 7d): count, error rate, median and
p95 of the search duration. A missing measurement is never reported as zero:
with no samples the rate and the percentiles are ``null`` (the count is a
true zero — no calls happened).

The indexer section carries the heartbeat (liveness) and the last recorded
run progress (processed/added/updated/skipped/errors; ``total`` is null when
the volume of work was not known up front — no percentage is invented).
"""
import math
from datetime import datetime, timedelta, timezone
from statistics import median

from rag import events

PERIODS_SECONDS = {"1h": 3600, "24h": 86_400, "7d": 7 * 86_400}


def _iso_since(seconds: int) -> str:
    since = datetime.now(timezone.utc) - timedelta(seconds=seconds)
    return since.strftime("%Y-%m-%dT%H:%M:%SZ")


def _p95(sorted_values: list[float]) -> float | None:
    """Nearest-rank 95th percentile of a sorted sample."""
    if not sorted_values:
        return None
    k = max(0, math.ceil(0.95 * len(sorted_values)) - 1)
    return sorted_values[k]


def search_metrics() -> dict:
    out: dict = {"generated_at": events.utc_now()}
    for name, secs in PERIODS_SECONDS.items():
        evs = [e for e in events.read_events("api", _iso_since(secs))
               if e.get("type") == "search"]
        durs = sorted(e["duration_ms"] for e in evs
                      if isinstance(e.get("duration_ms"), (int, float)))
        failed = sum(1 for e in evs if e.get("ok") is False)
        out[name] = {
            "count": len(evs),
            "error_rate": round(failed / len(evs), 4) if evs else None,
            "median_ms": round(median(durs), 1) if durs else None,
            "p95_ms": round(_p95(durs), 1) if durs else None,
        }
    return out


def indexer_status() -> dict:
    heartbeat = events.read_heartbeat()
    last_run = None
    for ev in reversed(events.read_events("indexing")):
        if ev.get("type") == "run_progress":
            last_run = ev
            break
    return {"heartbeat": heartbeat, "last_run": last_run}


def build_metrics() -> dict:
    return {"search": search_metrics(), "indexer": indexer_status()}
