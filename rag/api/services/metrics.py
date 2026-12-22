"""Metrics aggregation over the event journal (TB-55).

Request metrics per period (1h / 24h / 7d): count, error rate, and the
median/p95/p99 of the search duration. A missing measurement is never reported as zero:
with no samples the rate and the percentiles are ``null`` (the count is a
true zero — no calls happened).

The indexer section carries the heartbeat (liveness) and the last recorded
run progress (processed/added/updated/skipped/errors; ``total`` is null when
the volume of work was not known up front — no percentage is invented).
The terminal progress event may carry ``duration_ms`` (wall milliseconds of
the source's sync phase); events journaled before the field existed omit it.
"""
import math
from datetime import datetime, timedelta, timezone
from statistics import median

from rag import events

PERIODS_SECONDS = {"1h": 3600, "24h": 86_400, "7d": 7 * 86_400}


def _iso_since(seconds: int) -> str:
    since = datetime.now(timezone.utc) - timedelta(seconds=seconds)
    return since.strftime("%Y-%m-%dT%H:%M:%SZ")


def _percentile(sorted_values: list[float], p: float) -> float | None:
    """Nearest-rank percentile of a sorted sample (``p`` as a percentage,
    e.g. 95 or 99). Same estimator as ``bench/common.py::percentile``;
    duplicated here on purpose so the API service stays stdlib-only."""
    if not sorted_values:
        return None
    k = max(0, min(len(sorted_values) - 1,
                   math.ceil(p / 100.0 * len(sorted_values)) - 1))
    return sorted_values[k]


def search_metrics() -> dict:
    out: dict = {"generated_at": events.utc_now()}
    for name, secs in PERIODS_SECONDS.items():
        evs = [e for e in events.read_events("api", _iso_since(secs))
               if e.get("type") == "search"]
        durs = sorted(e["duration_ms"] for e in evs
                      if isinstance(e.get("duration_ms"), (int, float)))
        failed = sum(1 for e in evs if e.get("ok") is False)
        # token economy: tokens actually delivered as context (the search
        # pipeline journals them); None when no event carries the field yet
        toks = [e["tokens"] for e in evs if isinstance(e.get("tokens"), (int, float))]
        out[name] = {
            "count": len(evs),
            "error_rate": round(failed / len(evs), 4) if evs else None,
            "median_ms": round(median(durs), 1) if durs else None,
            "p95_ms": round(_percentile(durs, 95), 1) if durs else None,
            "p99_ms": round(_percentile(durs, 99), 1) if durs else None,
            "tokens_delivered": sum(toks) if toks else None,
            "tokens_avg": round(sum(toks) / len(toks), 1) if toks else None,
            "cached_hits": sum(1 for e in evs if e.get("cached")),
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


# -- Prometheus exposition format -----------------------------------------
#
# The same numbers as build_metrics(), rendered as text exposition
# (https://prometheus.io/docs/instrumenting/exposition_formats/) so a
# Prometheus server can scrape /metrics/prometheus directly. Gauges, not
# counters: the source is the event journal, and the journal is truncated
# by retention — a monotonically growing counter would be a lie.


def to_prometheus() -> str:
    m = build_metrics()
    lines: list[str] = []

    # search requests per period
    samples = []
    for period in PERIODS_SECONDS:
        p = m["search"][period]
        samples.append((f"rag_search_requests_total{{period=\"{period}\"}}", p["count"]))
        samples.append((f"rag_search_errors_total{{period=\"{period}\"}}",
                        round(p["error_rate"] * p["count"]) if p["error_rate"] is not None else 0))
        if p["median_ms"] is not None:
            samples.append((f"rag_search_duration_ms{{period=\"{period}\",quantile=\"0.5\"}}", p["median_ms"]))
        if p["p95_ms"] is not None:
            samples.append((f"rag_search_duration_ms{{period=\"{period}\",quantile=\"0.95\"}}", p["p95_ms"]))
        if p["p99_ms"] is not None:
            samples.append((f"rag_search_duration_ms{{period=\"{period}\",quantile=\"0.99\"}}", p["p99_ms"]))
        if p.get("tokens_delivered") is not None:
            samples.append((f"rag_search_tokens_delivered{{period=\"{period}\"}}", p["tokens_delivered"]))
        if p.get("tokens_avg") is not None:
            samples.append((f"rag_search_tokens_avg{{period=\"{period}\"}}", p["tokens_avg"]))
        samples.append((f"rag_search_cache_hits_total{{period=\"{period}\"}}", p.get("cached_hits", 0)))
    lines.append("# HELP rag_search_requests_total Search requests by period")
    lines.append("# TYPE rag_search_requests_total gauge")
    lines.append("# HELP rag_search_errors_total Failed searches by period")
    lines.append("# TYPE rag_search_errors_total gauge")
    lines.append("# HELP rag_search_duration_ms Search duration percentiles by period")
    lines.append("# TYPE rag_search_duration_ms gauge")
    lines.append("# HELP rag_search_tokens_delivered Context tokens delivered to callers by period")
    lines.append("# TYPE rag_search_tokens_delivered gauge")
    lines.append("# HELP rag_search_tokens_avg Average context tokens per search by period")
    lines.append("# TYPE rag_search_tokens_avg gauge")
    lines.append("# HELP rag_search_cache_hits_total Cache hits by period")
    lines.append("# TYPE rag_search_cache_hits_total gauge")
    for name, value in samples:
        lines.append(f"{name} {float(value)}")

    # indexer heartbeat / last run
    hb = m["indexer"]["heartbeat"] or {}
    ts = hb.get("timestamp") or hb.get("ts")
    if isinstance(ts, str):
        try:
            epoch = datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()
            lines.append("# HELP rag_indexer_last_heartbeat_unix_seconds Last indexer heartbeat (unix time)")
            lines.append("# TYPE rag_indexer_last_heartbeat_unix_seconds gauge")
            lines.append(f"rag_indexer_last_heartbeat_unix_seconds {epoch!r}")
        except ValueError:
            pass
    run = m["indexer"]["last_run"] or {}
    for field in ("processed", "added", "updated", "skipped", "errors"):
        value = run.get(field)
        if isinstance(value, (int, float)):
            lines.append(f"# HELP rag_indexer_last_run_{field} Documents {field} in the last indexer run")
            lines.append(f"# TYPE rag_indexer_last_run_{field} gauge")
            lines.append(f"rag_indexer_last_run_{field} {value}")
    # cycle duration: only the terminal run_progress event carries it, so an
    # older journal simply has no gauge (missing != zero)
    duration = run.get("duration_ms")
    if isinstance(duration, (int, float)):
        lines.append("# HELP rag_indexer_last_run_duration_ms Wall time of the last indexer run (milliseconds)")
        lines.append("# TYPE rag_indexer_last_run_duration_ms gauge")
        lines.append(f"rag_indexer_last_run_duration_ms {duration}")

    lines.append("")
    return "\n".join(lines)
