"""Live API performance benchmark: client-side latency, QPS, errors, cache.

Measures the full HTTP round trip against a running RAG API (the
``POST /search`` contract with the ``x-api-key`` header, the same request
shape eval/gs_eval.py sends): client-side latency percentiles
(min/p50/p95/p99/mean/max, nearest-rank), QPS, error rate, parallel load
and an optional cache-effectiveness check (first/second hit plus the
server-side ``cached_hits`` delta from ``GET /metrics``).

Honest limitations:

* client-side latency includes the network and the server queue, not just
  the search pipeline; server-side percentiles by journal live in
  ``GET /metrics``;
* numbers are comparable only between runs on the same corpus, hardware
  and configuration;
* under parallel requests latency grows non-linearly -- that growth is
  exactly what ``--workers`` measures.

Environment:

* ``RAG_BASE`` -- API base URL (default ``http://127.0.0.1:8080``);
* ``RAG_KEY`` -- API key; empty means requests without the ``x-api-key``
  header (the server answers 401 -- that is measurement data, not a
  harness failure). The key is read from the environment and is never
  printed or written into the result JSON.

Note on the request body: the context budget is sent as ``max_tokens``,
the field the live API schema (``rag/api/schemas.py`` SearchRequest)
accepts; the ``--budget`` CLI flag maps onto it.

Usage:
    RAG_KEY=... python -m bench.bench_live [--queries N | --queries-file F]
        [--iterations N] [--workers W] [--top-k K] [--budget N]
        [--hybrid none|0|1] [--cache-check] [--resources] [--out PATH]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from bench.bench_resources import ResourceSampler
from bench.common import latency_summary, qps, synthetic_queries

# Full HTTP round-trip timeout, same value as eval/gs_eval.py.
REQUEST_TIMEOUT = 120.0

# Fixed, honest user agent: the harness does not mask itself.
USER_AGENT = "rag-bench-live (stdlib urllib; RAG performance harness)"

DEFAULT_BASE = "http://127.0.0.1:8080"

# Deterministic seed of the synthetic query set (not a CLI flag: the seed
# is a run parameter and is reported in the result JSON).
QUERY_SEED = 0


def build_queries(queries_file: str | None, count: int) -> list[str]:
    """Golden-set queries (``case["query"]``) or deterministic synthetic ones.

    The golden-set file uses the eval/ format (``{cases: [{query, ...}]}``
    or a bare list). A missing/unusable file is a harness failure (the
    caller turns it into a non-zero exit), never a silent fallback.
    """
    if queries_file:
        if not os.path.isfile(queries_file):
            raise FileNotFoundError(f"queries file not found: {queries_file}")
        with open(queries_file, encoding="utf-8") as f:
            doc = json.load(f)
        cases = doc["cases"] if isinstance(doc, dict) else doc
        if not isinstance(cases, list):
            raise ValueError(f"{queries_file}: expected a list of cases")
        queries = [c["query"] for c in cases
                   if isinstance(c, dict) and c.get("query")]
        if not queries:
            raise ValueError(f"{queries_file}: no usable queries")
        return queries
    return synthetic_queries(count, QUERY_SEED)


def _search_once(base: str, key: str, query: str, top_k: int, budget: int,
                 hybrid: bool | None,
                 timeout: float) -> tuple[float | None, str | None]:
    """One POST /search round trip; returns (latency_ms, error).

    Latency is the full round trip (request sent to body read) and is None
    on failure. Errors: HTTP statuses >= 400, timeouts, network failures
    and non-JSON bodies -- failed requests never enter the latency sample.
    """
    body: dict = {"query": query, "top_k": top_k, "max_tokens": budget}
    if hybrid is not None:
        body["hybrid"] = hybrid
    headers = {"content-type": "application/json", "user-agent": USER_AGENT}
    if key:
        headers["x-api-key"] = key
    req = urllib.request.Request(
        base + "/search",
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
    except Exception as e:  # HTTPError/URLError/timeouts/socket -- all data
        return None, f"{type(e).__name__}: {e}"[:300]
    latency_ms = (time.perf_counter() - t0) * 1000.0
    try:
        json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None, "non-JSON response body"
    return latency_ms, None


def _run_unit(unit: dict, base: str, key: str, top_k: int, budget: int,
              hybrid: bool | None, timeout: float,
              cache_check: bool) -> dict:
    """One query unit: a plain request, or first+second back-to-back hits
    for the cache check. Never raises; failures become error counts."""
    out: dict = {"latencies": [], "errors": 0, "first_ms": None, "second_ms": None}
    slots = ("first_ms", "second_ms") if cache_check else (None,)
    for slot in slots:
        latency_ms, error = _search_once(base, key, unit["query"], top_k,
                                         budget, hybrid, timeout)
        if error is None:
            out["latencies"].append(latency_ms)
            if slot is not None:
                out[slot] = latency_ms
        else:
            out["errors"] += 1
    return out


def _read_server_cached_hits(base: str, key: str, timeout: float) -> int | None:
    """``search.1h.cached_hits`` from GET /metrics, or None when unavailable.

    Read only when a key is configured (the route is key-protected); any
    failure (401, timeout, non-JSON, missing field) yields None -- the
    server-side delta is optional data and never fails the run.
    """
    if not key:
        return None
    req = urllib.request.Request(base + "/metrics",
                                 headers={"x-api-key": key,
                                          "user-agent": USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            doc = json.loads(resp.read().decode("utf-8"))
        hits = doc.get("search", {}).get("1h", {}).get("cached_hits")
        return int(hits) if isinstance(hits, (int, float)) else None
    except Exception:
        return None


def run_bench(base: str, key: str = "", queries: list[str] | None = None,
              iterations: int = 3, workers: int = 1, top_k: int = 5,
              budget: int = 6000, hybrid: bool | None = None,
              cache_check: bool = False, resources: bool = False,
              timeout: float = REQUEST_TIMEOUT,
              sample_sink: list[float] | None = None) -> dict:
    """Run the live benchmark and return the result dict (contract shape).

    ``requests`` counts every HTTP request sent: with ``--cache-check`` it
    is ``queries * iterations * 2`` (both hits of the pair are measured).
    ``resources`` embeds a bench_resources sampler (interval 1 s) for the
    duration of the request phase. ``sample_sink`` (optional) receives the
    raw latency samples in ms so bench_soak can pool them across rounds.
    """
    queries = queries if queries is not None else synthetic_queries(20, QUERY_SEED)
    iterations = max(1, iterations)
    workers = max(1, workers)
    mode = "concurrent" if workers > 1 else "sequential"

    server_before = (_read_server_cached_hits(base, key, timeout)
                     if cache_check and key else None)

    units = [{"query": q} for _ in range(iterations) for q in queries]
    sampler = None
    if resources:
        sampler = ResourceSampler(interval=1.0)
        sampler.start()

    run_started = time.perf_counter()
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(
                lambda u: _run_unit(u, base, key, top_k, budget, hybrid,
                                    timeout, cache_check),
                units))
    else:
        results = [_run_unit(u, base, key, top_k, budget, hybrid, timeout,
                             cache_check) for u in units]
    seconds = time.perf_counter() - run_started

    if sampler is not None:
        sampler.stop()

    latencies: list[float] = []
    errors = 0
    first_hits: list[float] = []
    second_hits: list[float] = []
    for r in results:
        latencies.extend(r["latencies"])
        errors += r["errors"]
        if r["first_ms"] is not None:
            first_hits.append(r["first_ms"])
        if r["second_ms"] is not None:
            second_hits.append(r["second_ms"])
    if sample_sink is not None:
        sample_sink.extend(latencies)

    requests_total = len(units) * (2 if cache_check else 1)

    if not cache_check:
        cache_report: dict = {"checked": False}
    else:
        server_after = _read_server_cached_hits(base, key, timeout) if key else None
        delta = (server_after - server_before
                 if server_before is not None and server_after is not None
                 else None)
        first_avg = round(sum(first_hits) / len(first_hits), 3) if first_hits else 0.0
        second_avg = round(sum(second_hits) / len(second_hits), 3) if second_hits else 0.0
        # ratio = second/first: below 1.0 means the second (cache-warm)
        # request was faster; documented in bench/README.md.
        ratio = round(second_avg / first_avg, 3) if first_avg > 0 else 0.0
        cache_report = {"checked": True, "first_avg_ms": first_avg,
                        "second_avg_ms": second_avg, "ratio": ratio,
                        "server_cached_delta": delta}

    result = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "base": base,
        "mode": mode,
        "workers": workers,
        "queries": len(queries),
        "iterations": iterations,
        "requests": requests_total,
        "errors": errors,
        "error_rate": round(errors / requests_total, 4) if requests_total else 0.0,
        "seconds": round(seconds, 3),
        "qps": qps(requests_total, seconds),
        "latencies": latency_summary(latencies),
        "params": {"top_k": top_k, "budget": budget, "hybrid": hybrid,
                   "seed": QUERY_SEED},
        "cache": cache_report,
        "resources": None,
    }
    if sampler is not None:
        result["resources"] = sampler.result()
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="RAG live API performance benchmark (latency/QPS/errors/cache)")
    ap.add_argument("--queries-file", default="",
                    help="golden-set JSON ({cases:[{query,...}]}); without it, "
                         "deterministic synthetic queries are used")
    ap.add_argument("--queries", type=int, default=20,
                    help="number of synthetic queries when no file is given (default 20)")
    ap.add_argument("--iterations", type=int, default=3,
                    help="repeats of the query set (default 3)")
    ap.add_argument("--workers", type=int, default=1,
                    help="parallel workers: 1 sequential, >1 thread pool (default 1)")
    ap.add_argument("--top-k", type=int, default=5, help="result depth (default 5)")
    ap.add_argument("--budget", type=int, default=6000,
                    help="context token budget, sent as max_tokens (default 6000)")
    ap.add_argument("--hybrid", choices=["none", "0", "1"], default="none",
                    help="none: API default mode; 0/1: explicit dense/hybrid (default none)")
    ap.add_argument("--cache-check", action="store_true",
                    help="run every query twice back-to-back and report "
                         "first/second hit averages plus the server-side delta")
    ap.add_argument("--resources", action="store_true",
                    help="embed a bench_resources sampler (interval 1s) during the run")
    ap.add_argument("--out", default="", help="also write the result JSON to this path")
    args = ap.parse_args(argv)

    if args.queries < 1:
        ap.error("--queries must be >= 1")
    if args.iterations < 1:
        ap.error("--iterations must be >= 1")
    if args.workers < 1:
        ap.error("--workers must be >= 1")
    if args.top_k < 1:
        ap.error("--top-k must be >= 1")
    if args.budget < 1:
        ap.error("--budget must be >= 1")

    try:
        queries = build_queries(args.queries_file or None, args.queries)
    except (OSError, ValueError) as e:
        print(f"bench-live: {e}", file=sys.stderr)
        return 2

    hybrid = {"none": None, "0": False, "1": True}[args.hybrid]
    base = os.environ.get("RAG_BASE", DEFAULT_BASE)
    key = os.environ.get("RAG_KEY", "")

    result = run_bench(base=base, key=key, queries=queries,
                       iterations=args.iterations, workers=args.workers,
                       top_k=args.top_k, budget=args.budget, hybrid=hybrid,
                       cache_check=args.cache_check, resources=args.resources)

    # Human-readable summary; the full JSON goes to --out (or stdout).
    lat = result["latencies"]
    print(f"bench-live: base={base} mode={result['mode']} workers={args.workers}")
    print(f"requests={result['requests']} errors={result['errors']} "
          f"error_rate={result['error_rate']} qps={result['qps']} "
          f"seconds={result['seconds']}")
    print(f"latency ms: min={lat['min_ms']} p50={lat['p50_ms']} "
          f"p95={lat['p95_ms']} p99={lat['p99_ms']} mean={lat['mean_ms']} "
          f"max={lat['max_ms']}")
    cache = result["cache"]
    if cache["checked"]:
        print(f"cache: first_avg_ms={cache['first_avg_ms']} "
              f"second_avg_ms={cache['second_avg_ms']} ratio={cache['ratio']} "
              f"server_cached_delta={cache['server_cached_delta']}")
    else:
        print("cache: not checked")
    print(f"resources: {'collected' if result['resources'] else 'none'}")

    payload = json.dumps(result, ensure_ascii=False)
    if args.out:
        try:
            with open(args.out, "w", encoding="utf-8") as f:
                f.write(payload + "\n")
        except OSError as e:
            print(f"bench-live: cannot write {args.out}: {e}", file=sys.stderr)
            return 1
    else:
        print(payload)
    return 0


if __name__ == "__main__":
    sys.exit(main())
