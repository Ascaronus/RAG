"""Long-run stability harness: repeated rounds of the live query set.

Every round is one pass of the query set through ``bench_live.run_bench``
(the internals are imported, not duplicated). Per round: requests / errors
/ error_rate / p50 / p95 / p99 / qps / seconds, plus optional per-round
resource sampling (``--resources`` starts a bench_resources sampler for
the duration of the round).

Drift: the p95 of the second half of the rounds divided by the p95 of the
first half (pooled raw latency samples; null when rounds < 4 or when no
latency samples exist). The verdict is report-only: "stable" / "degraded"
(drift > 1.5) / "errors" (aggregate error_rate > 0.05) -- the harness
always exits 0; only invalid arguments or an unavailable query set fail
the run. Rounds use the API default hybrid mode (no --hybrid flag here).

Usage:
    RAG_KEY=... python -m bench.bench_soak [--queries N | --queries-file F]
        [--rounds N] [--interval S] [--workers W] [--top-k K] [--budget N]
        [--resources] [--out PATH]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone

from bench import bench_live
from bench.bench_live import build_queries
from bench.bench_resources import ResourceSampler
from bench.common import latency_summary, percentile, qps, synthetic_queries

# Verdict thresholds (report-only, documented in bench/README.md).
DRIFT_DEGRADED_RATIO = 1.5
ERROR_RATE_BAD = 0.05


def run_soak(base: str, key: str = "", queries: list[str] | None = None,
             rounds: int = 10, interval: float = 5.0, workers: int = 1,
             top_k: int = 5, budget: int = 6000,
             resources: bool = False) -> dict:
    """Run the soak and return the result dict (contract shape).

    ``interval`` is the pause between rounds (seconds, 0 disables it); the
    raw latency samples of every round are pooled for the drift ratio and
    the aggregate latency summary.
    """
    queries = (queries if queries is not None
               else synthetic_queries(20, bench_live.QUERY_SEED))
    rounds = max(1, rounds)
    half = rounds // 2

    per_round: list[dict] = []
    first_half: list[float] = []
    second_half: list[float] = []

    for i in range(rounds):
        sink: list[float] = []
        sampler = None
        if resources:
            sampler = ResourceSampler(interval=1.0)
            sampler.start()
        round_result = bench_live.run_bench(
            base=base, key=key, queries=queries, iterations=1,
            workers=workers, top_k=top_k, budget=budget,
            resources=False, sample_sink=sink)
        if sampler is not None:
            sampler.stop()
        per_round.append({
            "round": i + 1,
            "requests": round_result["requests"],
            "errors": round_result["errors"],
            "error_rate": round_result["error_rate"],
            "seconds": round_result["seconds"],
            "qps": round_result["qps"],
            "latencies": round_result["latencies"],
            "resources": sampler.result() if sampler is not None else None,
        })
        (first_half if i < half else second_half).extend(sink)
        if i < rounds - 1 and interval > 0:
            time.sleep(interval)

    # Drift: p95 of the second half of the rounds / p95 of the first half.
    drift = None
    if rounds >= 4 and first_half and second_half:
        p95_first = percentile(sorted(first_half), 95)
        p95_second = percentile(sorted(second_half), 95)
        if p95_first > 0:
            drift = round(p95_second / p95_first, 3)

    total_requests = sum(e["requests"] for e in per_round)
    total_errors = sum(e["errors"] for e in per_round)
    total_seconds = sum(e["seconds"] for e in per_round)
    aggregate = {
        "requests": total_requests,
        "errors": total_errors,
        "error_rate": (round(total_errors / total_requests, 4)
                       if total_requests else 0.0),
        "seconds": round(total_seconds, 3),
        "qps": qps(total_requests, total_seconds),
        "latencies": latency_summary(first_half + second_half),
        "rounds_completed": len(per_round),
    }

    if aggregate["error_rate"] > ERROR_RATE_BAD:
        verdict = "errors"
    elif drift is not None and drift > DRIFT_DEGRADED_RATIO:
        verdict = "degraded"
    else:
        verdict = "stable"

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "rounds": rounds,
        "interval_s": interval,
        "workers": workers,
        "per_round": per_round,
        "aggregate": aggregate,
        "drift_p95_ratio": drift,
        "verdict": verdict,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="RAG long-run stability harness (rounds of the live query set)")
    ap.add_argument("--queries-file", default="",
                    help="golden-set JSON ({cases:[{query,...}]}); without it, "
                         "deterministic synthetic queries are used")
    ap.add_argument("--queries", type=int, default=20,
                    help="number of synthetic queries when no file is given (default 20)")
    ap.add_argument("--rounds", type=int, default=10,
                    help="rounds of the query set (default 10)")
    ap.add_argument("--interval", type=float, default=5.0,
                    help="pause between rounds in seconds (default 5)")
    ap.add_argument("--workers", type=int, default=1,
                    help="parallel workers per round (default 1)")
    ap.add_argument("--top-k", type=int, default=5, help="result depth (default 5)")
    ap.add_argument("--budget", type=int, default=6000,
                    help="context token budget, sent as max_tokens (default 6000)")
    ap.add_argument("--resources", action="store_true",
                    help="sample CPU/RAM/disk on every round")
    ap.add_argument("--out", default="", help="also write the result JSON to this path")
    args = ap.parse_args(argv)

    if args.queries < 1:
        ap.error("--queries must be >= 1")
    if args.rounds < 1:
        ap.error("--rounds must be >= 1")
    if args.interval < 0:
        ap.error("--interval must be >= 0")
    if args.workers < 1:
        ap.error("--workers must be >= 1")
    if args.top_k < 1:
        ap.error("--top-k must be >= 1")
    if args.budget < 1:
        ap.error("--budget must be >= 1")

    try:
        queries = build_queries(args.queries_file or None, args.queries)
    except (OSError, ValueError) as e:
        print(f"bench-soak: {e}", file=sys.stderr)
        return 2

    base = os.environ.get("RAG_BASE", bench_live.DEFAULT_BASE)
    key = os.environ.get("RAG_KEY", "")

    result = run_soak(base=base, key=key, queries=queries,
                      rounds=args.rounds, interval=args.interval,
                      workers=args.workers, top_k=args.top_k,
                      budget=args.budget, resources=args.resources)

    # Human-readable summary; the full JSON goes to --out (or stdout).
    print(f"bench-soak: rounds={result['rounds']} "
          f"interval={result['interval_s']}s workers={result['workers']}")
    for entry in result["per_round"]:
        lat = entry["latencies"]
        print(f"  round {entry['round']}: requests={entry['requests']} "
              f"errors={entry['errors']} p50={lat['p50_ms']} p95={lat['p95_ms']} "
              f"p99={lat['p99_ms']} qps={entry['qps']}")
    agg = result["aggregate"]
    print(f"aggregate: requests={agg['requests']} errors={agg['errors']} "
          f"error_rate={agg['error_rate']} qps={agg['qps']}")
    print(f"drift_p95_ratio={result['drift_p95_ratio']} "
          f"verdict={result['verdict']}")

    payload = json.dumps(result, ensure_ascii=False)
    if args.out:
        try:
            with open(args.out, "w", encoding="utf-8") as f:
                f.write(payload + "\n")
        except OSError as e:
            print(f"bench-soak: cannot write {args.out}: {e}", file=sys.stderr)
            return 1
    else:
        print(payload)
    # Report-only: measurement verdicts never change the exit code.
    return 0


if __name__ == "__main__":
    sys.exit(main())
