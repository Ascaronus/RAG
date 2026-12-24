"""Per-model CPU/RAM comparison for embedding backends (stdlib only).

One synthetic corpus (same seed -> byte-identical files and chunks, built
once) is embedded sequentially, one isolated phase per model, with a
``bench.bench_resources.ResourceSampler`` attached to every phase. The
result answers three questions per model: how fast it embeds
(``embeddings_per_sec``), how much RAM it costs on top of the baseline
(``mem_delta_mb``) and how much CPU it burns (``cpu`` min/mean/max).

Models are picked with ``--models``: either a catalog alias
(``minilm``/``mpnet``/``e5`` from ``rag.model_catalog.KNOWN_MODELS``) or a
full fastembed model name (passed through as-is). Aliases resolve to the
canonical model name and dimension from the catalog; full names are
reported under their last path segment and their dimension is measured
from the first vector the model produces.

Phases are strictly sequential (one model loaded, embedded and sampled at
a time), so each phase sees the same corpus and the same chunking -- the
model cost is isolated from corpus and chunker cost. The loader's ``embed``
may return any iterable (fastembed returns a generator); the phase
materializes it before the length check and the dimension measurement.

Modes:

* ``--fake`` (default): deterministic hash embeddings
  (``bench.common.fake_embed``) -- catalog width for known models,
  ``FAKE_DIM`` otherwise. No external packages (CI / weak hardware).
* ``--real``: fastembed ``TextEmbedding`` per model
  (``bench.common.get_real_model``; clear error when fastembed is missing).

Error isolation: a load or embed failure marks that model's ``errors``
list and the remaining models still run; a common-stage failure (corpus or
chunking) aborts the run with a clean error.

Usage:
    python -m bench.bench_model_compare [--models minilm,mpnet,e5]
        [--files N] [--repo-size N] [--seed N] [--interval S]
        [--scope auto|host|cgroup] [--fake|--real] [--out results.json]

Result JSON (stdout and --out):
    {timestamp, mode, seed, files, repo_size_kb, chunker, interval_s,
     scope, models: [{name, model, dim, load_seconds, chunks,
     embeddings, seconds, embeddings_per_sec, cpu, mem_used_mb,
     mem_baseline_mb, mem_peak_mb, mem_delta_mb, errors}]}

Per-model ``seconds`` is the embedding loop only (model load time is the
separate ``load_seconds``); ``chunks`` is the shared corpus size, identical
for every model; ``mem_baseline_mb`` is the first non-null memory sample of
the phase (taken before the model loads), ``mem_peak_mb`` the maximum and
``mem_delta_mb`` the peak minus the baseline. All three are null when the
phase produced no memory samples (host without /proc).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone

from bench.bench_resources import ResourceSampler, summarize_samples
from bench.common import (
    FAKE_DIM,
    fake_embed,
    generate_corpus,
    get_real_model,
    load_chunker,
)
from rag.model_catalog import KNOWN_MODELS

# Embedding batch size: same as the production indexer (indexing.py batches
# of 8) and bench_index, so the call pattern matches the real pipeline.
BATCH = 8

# Default run parameters (mirrors bench_index; the corpus is smaller here
# because several models share the same workload).
DEFAULT_FILES = 20
DEFAULT_REPO_SIZE_KB = 256
DEFAULT_SEED = 20261210
DEFAULT_INTERVAL = 1.0


class _FakeModel:
    """Deterministic hash-embedding stand-in with a fixed vector width."""

    def __init__(self, dim: int):
        self.dim = dim

    def embed(self, batch: list[str]) -> list[list[float]]:
        return [fake_embed(text, self.dim) for text in batch]


def _catalog_dim_by_model(model_name: str) -> int | None:
    """Catalog dimension of a full fastembed model name, or None."""
    for entry in KNOWN_MODELS:
        if entry["model"] == model_name:
            return entry["dim"]
    return None


def _default_loader(model_name: str, mode: str):
    """Loader used when no loader is injected: fake hash model or fastembed.

    The fake width follows the catalog (known models keep their canonical
    dimension, unknown full names get FAKE_DIM); real mode delegates to
    ``get_real_model`` (clear SystemExit when fastembed is missing).
    """
    if mode == "real":
        return get_real_model(model_name)
    return _FakeModel(_catalog_dim_by_model(model_name) or FAKE_DIM)


def _default_sampler_factory(scope: str, interval: float) -> ResourceSampler:
    return ResourceSampler(scope=scope, interval=interval)


def resolve_models(specs: list[str]) -> list[dict]:
    """Resolve ``--models`` specs to ``[{name, model, dim}, ...]``.

    A spec is either a catalog alias (resolved to the canonical model name
    and dimension) or a full fastembed model name (passed through as-is,
    reported under its last path segment, ``dim`` left to measurement from
    the first vector during the run). A spec that is neither raises
    SystemExit listing the known aliases -- the same clear-error style as
    ``get_real_model`` without fastembed.
    """
    entries: list[dict] = []
    for spec in specs:
        spec = spec.strip()
        if not spec:
            continue
        alias = next((e for e in KNOWN_MODELS if e["name"] == spec), None)
        if alias is not None:
            entries.append({"name": alias["name"], "model": alias["model"],
                            "dim": alias["dim"]})
            continue
        if "/" in spec:
            entries.append({"name": spec.rsplit("/", 1)[-1], "model": spec,
                            "dim": None})
            continue
        known = ", ".join(e["name"] for e in KNOWN_MODELS)
        raise SystemExit(
            f"bench-model-compare: unknown model {spec!r}; known aliases: "
            f"{known} (or pass a full fastembed model name like org/model)")
    if not entries:
        raise SystemExit("bench-model-compare: no models given "
                         "(use --models alias[,alias...])")
    return entries


def _mem_fields(samples: list[dict]) -> tuple[float | None, float | None, float | None]:
    """(baseline, peak, delta) MB from the phase samples; all None when empty.

    Baseline is the first non-null ``mem_used_mb`` (the phase starts before
    the model loads, so this is the pre-load memory), peak the maximum,
    delta the peak minus the baseline.
    """
    mems = [s["mem_used_mb"] for s in samples if s.get("mem_used_mb") is not None]
    if not mems:
        return None, None, None
    baseline = mems[0]
    peak = max(mems)
    return baseline, peak, round(peak - baseline, 1)


def _run_model_phase(entry: dict, chunks: list[str], mode: str,
                     loader, sampler_factory,
                     scope: str, interval: float) -> tuple[dict, str | None]:
    """One isolated model phase: baseline sample, load, batched embedding.

    The sampler runs for the whole phase (started before the model loads so
    its first memory sample is the pre-load baseline). Load and embed
    failures are recorded in ``errors`` and never abort the run; only a
    missing fastembed (SystemExit from ``get_real_model``) is fatal.

    Returns ``(record, sampler_scope)`` where ``sampler_scope`` is the
    scope the sampler actually resolved (None when it does not report one).
    """
    sampler = sampler_factory(scope, interval)
    errors: list[str] = []
    load_seconds: float | None = None
    model_obj = None

    sampler.start()
    try:
        t0 = time.perf_counter()
        try:
            model_obj = loader(entry["model"], mode)
            load_seconds = time.perf_counter() - t0
        except Exception as e:  # one bad model must not kill the run
            errors.append(f"load: {type(e).__name__}: {e}"[:300])

        dim = entry.get("dim")
        embeddings = 0
        t1 = time.perf_counter()
        if model_obj is not None:
            for start in range(0, len(chunks), BATCH):
                batch = chunks[start:start + BATCH]
                try:
                    # fastembed's embed() returns a generator (not a list):
                    # materialize it so the length check and the dim
                    # measurement below work (the fake loader returns a list)
                    vectors = list(model_obj.embed(batch))
                    if len(vectors) != len(batch):
                        raise RuntimeError(
                            f"embed returned {len(vectors)} != {len(batch)}")
                    if dim is None and vectors:
                        dim = len(vectors[0])
                    embeddings += len(vectors)
                except Exception as e:  # a bad batch is data, not a crash
                    errors.append(f"batch@{start}: {type(e).__name__}: {e}"[:300])
        seconds = time.perf_counter() - t1
    finally:
        sampler.stop()

    doc = sampler.result()
    samples = list(doc.get("samples", []))
    aggregate = doc.get("aggregate") or summarize_samples(samples)
    baseline, peak, delta = _mem_fields(samples)
    record = {
        "name": entry["name"],
        "model": entry["model"],
        "dim": dim,
        "load_seconds": round(load_seconds, 4) if load_seconds is not None else None,
        "chunks": len(chunks),
        "embeddings": embeddings,
        "seconds": round(seconds, 4),
        "embeddings_per_sec": round(embeddings / seconds, 2) if seconds > 0 else 0.0,
        "cpu": aggregate.get("cpu", {"min": None, "mean": None, "max": None}),
        "mem_used_mb": aggregate.get("mem_used_mb",
                                     {"min": None, "mean": None, "max": None}),
        "mem_baseline_mb": baseline,
        "mem_peak_mb": peak,
        "mem_delta_mb": delta,
        "errors": errors,
    }
    return record, getattr(sampler, "scope", None)


def run_bench(models: list[str] | None = None, files: int = DEFAULT_FILES,
              repo_size_kb: int = DEFAULT_REPO_SIZE_KB,
              seed: int = DEFAULT_SEED, interval: float = DEFAULT_INTERVAL,
              scope: str = "auto", mode: str = "fake",
              loader=None, sampler_factory=None) -> dict:
    """Run the per-model comparison and return the result dict.

    ``models`` are CLI specs (aliases or full fastembed names); None means
    every catalog model in order. ``loader(model_name, mode)`` returns an
    object with ``.embed(batch) -> list[list[float]]`` (default: fake hash
    vectors or fastembed); ``sampler_factory(scope, interval)`` returns a
    ResourceSampler-compatible object (default: the real one). Both exist
    so the tests can inject controlled loaders and sample sets.
    """
    entries = resolve_models(models if models is not None
                             else [e["name"] for e in KNOWN_MODELS])
    if loader is None:
        loader = _default_loader
    if sampler_factory is None:
        sampler_factory = _default_sampler_factory

    # Common stage: one corpus and one chunking pass shared by all models.
    # A failure here is fatal -- the workload itself is broken, there is
    # nothing to compare against.
    chunk_text, chunker_name = load_chunker()
    corpus = generate_corpus(files, repo_size_kb, seed)
    chunks: list[str] = []
    for rel, text in corpus:
        chunks.extend(chunk_text(text, rel))

    model_results: list[dict] = []
    actual_scope = scope
    for entry in entries:
        record, sampler_scope = _run_model_phase(
            entry, chunks, mode, loader, sampler_factory, scope, interval)
        model_results.append(record)
        if actual_scope == scope and sampler_scope:
            actual_scope = sampler_scope  # first resolved scope wins

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mode": mode,
        "seed": seed,
        "files": len(corpus),
        "repo_size_kb": repo_size_kb,
        "chunker": chunker_name,
        "interval_s": interval,
        "scope": actual_scope,
        "models": model_results,
    }


def _print_summary(result: dict) -> None:
    """Human-readable summary: one line per model plus comparison hints."""
    print(f"bench-model-compare: mode={result['mode']} "
          f"scope={result['scope']} interval={result['interval_s']}s "
          f"files={result['files']} chunker={result['chunker']}")
    for m in result["models"]:
        cpu, mem = m["cpu"], m["mem_used_mb"]
        print(f"{m['name']}: dim={m['dim']} load={m['load_seconds']}s "
              f"embed={m['seconds']}s embeddings={m['embeddings']} "
              f"rate={m['embeddings_per_sec']}/s "
              f"cpu mean={cpu['mean']}% max={cpu['max']}% "
              f"mem base={m['mem_baseline_mb']}MB peak={m['mem_peak_mb']}MB "
              f"delta={m['mem_delta_mb']}MB errors={len(m['errors'])}")
        for err in m["errors"]:
            print(f"  {m['name']}: {err}")
    if any(m["embeddings"] > 0 for m in result["models"]):
        fastest = max(result["models"], key=lambda m: m["embeddings_per_sec"])
        print(f"fastest: {fastest['name']} "
              f"({fastest['embeddings_per_sec']} embeddings/sec)")
    deltas = [m for m in result["models"] if m["mem_delta_mb"] is not None]
    if deltas:
        hungriest = max(deltas, key=lambda m: m["mem_delta_mb"])
        print(f"most memory: {hungriest['name']} "
              f"(mem_delta {hungriest['mem_delta_mb']} MB)")


def main(argv: list[str] | None = None) -> int:
    default_models = ",".join(e["name"] for e in KNOWN_MODELS)
    ap = argparse.ArgumentParser(
        description="Per-model CPU/RAM comparison for embedding backends "
                    "(one shared corpus, isolated sampling phases)")
    ap.add_argument("--models", default=default_models,
                    help="comma-separated catalog aliases or full fastembed "
                         f"names (default {default_models})")
    ap.add_argument("--files", type=int, default=DEFAULT_FILES,
                    help=f"number of synthetic files (default {DEFAULT_FILES})")
    ap.add_argument("--repo-size", type=int, default=DEFAULT_REPO_SIZE_KB,
                    help="approx. corpus size in KB "
                         f"(default {DEFAULT_REPO_SIZE_KB})")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED,
                    help=f"corpus generation seed (default {DEFAULT_SEED})")
    ap.add_argument("--interval", type=float, default=DEFAULT_INTERVAL,
                    help="sampler interval in seconds (default 1.0)")
    ap.add_argument("--scope", choices=["auto", "host", "cgroup"],
                    default="auto",
                    help="auto: cgroup when memory.current exists, else host "
                         "(default auto)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--fake", action="store_true",
                   help="hash embeddings, no external packages (default)")
    g.add_argument("--real", action="store_true",
                   help="fastembed embeddings (requires fastembed)")
    ap.add_argument("--out", default="", help="also write the result JSON to this path")
    args = ap.parse_args(argv)

    if args.files < 1:
        ap.error("--files must be >= 1")
    if args.interval <= 0:
        ap.error("--interval must be > 0")

    mode = "real" if args.real else "fake"
    models = [s.strip() for s in args.models.split(",") if s.strip()]
    try:
        result = run_bench(models=models, files=args.files,
                           repo_size_kb=args.repo_size, seed=args.seed,
                           interval=args.interval, scope=args.scope, mode=mode)
    except Exception as e:  # common-stage failure: clean fatal error
        print(f"bench-model-compare: {type(e).__name__}: {e}", file=sys.stderr)
        return 2

    _print_summary(result)
    payload = json.dumps(result, ensure_ascii=False)
    if args.out:
        try:
            with open(args.out, "w", encoding="utf-8") as f:
                f.write(payload + "\n")
        except OSError as e:
            print(f"bench-model-compare: cannot write {args.out}: {e}",
                  file=sys.stderr)
            return 1
    else:
        print(payload)
    return 0 if all(not m["errors"] for m in result["models"]) else 1


if __name__ == "__main__":
    sys.exit(main())
