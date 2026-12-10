"""Indexing throughput benchmark (TB-58 plan item 56: speed on weak hardware).

Measures the CPU part of the write path only: file text -> chunks ->
embeddings, mirroring the batch-of-8 embedding loop of
``rag.indexer.indexing.index_file``. This benchmark deliberately does NOT
write to Qdrant: no ``upsert_points``/store calls happen at all, so network
and storage latency are excluded from the numbers. Store-write latency is
out of scope here by design -- for the full end-to-end write path use the
indexer journal (``embed_index`` events), not this bench.

Modes:

* ``--fake`` (default): deterministic hash embeddings (bench.common) and the
  production chunker when tiktoken is importable, otherwise a stdlib
  fallback chunker. No external packages required -- CI / weak hardware.
* ``--real``: fastembed TextEmbedding with the configured EMBED_MODEL
  (clear error when fastembed is missing) and the production chunker.

Usage:
    python -m bench.bench_index [--files N] [--repo-size N] [--fake|--real]
                                [--seed N] [--out results.json]

Result JSON (stdout and --out):
    {timestamp, mode, files, chunks, embeddings, seconds,
     files_per_sec, chunks_per_sec, embeddings_per_sec,
     errors, error_samples, repo_size_kb, seed, chunker}
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone

from bench.common import (
    FAKE_DIM,
    fake_embed,
    generate_corpus,
    get_real_model,
    load_chunker,
)

# Embedding batch size: same as the production indexer (indexing.py batches
# of 8), so the benchmark exercises the same call pattern.
BATCH = 8


def run_bench(files: int = 50, repo_size_kb: int = 512, mode: str = "fake",
              seed: int = 20261210) -> dict:
    """Run the indexing CPU benchmark and return the result dict."""
    if mode == "real":
        from rag.config import EMBED_MODEL

        model = get_real_model(EMBED_MODEL)

        def embed_batch(batch):
            return [[float(x) for x in vec] for vec in model.embed(batch)]
    else:
        dim = FAKE_DIM

        def embed_batch(batch):
            return [fake_embed(t, dim) for t in batch]

    chunk_text, chunker_name = load_chunker()
    corpus = generate_corpus(files, repo_size_kb, seed)

    chunks_total = 0
    embeddings_total = 0
    errors: list[str] = []
    started = time.perf_counter()
    for rel, text in corpus:
        try:
            chunks = chunk_text(text, rel)
            chunks_total += len(chunks)
            for start in range(0, len(chunks), BATCH):
                batch = chunks[start:start + BATCH]
                vectors = embed_batch(batch)
                if len(vectors) != len(batch):
                    raise RuntimeError(f"embed returned {len(vectors)} != {len(batch)}")
                embeddings_total += len(vectors)
        except Exception as e:  # one bad file must not kill the run
            errors.append(f"{rel}: {type(e).__name__}: {e}"[:300])
    seconds = time.perf_counter() - started

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mode": mode,
        "files": len(corpus),
        "chunks": chunks_total,
        "embeddings": embeddings_total,
        "seconds": round(seconds, 4),
        "files_per_sec": round(len(corpus) / seconds, 2) if seconds > 0 else 0.0,
        "chunks_per_sec": round(chunks_total / seconds, 2) if seconds > 0 else 0.0,
        "embeddings_per_sec": round(embeddings_total / seconds, 2) if seconds > 0 else 0.0,
        "errors": len(errors),
        "error_samples": errors[:3],
        "repo_size_kb": repo_size_kb,
        "seed": seed,
        "chunker": chunker_name,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="RAG indexing throughput benchmark (CPU pipeline, no Qdrant writes)")
    ap.add_argument("--files", type=int, default=50, help="number of synthetic files (default 50)")
    ap.add_argument("--repo-size", type=int, default=512, help="approx. corpus size in KB (default 512)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--fake", action="store_true", help="hash embeddings, no external packages (default)")
    g.add_argument("--real", action="store_true", help="fastembed embeddings (requires fastembed)")
    ap.add_argument("--seed", type=int, default=20261210, help="corpus generation seed (default 20261210)")
    ap.add_argument("--out", default="", help="also write the result JSON to this path")
    args = ap.parse_args(argv)

    mode = "real" if args.real else "fake"
    if args.files < 1:
        ap.error("--files must be >= 1")
    result = run_bench(files=args.files, repo_size_kb=args.repo_size, mode=mode, seed=args.seed)
    payload = json.dumps(result, ensure_ascii=False)
    print(payload)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(payload + "\n")
    return 0 if result["errors"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())