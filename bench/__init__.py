"""Benchmarks for the RAG retrieval stack (TB-58 plan items 56 and 18).

Scripts here:

* ``bench.bench_index`` -- indexing throughput (chunking + embedding CPU
  pipeline, no Qdrant writes);
* ``bench.bench_search`` -- search latency (p50/p95/mean) plus optional
  quality (recall@k / MRR) against the eval golden set;
* ``bench.bench_live`` -- live-API performance (latency percentiles, QPS,
  errors, parallel load, cache effectiveness, optional resource sampling);
* ``bench.bench_soak`` -- long-run stability (repeated query rounds with a
  p95 drift verdict);
* ``bench.bench_resources`` -- CPU/RAM/disk resource sampler (host or
  cgroup scope);
* ``bench.bench_model_compare`` -- per-model CPU/RAM comparison for
  embedding backends (one shared corpus, isolated sampling phases).

The CPU harnesses (bench_index, bench_search, bench_model_compare) run in a
dependency-free ``--fake`` mode (deterministic hash embeddings, optional
fallback chunker) for CI and weak hardware, and in a ``--real`` mode that
uses fastembed when it is importable.
"""
