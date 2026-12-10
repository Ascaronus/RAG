"""Benchmarks for the RAG retrieval stack (TB-58 plan items 56 and 18).

Two scripts live here:

* ``bench.bench_index`` -- indexing throughput (chunking + embedding CPU
  pipeline, no Qdrant writes);
* ``bench.bench_search`` -- search latency (p50/p95/mean) plus optional
  quality (recall@k / MRR) against the eval golden set.

Both scripts run in a dependency-free ``--fake`` mode (deterministic hash
embeddings, optional fallback chunker) for CI and weak hardware, and in a
``--real`` mode that uses fastembed when it is importable.
"""