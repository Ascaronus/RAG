"""Search latency + quality benchmark (TB-58 plan items 56 and 18).

Latency: runs queries through a self-contained search pipeline that mirrors
the stage order of ``rag.api.services.search`` (embed query -> dense cosine
over the collection with a fetch margin -> dedup by path -> context budget
-> top_k) but against an in-memory store built from the synthetic corpus.
No Qdrant and no network in either mode: even --real measures the CPU part
(real fastembed embeddings), not the server stack. For live end-to-end
latency use eval/gs_eval.py against a running API (see eval/README.md).

Quality: when a golden-set file is present (same format as eval/, see
eval/README.md: {"cases": [{id, query, lang, source, expect}]}), recall@k
and MRR are computed with the same matching semantics as eval/gs_eval.py
(document identity: exact path, path-suffix and source fallbacks). The
golden set itself is NOT stored here -- the default path is
eval/golden-set.json, the same file the eval harness reads. When the file
is missing the quality block is skipped with a message.

Modes:
* ``--fake`` (default): hash embeddings, no external packages required.
  Quality numbers in fake mode are structural only (hash vectors carry no
  semantics); the result JSON carries a note about that.
* ``--real``: fastembed embeddings (clear error when fastembed is missing).

Usage:
    python -m bench.bench_search [--queries-file golden.json]
                                 [--iterations N] [--fake|--real]
                                 [--corpus-files N] [--top-k K]
                                 [--seed N] [--out results.json]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone

from bench.common import (
    FAKE_DIM,
    cosine,
    fake_embed,
    generate_corpus,
    get_real_model,
    load_chunker,
    percentile,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_GOLDEN_SET = os.path.join(REPO_ROOT, "eval", "golden-set.json")

# Fetch margin mirrors the production pipeline (search.py takes top_k *
# SEARCH_FETCH_MULT with a floor, capped at 256); simplified constants here
# because the bench store is in-memory, not Qdrant.
FETCH_MULT = 8
FETCH_MIN = 64
FETCH_CAP = 256

# Token counting for the budget stage: exact when tiktoken is importable,
# a len/4 approximation otherwise (marked in the result JSON).
_enc = None
_TIKTOKEN = True
try:
    import tiktoken

    _enc = tiktoken.get_encoding("o200k_base")
except ImportError:
    _TIKTOKEN = False


def _tokens(text: str) -> int:
    if _enc is not None:
        return len(_enc.encode_ordinary(text))
    return max(1, len(text) // 4)


def build_store(corpus: list[tuple[str, str]], mode: str = "fake",
                seed: int = 20261210) -> list[dict]:
    """Chunk + embed the synthetic corpus into in-memory points.

    Point shape mirrors the Qdrant payload contract used by the search
    pipeline (path, source, title, text, url), so the matching logic for the
    golden set is the same as in production.
    """
    chunk_text, _ = load_chunker()
    if mode == "real":
        from rag.config import EMBED_MODEL

        model = get_real_model(EMBED_MODEL)

        def embed_batch(batch):
            return [[float(x) for x in vec] for vec in model.embed(batch)]
    else:
        def embed_batch(batch):
            return [fake_embed(t, FAKE_DIM) for t in batch]

    points: list[dict] = []
    for rel, text in corpus:
        for i, chunk in enumerate(chunk_text(text, rel)):
            vec = embed_batch([chunk])[0]
            points.append({
                "id": f"{seed}:{rel}:{i}",
                "vector": vec,
                "payload": {
                    "kind": "code",
                    "source": "git",
                    "repo": "bench/synthetic",
                    "path": rel,
                    "url": f"https://example.invalid/bench/{rel}",
                    "title": rel,
                    "text": chunk[:8000],
                },
            })
    return points


def search_once(query: str, store: list[dict], embed_fn, top_k: int = 5,
                budget: int = 6000) -> list[dict]:
    """One query through the mini pipeline; returns the ranked hits."""
    vector = embed_fn(query)
    fetch = min(max(top_k * FETCH_MULT, FETCH_MIN), FETCH_CAP)
    scored = sorted(
        ((cosine(vector, p["vector"]), p) for p in store),
        key=lambda x: -x[0],
    )[:fetch]
    # dedup by document path, keep the best chunk per document
    by_path: dict[str, dict] = {}
    for score, p in scored:
        path = p["payload"]["path"]
        if path not in by_path or score > by_path[path]["score"]:
            by_path[path] = {"score": score, "payload": p["payload"]}
    ranked = sorted(by_path.values(), key=lambda x: -x["score"])
    # context budget in tokens (approximation without tiktoken)
    out: list[dict] = []
    used = 0
    for item in ranked:
        tc = _tokens(item["payload"]["text"])
        if len(out) >= top_k or used + tc > budget:
            break
        used += tc
        out.append(item)
    return out


def match(hit_payload: dict, want: str) -> bool:
    """Document-identity match, same semantics as eval/gs_eval.py match()."""
    path = hit_payload.get("path") or ""
    url = hit_payload.get("url") or ""
    if not want:
        return False
    if path == want:
        return True
    if (hit_payload.get("source") or "") == want:
        return True
    exts = (".py", ".ts", ".tsx", ".js", ".jsx", ".md", ".yml", ".yaml",
            ".json", ".html", ".css", ".scss", ".sql", ".sh", ".env",
            ".txt", ".toml")
    if want.endswith(exts):
        return path.endswith("/" + want) or want.endswith("/" + path)
    return url.endswith("/" + want) or url.endswith("-" + want)


def quality_metrics(cases: list[dict], store: list[dict], embed_fn,
                    top_k: int = 5) -> dict:
    """recall@k / MRR over golden-set cases (formulas as in eval/gs_eval.py)."""
    per: dict[str, dict] = {}
    for c in cases:
        hits = search_once(c["query"], store, embed_fn, top_k)
        rank = None
        for i, h in enumerate(hits, 1):
            if any(match(h["payload"], w) for w in c.get("expect", [])):
                rank = i
                break
        per[c.get("id", str(len(per)))] = {"rank": rank, "n": len(hits)}
    stats = {
        "cases": len(cases),
        "errors": 0,
        "recall@1": sum(1 for c, v in zip(cases, per.values())
                        if v["rank"] is not None and v["rank"] <= 1),
        "recall@3": sum(1 for c, v in zip(cases, per.values())
                        if v["rank"] is not None and v["rank"] <= 3),
        "recall@5": sum(1 for c, v in zip(cases, per.values())
                        if v["rank"] is not None and v["rank"] <= 5),
        f"recall@{top_k}": sum(1 for c, v in zip(cases, per.values())
                               if v["rank"] is not None and v["rank"] <= top_k),
        "miss": sum(1 for v in per.values() if v["rank"] is None),
    }
    rr = [1.0 / v["rank"] for v in per.values() if v["rank"]]
    stats["mrr"] = round(sum(rr) / len(cases), 3) if cases else 0.0
    return stats


def load_cases(path: str) -> list[dict]:
    """Golden-set loader: {"cases": [...]} or a bare list (eval/ format)."""
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    cases = doc["cases"] if isinstance(doc, dict) else doc
    if not isinstance(cases, list):
        raise ValueError(f"{path}: expected a list of cases")
    return cases


def default_queries(corpus: list[tuple[str, str]], k: int = 8) -> list[str]:
    """Deterministic latency queries derived from the synthetic corpus."""
    out = []
    for i in range(min(k, len(corpus))):
        rel, _ = corpus[(i * 7) % len(corpus)]
        out.append(f"how does {rel.replace('/', '_').rsplit('.', 1)[0]} handle retry budget")
    return out or ["benchmark query"]


def run_bench(iterations: int = 3, mode: str = "fake", seed: int = 20261210,
              corpus_files: int = 120, repo_size_kb: int = 512,
              top_k: int = 5, queries_file: str = DEFAULT_GOLDEN_SET) -> dict:
    """Run the search benchmark and return the result dict."""
    corpus = generate_corpus(corpus_files, repo_size_kb, seed)
    store = build_store(corpus, mode, seed)

    if mode == "real":
        from rag.config import EMBED_MODEL

        model = get_real_model(EMBED_MODEL)
        embed_fn = lambda q: [float(x) for x in model.embed([q])][0]  # noqa: E731
    else:
        embed_fn = lambda q: fake_embed(q, FAKE_DIM)  # noqa: E731

    has_file = bool(queries_file) and os.path.isfile(queries_file)
    cases = load_cases(queries_file) if has_file else []
    queries = [c["query"] for c in cases if c.get("query")] if cases \
        else default_queries(corpus)

    latencies: list[float] = []
    started_all = time.perf_counter()
    for _ in range(max(1, iterations)):
        for q in queries:
            t0 = time.perf_counter()
            search_once(q, store, embed_fn, top_k)
            latencies.append((time.perf_counter() - t0) * 1000.0)
    total_seconds = time.perf_counter() - started_all
    latencies.sort()

    if has_file:
        quality = quality_metrics(cases, store, embed_fn, top_k)
        if mode == "fake":
            quality["note"] = ("fake embeddings carry no semantics; the "
                               "quality block validates the pipeline shape, "
                               "not retrieval quality")
    else:
        quality = {"skipped": f"golden set not found: {queries_file} "
                              "(format and rules: eval/README.md)"}

    return {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mode": mode,
        "iterations": max(1, iterations),
        "queries": len(queries),
        "corpus_files": len(corpus),
        "corpus_points": len(store),
        "top_k": top_k,
        "total_seconds": round(total_seconds, 4),
        "latencies": {
            "samples": len(latencies),
            "min_ms": round(latencies[0], 3) if latencies else 0.0,
            "p50_ms": round(percentile(latencies, 50), 3),
            "p95_ms": round(percentile(latencies, 95), 3),
            "mean_ms": round(sum(latencies) / len(latencies), 3) if latencies else 0.0,
            "max_ms": round(latencies[-1], 3) if latencies else 0.0,
        },
        "token_counter": "tiktoken" if _TIKTOKEN else "len/4 approximation",
        "quality": quality,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="RAG search latency/quality benchmark (in-memory store, no Qdrant)")
    ap.add_argument("--queries-file", default=DEFAULT_GOLDEN_SET,
                    help="golden-set JSON in eval/ format (default: eval/golden-set.json)")
    ap.add_argument("--iterations", type=int, default=3, help="repeats of the query set (default 3)")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--fake", action="store_true", help="hash embeddings, no external packages (default)")
    g.add_argument("--real", action="store_true", help="fastembed embeddings (requires fastembed)")
    ap.add_argument("--corpus-files", type=int, default=120, help="synthetic corpus size in files (default 120)")
    ap.add_argument("--repo-size", type=int, default=512, help="approx. corpus size in KB (default 512)")
    ap.add_argument("--top-k", type=int, default=5, help="result depth (default 5)")
    ap.add_argument("--seed", type=int, default=20261210, help="corpus generation seed (default 20261210)")
    ap.add_argument("--out", default="", help="also write the result JSON to this path")
    args = ap.parse_args(argv)

    mode = "real" if args.real else "fake"
    if args.corpus_files < 1:
        ap.error("--corpus-files must be >= 1")
    result = run_bench(iterations=args.iterations, mode=mode, seed=args.seed,
                       corpus_files=args.corpus_files, repo_size_kb=args.repo_size,
                       top_k=args.top_k, queries_file=args.queries_file)
    payload = json.dumps(result, ensure_ascii=False)
    print(payload)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(payload + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())