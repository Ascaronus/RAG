"""Shared helpers for the benchmarks: synthetic corpus, fake embeddings,
chunker selection, percentiles. Pure stdlib only, so the --fake mode runs
without numpy/fastembed/tiktoken installed (CI constraint).

The synthetic corpus is deterministic for a given seed: the same seed always
produces byte-identical files, which makes the benchmark numbers comparable
between runs and the tests reproducible.
"""
from __future__ import annotations

import hashlib
import math
import random

# Fake-embedding dimension: the production contract is MiniLM-L12 384 dims
# (rag/config.py EMBED_DIM). The fake vectors only need a fixed width so the
# cosine math and the payload shapes match the real pipeline.
FAKE_DIM = 384

# Word lists for the synthetic source files (ASCII only, deterministic picks
# come from the seeded random.Random instance, never from these directly).
_WORDS = [
    "alpha", "bravo", "delta", "echo", "fleet", "golf", "hotel", "india",
    "juliet", "kilo", "lima", "mike", "november", "oscar", "papa", "queue",
    "romeo", "sierra", "tango", "uniform", "victor", "whiskey", "xray",
    "yankee", "zulu",
]
_IDENTS = [
    "handler", "loader", "parser", "worker", "cache", "router", "indexer",
    "sync", "chunk", "embed", "search", "store", "token", "batch", "queue",
    "graph", "lex", "dense", "budget", "filter",
]


def fake_embed(text: str, dim: int = FAKE_DIM) -> list[float]:
    """Deterministic hash embedding: same text -> same L2-normalized vector.

    Expands sha256 digests until ``dim`` floats are filled, maps them to
    [-1, 1) and normalizes, so cosine comparisons behave like a random but
    stable metric space. No numpy, no model download: this is what makes the
    --fake mode dependency-free.
    """
    vec: list[float] = []
    block = hashlib.sha256(text.encode("utf-8", errors="ignore")).digest()
    while len(vec) < dim:
        for i in range(0, len(block), 4):
            if len(vec) >= dim:
                break
            u = int.from_bytes(block[i:i + 4], "big") / 0xFFFFFFFF
            vec.append(u * 2.0 - 1.0)
        block = hashlib.sha256(block).digest()
    norm = math.sqrt(sum(x * x for x in vec)) or 1.0
    return [x / norm for x in vec]


def get_real_model(model_name: str):
    """fastembed TextEmbedding or a clear error (real mode only)."""
    try:
        from fastembed import TextEmbedding
    except ImportError as e:
        raise SystemExit(
            "bench: --real mode requires fastembed (pip install fastembed). "
            "Use --fake for dependency-free runs (CI / weak hardware)."
        ) from e
    return TextEmbedding(model_name)


def load_chunker():
    """(chunk_text, name): the production chunker when tiktoken is available,
    otherwise a stdlib fallback so --fake still runs on a bare interpreter.

    The fallback approximates the production window (96 tiktoken tokens) with
    a 120 whitespace-token line budget; numbers from the fallback chunker are
    marked in the result JSON ("chunker" field).
    """
    try:
        from rag.chunking import chunk_text  # noqa: F401  (tiktoken-backed)

        return chunk_text, "rag.chunking"
    except ImportError:
        return _fallback_chunk_text, "bench-fallback"


_FALLBACK_WORDS_PER_CHUNK = 120


def _fallback_chunk_text(text: str, label: str = "") -> list[str]:
    """Line-boundary chunking with a whitespace-token window (tiktoken-free)."""
    chunks: list[str] = []
    buf: list[str] = []
    size = 0
    for ln in text.splitlines(keepends=True):
        n = len(ln.split())
        if buf and size + n > _FALLBACK_WORDS_PER_CHUNK:
            chunks.append("".join(buf))
            buf, size = [ln], n
        else:
            buf.append(ln)
            size += n
    if buf:
        chunks.append("".join(buf))
    return chunks


def generate_corpus(file_count: int, repo_size_kb: int, seed: int = 20261210) -> list[tuple[str, str]]:
    """Deterministic synthetic code files: [(rel_path, text), ...].

    ``repo_size_kb`` is the approximate total corpus size in KB; the budget is
    split evenly across ``file_count`` files. File content is plausible
    ASCII source (docstrings, functions, comments) long enough to produce
    several chunks per file under the production 96-token window.
    """
    rng = random.Random(seed)
    per_file_bytes = max(2048, (repo_size_kb * 1024) // max(1, file_count))
    exts = [".py", ".js", ".md", ".yml", ".ts"]
    files: list[tuple[str, str]] = []
    for i in range(file_count):
        ext = exts[rng.randrange(len(exts))]
        pkg = f"pkg_{rng.choice(_WORDS)}"
        mod = f"{rng.choice(_IDENTS)}_{i:04d}"
        rel = f"{pkg}/{mod}{ext}"
        files.append((rel, _make_file(rng, ext, pkg, mod, per_file_bytes)))
    return files


def _make_file(rng: random.Random, ext: str, pkg: str, mod: str, target_bytes: int) -> str:
    lines: list[str] = []
    if ext == ".md":
        lines.append(f"# {pkg}.{mod}\n")
        lines.append(f"\nModule documentation for `{pkg}/{mod}`.\n")
    elif ext == ".yml":
        lines.append(f"# {pkg} pipeline config\n")
    else:
        lines.append(f'"""{pkg}.{mod}: synthetic benchmark source (ASCII)."""')
        lines.append("import hashlib")
        lines.append("import time")
        lines.append("")
    body = 0
    n = 0
    while body < target_bytes:
        n += 1
        ident = f"{rng.choice(_IDENTS)}_{n:03d}"
        w1, w2 = rng.choice(_WORDS), rng.choice(_WORDS)
        if ext == ".md":
            chunk = f"\n## Section {ident}\n\nThe {ident} handles {w1} and {w2} " \
                    f"with a retry budget of {rng.randrange(1, 9)} attempts.\n"
        elif ext == ".yml":
            chunk = f"\n{ident}:\n  kind: {w1}\n  weight: {rng.randrange(1, 10)}\n" \
                    f"  note: process {w2} before flush\n"
        else:
            chunk = (
                f"\ndef {ident}(ctx, {w1}):\n"
                f"    # process {w1} against {w2}; deterministic seed {n}\n"
                f"    acc = 0\n"
                f"    for item in ctx.get('{w2}', []):\n"
                f"        acc += len(item) * {rng.randrange(1, 17)}\n"
                f"        if acc > {1000 * n}:\n"
                f"            break\n"
                f"    return {{'id': '{ident}', 'acc': acc, 'ok': acc >= 0}}\n"
            )
        lines.append(chunk)
        body += len(chunk.encode("ascii"))
    return "".join(lines)


def percentile(sorted_vals: list[float], p: float) -> float:
    """Nearest-rank percentile of an already-sorted list (no numpy)."""
    if not sorted_vals:
        return 0.0
    k = max(0, min(len(sorted_vals) - 1, math.ceil(p / 100.0 * len(sorted_vals)) - 1))
    return sorted_vals[k]


def latency_summary(values_ms: list[float]) -> dict:
    """min/p50/p95/p99/mean/max plus the sample count for latency values.

    Percentiles are nearest-rank over the sorted sample (same estimator as
    ``percentile`` above and the server-side metrics service), so client-side
    and server-side numbers stay comparable. An empty sample yields an
    all-zero summary with ``samples`` equal to 0.
    """
    if not values_ms:
        return {"samples": 0, "min_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0,
                "p99_ms": 0.0, "mean_ms": 0.0, "max_ms": 0.0}
    vals = sorted(values_ms)
    return {
        "samples": len(vals),
        "min_ms": round(vals[0], 3),
        "p50_ms": round(percentile(vals, 50), 3),
        "p95_ms": round(percentile(vals, 95), 3),
        "p99_ms": round(percentile(vals, 99), 3),
        "mean_ms": round(sum(vals) / len(vals), 3),
        "max_ms": round(vals[-1], 3),
    }


def qps(requests: int, seconds: float) -> float:
    """Queries per second over the wall time of a run (0 when seconds <= 0)."""
    if seconds <= 0:
        return 0.0
    return round(requests / seconds, 3)


def synthetic_queries(n: int, seed: int = 0) -> list[str]:
    """Deterministic synthetic question queries built from the word lists.

    Same seed always yields the same query list (seeded ``random.Random``,
    never the global RNG), which makes live-API latency/QPS runs comparable
    between invocations. Used by the live bench harnesses when no golden-set
    file is provided.
    """
    rng = random.Random(seed)
    out: list[str] = []
    for _ in range(max(0, n)):
        ident = rng.choice(_IDENTS)
        w1 = rng.choice(_WORDS)
        w2 = rng.choice(_WORDS)
        out.append(f"how does the {ident} handle {w1} and {w2}")
    return out


def cosine(a: list[float], b: list[float]) -> float:
    """Dot product of L2-normalized vectors (fake vectors are normalized)."""
    return sum(x * y for x, y in zip(a, b))