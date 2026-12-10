"""Smoke tests for the bench/ package (TB-58 plan items 56 and 18).

Everything here runs in --fake mode: deterministic hash embeddings, no
network, no fastembed, no Qdrant. The mini runs use small corpora so the
whole file stays fast on weak hardware and in CI.
"""
import json
import os
import subprocess
import sys

from bench import bench_index, bench_search
from bench.common import FAKE_DIM, fake_embed, generate_corpus, percentile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---------------- corpus generation ----------------

def test_generate_corpus_deterministic():
    a = generate_corpus(10, 64, seed=42)
    b = generate_corpus(10, 64, seed=42)
    c = generate_corpus(10, 64, seed=43)
    assert a == b, "same seed must produce byte-identical corpus"
    assert a != c, "different seed must change the corpus"
    assert len(a) == 10
    rels = [rel for rel, _ in a]
    assert len(set(rels)) == 10, "file paths must be unique"
    for rel, text in a:
        assert text.isascii(), "synthetic files must stay ASCII"
        assert len(text.encode("ascii")) >= 1024, "files must be chunkable"


# ---------------- fake embeddings ----------------

def test_fake_embed_stable_and_normalized():
    v1 = fake_embed("hello world", FAKE_DIM)
    v2 = fake_embed("hello world", FAKE_DIM)
    other = fake_embed("goodbye world", FAKE_DIM)
    assert v1 == v2, "fake embeddings must be deterministic"
    assert v1 != other, "different texts must give different vectors"
    assert len(v1) == FAKE_DIM
    norm = sum(x * x for x in v1) ** 0.5
    assert abs(norm - 1.0) < 1e-9, "fake vectors must be L2-normalized"


# ---------------- chunker fallback ----------------

def test_fallback_chunker_splits_long_text():
    from bench.common import _fallback_chunk_text

    short = _fallback_chunk_text("one line\n")
    assert len(short) == 1
    long_text = "x = 1\n" * 2000
    chunks = _fallback_chunk_text(long_text, "big.py")
    assert len(chunks) > 1
    assert "".join(chunks) == long_text, "chunking must not lose lines"


# ---------------- bench_index ----------------

def test_bench_index_mini_run(tmp_path):
    result = bench_index.run_bench(files=5, repo_size_kb=32, mode="fake", seed=7)
    for key in ("timestamp", "mode", "files", "chunks", "embeddings", "seconds",
                "files_per_sec", "chunks_per_sec", "embeddings_per_sec",
                "errors", "repo_size_kb", "seed", "chunker"):
        assert key in result, f"missing result key: {key}"
    assert result["mode"] == "fake"
    assert result["files"] == 5
    assert result["chunks"] >= 5, "5 source files must yield chunks"
    assert result["embeddings"] == result["chunks"]
    assert result["errors"] == 0, result["error_samples"]
    assert result["files_per_sec"] > 0
    assert result["chunks_per_sec"] > 0


def test_bench_index_out_file(tmp_path):
    out = tmp_path / "results.json"
    rc = bench_index.main(["--fake", "--files", "3", "--repo-size", "16",
                           "--seed", "11", "--out", str(out)])
    assert rc == 0
    on_disk = json.loads(out.read_text(encoding="utf-8"))
    assert on_disk["files"] == 3
    assert on_disk["mode"] == "fake"
    assert on_disk["seconds"] >= 0


# ---------------- bench_search ----------------

def test_bench_search_mini_run(tmp_path):
    out = tmp_path / "search.json"
    rc = bench_search.main(["--fake", "--iterations", "1", "--corpus-files", "10",
                            "--repo-size", "32", "--queries-file",
                            str(tmp_path / "no-such-golden.json"), "--out", str(out)])
    assert rc == 0
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["mode"] == "fake"
    assert result["corpus_points"] > 0
    lat = result["latencies"]
    assert lat["samples"] >= 1
    assert lat["min_ms"] <= lat["p50_ms"] <= lat["p95_ms"] <= lat["max_ms"]
    assert lat["mean_ms"] > 0
    # no golden set present -> quality skipped with a message, not an error
    assert "skipped" in result["quality"]


def _unit_store():
    """Hand-built store with controlled geometry: doc A == query, doc B far."""
    va = [0.0] * FAKE_DIM
    va[0] = 1.0
    vb = [0.0] * FAKE_DIM
    vb[1] = 1.0
    return [
        {"id": "a", "vector": va, "payload": {
            "path": "src/a.py", "source": "git", "title": "a.py",
            "url": "https://x/src/a.py", "text": "module a"}},
        {"id": "b", "vector": vb, "payload": {
            "path": "src/b.py", "source": "git", "title": "b.py",
            "url": "https://x/src/b.py", "text": "module b"}},
    ]


def test_quality_metrics_unit():
    store = _unit_store()
    qvec = [0.0] * FAKE_DIM
    qvec[0] = 1.0
    cases = [
        {"id": "Q-1", "query": "alpha", "expect": ["src/b.py"]},  # rank 2
        {"id": "Q-2", "query": "beta", "expect": ["src/a.py"]},   # rank 1
        {"id": "Q-3", "query": "gamma", "expect": ["nowhere.py"]},  # miss
    ]
    stats = bench_search.quality_metrics(cases, store, lambda q: qvec, top_k=5)
    assert stats["cases"] == 3
    assert stats["recall@1"] == 1, "only the rank-1 hit counts for recall@1"
    assert stats["recall@3"] == 2
    assert stats["miss"] == 1
    assert abs(stats["mrr"] - (0.5 + 1.0 + 0.0) / 3) < 1e-9


def test_percentile_nearest_rank():
    vals = [1.0, 2.0, 3.0, 4.0]
    assert percentile(vals, 50) == 2.0
    assert percentile(vals, 95) == 4.0
    assert percentile([], 50) == 0.0


# ---------------- end-to-end CLI (exit without exceptions) ----------------

def test_cli_bench_index_exits_zero():
    proc = subprocess.run(
        [sys.executable, "-m", "bench.bench_index", "--fake", "--files", "5",
         "--repo-size", "32"],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr
    # the production chunker may print trim warnings to stdout; the result
    # JSON is always the last line
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["files"] == 5
    assert payload["errors"] == 0


def test_cli_bench_search_exits_zero():
    proc = subprocess.run(
        [sys.executable, "-m", "bench.bench_search", "--fake", "--iterations", "1",
         "--corpus-files", "10", "--queries-file", "eval/no-such-golden.json"],
        cwd=REPO_ROOT, capture_output=True, text=True, timeout=300)
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    assert payload["latencies"]["samples"] >= 1