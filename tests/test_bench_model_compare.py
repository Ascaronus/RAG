"""Tests for bench/bench_model_compare.py (per-model CPU/RAM comparison).

All sampling and model loading is injected: stub samplers feed controlled
sample sets and stub loaders record their calls, so no test reads /proc and
none needs fastembed, numpy or tiktoken. The CLI smoke tests run the real
fake-mode harness on a tiny corpus with a stubbed sampler factory.
"""
import json
import time

import pytest

from bench import bench_model_compare
from bench.bench_model_compare import run_bench
from bench.bench_resources import summarize_samples
from rag.model_catalog import KNOWN_MODELS


# ---------------- stubs ----------------

class _StubSampler:
    """ResourceSampler-compatible stand-in feeding fixed samples."""

    def __init__(self, samples=None, scope="cgroup"):
        self._samples = list(samples or [])
        self.scope = scope
        self.started = 0
        self.stopped = 0

    def start(self):
        self.started += 1

    def stop(self):
        self.stopped += 1

    def result(self):
        return {"samples": list(self._samples),
                "aggregate": summarize_samples(self._samples)}


class _StubModel:
    """Loader product: fixed vector width, optional failing batch."""

    def __init__(self, width=8, fail_on=None):
        self.width = width
        self.fail_on = fail_on  # 0-based call index that raises
        self.calls = 0

    def embed(self, batch):
        self.calls += 1
        if self.fail_on is not None and self.calls - 1 == self.fail_on:
            raise RuntimeError("stub embed failure")
        return [[0.0] * self.width for _ in batch]


def _stub_loader(width=8):
    """Loader recording (model_name, mode) calls; products are _StubModel."""
    def loader(model_name, mode):
        loader.calls.append((model_name, mode))
        return _StubModel(width=width)
    loader.calls = []
    return loader


def _sampler_factory(samples, report_scope=None):
    """Sampler factory recording (scope, interval) calls.

    ``report_scope`` overrides the scope the stub reports (simulating the
    auto -> cgroup resolution); without it the stub echoes the requested
    scope.
    """
    def factory(scope, interval):
        factory.calls.append((scope, interval))
        return _StubSampler(samples, scope=report_scope or scope)
    factory.calls = []
    return factory


# ---------------- default fake loader, shared workload ----------------

def test_run_bench_fake_default_loader():
    """Default fake loader: catalog dims, one shared workload for all models."""
    result = run_bench(files=3, repo_size_kb=16, seed=5,
                       sampler_factory=_sampler_factory([]))
    assert result["mode"] == "fake"
    assert [m["name"] for m in result["models"]] == ["minilm", "mpnet", "e5"]
    assert [m["model"] for m in result["models"]] == \
        [e["model"] for e in KNOWN_MODELS]
    assert [m["dim"] for m in result["models"]] == [384, 768, 1024]
    # one corpus and one chunking pass: every model sees the same chunks
    assert len({m["chunks"] for m in result["models"]}) == 1
    assert result["models"][0]["chunks"] > 0
    for m in result["models"]:
        assert m["errors"] == []
        assert m["embeddings"] == m["chunks"]


def test_run_bench_result_structure():
    """Every contract field is present; loader and sampler get the right args."""
    loader = _stub_loader(width=8)
    sampler = _sampler_factory([])
    result = run_bench(models=["minilm", "mpnet"], files=2, repo_size_kb=8,
                       seed=1, interval=0.5, scope="host",
                       loader=loader, sampler_factory=sampler)
    for key in ("timestamp", "mode", "seed", "files", "repo_size_kb",
                "chunker", "interval_s", "scope", "models"):
        assert key in result, f"missing result key: {key}"
    assert result["mode"] == "fake"
    assert result["seed"] == 1
    assert result["files"] == 2
    assert result["repo_size_kb"] == 8
    assert result["interval_s"] == 0.5
    assert result["scope"] == "host"
    assert result["chunker"] in ("rag.chunking", "bench-fallback")
    # the loader receives full model names, the sampler the run scope/interval
    assert loader.calls == [(KNOWN_MODELS[0]["model"], "fake"),
                            (KNOWN_MODELS[1]["model"], "fake")]
    assert sampler.calls == [("host", 0.5), ("host", 0.5)]
    for m in result["models"]:
        for key in ("name", "model", "dim", "load_seconds", "chunks",
                    "embeddings", "seconds", "embeddings_per_sec", "cpu",
                    "mem_used_mb", "mem_baseline_mb", "mem_peak_mb",
                    "mem_delta_mb", "errors"):
            assert key in m, f"missing model key: {key}"
        assert m["errors"] == []
        assert m["embeddings"] == m["chunks"] > 0
        assert set(m["cpu"]) == {"min", "mean", "max"}
        assert set(m["mem_used_mb"]) == {"min", "mean", "max"}


# ---------------- model name resolution ----------------

def test_full_name_dim_measured_from_first_vector():
    """Unknown full names pass through; dim comes from the first vector."""
    result = run_bench(models=["org/some-model"], files=2, repo_size_kb=8,
                       seed=1, loader=_stub_loader(width=16),
                       sampler_factory=_sampler_factory([]))
    m = result["models"][0]
    assert m["name"] == "some-model", "name is the last path segment"
    assert m["model"] == "org/some-model"
    assert m["dim"] == 16, "dim measured from the produced vectors"


def test_known_full_name_reports_last_segment_and_catalog_dim():
    """A catalog model passed by full name keeps its canonical width."""
    full = KNOWN_MODELS[1]["model"]  # mpnet, 768 dims
    result = run_bench(models=[full], files=2, repo_size_kb=8, seed=1,
                       sampler_factory=_sampler_factory([]))
    m = result["models"][0]
    assert m["model"] == full
    assert m["name"] == full.rsplit("/", 1)[-1]
    assert m["dim"] == 768


def test_unknown_alias_system_exit_lists_known():
    """A typo is a clear error naming the known aliases, not a silent run."""
    with pytest.raises(SystemExit) as exc_info:
        run_bench(models=["minilms"], files=2, repo_size_kb=8, seed=1,
                  sampler_factory=_sampler_factory([]))
    msg = str(exc_info.value)
    assert "minilms" in msg
    for alias in ("minilm", "mpnet", "e5"):
        assert alias in msg


# ---------------- error isolation ----------------

def test_model_error_isolated_others_continue():
    """A load failure marks one model; the remaining models still run."""
    def loader(model_name, mode):
        loader.calls += 1
        if loader.calls == 1:
            raise RuntimeError("stub load failure")
        return _StubModel(width=8)
    loader.calls = 0

    result = run_bench(models=["minilm", "mpnet"], files=2, repo_size_kb=8,
                       seed=1, loader=loader,
                       sampler_factory=_sampler_factory([]))
    first, second = result["models"]
    assert len(first["errors"]) == 1
    assert "stub load failure" in first["errors"][0]
    assert first["embeddings"] == 0
    assert first["load_seconds"] is None, "failed load has no load time"
    assert second["errors"] == []
    assert second["embeddings"] == second["chunks"] > 0


def test_batch_failure_isolated_within_model():
    """A failing batch is recorded; later batches and the model continue."""
    class _FlakyModel:
        def __init__(self):
            self.calls = 0

        def embed(self, batch):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("stub batch failure")
            return [[0.0] * 4 for _ in batch]

    result = run_bench(models=["minilm"], files=4, repo_size_kb=32, seed=1,
                       loader=lambda name, mode: _FlakyModel(),
                       sampler_factory=_sampler_factory([]))
    m = result["models"][0]
    assert len(m["errors"]) == 1
    assert "stub batch failure" in m["errors"][0]
    assert 0 < m["embeddings"] < m["chunks"], "first batch lost, rest counted"


def test_embed_length_mismatch_is_recorded():
    """embed returning the wrong vector count is a model error, not a crash."""
    class _ShortModel:
        def embed(self, batch):
            return [[0.0] * 4 for _ in batch[:-1]]  # one vector short

    result = run_bench(models=["minilm"], files=2, repo_size_kb=8, seed=1,
                       loader=lambda name, mode: _ShortModel(),
                       sampler_factory=_sampler_factory([]))
    m = result["models"][0]
    assert m["errors"], "length mismatch must be recorded"
    assert any("embed returned" in e for e in m["errors"])
    assert m["embeddings"] == 0


def test_generator_embed_result_is_supported():
    """fastembed returns a generator from embed(); the phase materializes it.

    Regression: len() on the generator raised TypeError on every batch in
    --real mode, while the list-returning stub loader hid the bug from the
    tests. A full model name is used so the dim is measured from the first
    materialized vector.
    """
    class _GeneratorModel:
        def embed(self, batch):
            def gen():
                for _ in batch:
                    yield [0.0] * 6
            return gen()

    result = run_bench(models=["org/gen-model"], files=2, repo_size_kb=8,
                       seed=1, loader=lambda name, mode: _GeneratorModel(),
                       sampler_factory=_sampler_factory([]))
    m = result["models"][0]
    assert m["errors"] == []
    assert m["embeddings"] == m["chunks"] > 0
    assert m["dim"] == 6, "dim measured from the first materialized vector"


# ---------------- sampler stubs: memory and aggregates ----------------

def test_mem_baseline_peak_delta_from_stub_samples():
    """baseline/peak/delta and aggregates come from the injected samples."""
    samples = [
        {"cpu_percent": None, "mem_used_mb": 100.0, "mem_total_mb": 2048.0},
        {"cpu_percent": 12.0, "mem_used_mb": 150.0, "mem_total_mb": 2048.0},
        {"cpu_percent": 30.0, "mem_used_mb": 120.0, "mem_total_mb": 2048.0},
    ]
    result = run_bench(models=["minilm"], files=2, repo_size_kb=8, seed=1,
                       loader=_stub_loader(),
                       sampler_factory=_sampler_factory(samples,
                                                         report_scope="cgroup"))
    m = result["models"][0]
    assert m["mem_baseline_mb"] == 100.0, "first non-null sample is the baseline"
    assert m["mem_peak_mb"] == 150.0
    assert m["mem_delta_mb"] == 50.0
    assert m["cpu"] == {"min": 12.0, "mean": 21.0, "max": 30.0}
    assert m["mem_used_mb"] == {"min": 100.0, "mean": 123.3, "max": 150.0}
    # the sampler's resolved scope wins over the requested "auto"
    assert result["scope"] == "cgroup"


def test_null_samples_yield_null_fields():
    """Null memory samples produce null fields, never a crash."""
    samples = [
        {"cpu_percent": None, "mem_used_mb": None, "mem_total_mb": None},
        {"cpu_percent": None, "mem_used_mb": None, "mem_total_mb": None},
    ]
    result = run_bench(models=["minilm"], files=2, repo_size_kb=8, seed=1,
                       loader=_stub_loader(),
                       sampler_factory=_sampler_factory(samples))
    m = result["models"][0]
    assert m["mem_baseline_mb"] is None
    assert m["mem_peak_mb"] is None
    assert m["mem_delta_mb"] is None
    assert m["cpu"] == {"min": None, "mean": None, "max": None}
    assert m["mem_used_mb"] == {"min": None, "mean": None, "max": None}


def test_empty_samples_do_not_crash():
    """A phase without samples (host without /proc) stays null-safe."""
    result = run_bench(models=["minilm"], files=2, repo_size_kb=8, seed=1,
                       loader=_stub_loader(),
                       sampler_factory=_sampler_factory([]))
    m = result["models"][0]
    assert m["mem_baseline_mb"] is None
    assert m["mem_peak_mb"] is None
    assert m["mem_delta_mb"] is None
    assert m["errors"] == []


def test_sampler_without_aggregate_key_falls_back():
    """A minimal sampler (no aggregate) still yields cpu/mem blocks."""
    class _MinimalSampler:
        scope = "host"

        def __init__(self, samples):
            self._samples = samples

        def start(self):
            pass

        def stop(self):
            pass

        def result(self):
            return {"samples": list(self._samples)}

    samples = [{"cpu_percent": 5.0, "mem_used_mb": 64.0}]
    result = run_bench(models=["minilm"], files=2, repo_size_kb=8, seed=1,
                       loader=_stub_loader(),
                       sampler_factory=lambda scope, interval:
                       _MinimalSampler(samples))
    m = result["models"][0]
    assert m["cpu"] == {"min": 5.0, "mean": 5.0, "max": 5.0}
    assert m["mem_baseline_mb"] == 64.0
    assert m["mem_peak_mb"] == 64.0
    assert m["mem_delta_mb"] == 0.0


# ---------------- timing ----------------

def test_load_seconds_measured():
    """load_seconds reflects the loader call (stub sleeps to be measurable)."""
    def slow_loader(model_name, mode):
        time.sleep(0.005)
        return _StubModel(width=4)

    result = run_bench(models=["minilm"], files=2, repo_size_kb=8, seed=1,
                       loader=slow_loader,
                       sampler_factory=_sampler_factory([]))
    m = result["models"][0]
    assert m["load_seconds"] is not None
    assert m["load_seconds"] > 0


# ---------------- CLI ----------------

def test_main_cli_out_file(tmp_path, monkeypatch, capsys):
    """CLI writes a valid JSON file and prints the human summary."""
    monkeypatch.setattr(bench_model_compare, "_default_sampler_factory",
                        lambda scope, interval: _StubSampler([], scope="host"))
    out = tmp_path / "res.json"
    rc = bench_model_compare.main(["--fake", "--models", "minilm",
                                   "--files", "2", "--repo-size", "8",
                                   "--out", str(out)])
    assert rc == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["mode"] == "fake"
    assert payload["models"][0]["name"] == "minilm"
    assert payload["models"][0]["dim"] == 384
    assert payload["models"][0]["errors"] == []
    stdout = capsys.readouterr().out
    assert "bench-model-compare:" in stdout
    assert "minilm" in stdout


def test_main_unknown_flag_system_exit():
    """An unknown flag is an argparse failure (SystemExit), not a run."""
    with pytest.raises(SystemExit):
        bench_model_compare.main(["--bogus-flag"])


def test_main_exit_code_one_on_model_error(tmp_path, monkeypatch, capsys):
    """A model error makes the run exit 1; the payload still lands on stdout."""
    def failing_loader(model_name, mode):
        raise RuntimeError("stub load failure")
    monkeypatch.setattr(bench_model_compare, "_default_loader", failing_loader)
    monkeypatch.setattr(bench_model_compare, "_default_sampler_factory",
                        lambda scope, interval: _StubSampler([], scope="host"))
    rc = bench_model_compare.main(["--fake", "--models", "minilm",
                                   "--files", "2", "--repo-size", "8"])
    assert rc == 1
    stdout = capsys.readouterr().out
    # the result JSON is always the last line of stdout
    payload = json.loads(stdout.strip().splitlines()[-1])
    assert payload["models"][0]["errors"]
