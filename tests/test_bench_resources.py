"""Tests for bench/bench_resources.py (CPU/RAM/disk resource sampler).

Fake /proc and cgroup files in tmp_path with injected paths and a fake
wall clock give fully controlled deltas; the CLI smoke test uses the real
system files of the test container and only asserts structure.
"""
import json

import pytest

from bench import bench_resources
from bench.bench_resources import (
    ResourceSampler,
    parse_bytes,
    parse_cpu_stat_usec,
    parse_meminfo,
    parse_proc_stat,
    summarize_samples,
)


class _FakeClock:
    """Monotonic clock the test advances manually."""

    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now

    def advance(self, delta):
        self.now += delta


def _host_sampler(tmp_path, **kwargs):
    """Sampler wired to (missing by default) fake host files under tmp_path."""
    kwargs.setdefault("proc_stat_path", str(tmp_path / "stat"))
    kwargs.setdefault("meminfo_path", str(tmp_path / "meminfo"))
    return ResourceSampler(scope="host", **kwargs)


# ---------------- scope detection ----------------

def test_scope_auto_detection(tmp_path):
    paths = dict(proc_stat_path=str(tmp_path / "stat"),
                 meminfo_path=str(tmp_path / "meminfo"),
                 cgroup_cpu_path=str(tmp_path / "cpu.stat"),
                 cgroup_mem_current_path=str(tmp_path / "memory.current"),
                 cgroup_mem_max_path=str(tmp_path / "memory.max"))
    assert ResourceSampler(scope="auto", **paths).scope == "host"
    (tmp_path / "memory.current").write_text("2048\n", encoding="utf-8")
    assert ResourceSampler(scope="auto", **paths).scope == "cgroup"
    assert ResourceSampler(scope="host", **paths).scope == "host"
    assert ResourceSampler(scope="cgroup", **paths).scope == "cgroup"


def test_sampler_validation():
    with pytest.raises(ValueError):
        ResourceSampler(scope="weird")
    with pytest.raises(ValueError):
        ResourceSampler(interval=0)


# ---------------- CPU percents with controlled deltas ----------------

def test_host_cpu_percent_controlled_delta(tmp_path):
    stat = tmp_path / "stat"
    # aggregate line: user nice system idle iowait irq softirq steal ...
    stat.write_text("cpu  100 0 0 900 0 0 0 0 0 0\n", encoding="utf-8")
    clock = _FakeClock()
    sampler = _host_sampler(tmp_path, wall_clock=clock)
    assert sampler.sample_once()["cpu_percent"] is None, "no delta on the first sample"
    # delta: total +1000 ticks, busy +150 -> 15.0 percent of all cores
    stat.write_text("cpu  250 0 0 1750 0 0 0 0 0 0\n", encoding="utf-8")
    clock.advance(1.5)
    assert sampler.sample_once()["cpu_percent"] == 15.0


def test_cgroup_cpu_percent_and_cap(tmp_path):
    cpu_stat = tmp_path / "cpu.stat"
    cpu_stat.write_text("usage_usec 1000000\nuser_usec 600000\n", encoding="utf-8")
    clock = _FakeClock()
    sampler = ResourceSampler(
        scope="cgroup", cgroup_cpu_path=str(cpu_stat),
        cgroup_mem_current_path=str(tmp_path / "memory.current"),
        wall_clock=clock)
    assert sampler.sample_once()["cpu_percent"] is None
    # +1,000,000 usec over 1.0 wall seconds -> exactly 100 percent of quota
    cpu_stat.write_text("usage_usec 2000000\n", encoding="utf-8")
    clock.advance(1.0)
    assert sampler.sample_once()["cpu_percent"] == 100.0
    # a jump far beyond the quota is capped at 999
    cpu_stat.write_text("usage_usec 12000000\n", encoding="utf-8")
    clock.advance(1.0)
    assert sampler.sample_once()["cpu_percent"] == 999.0


# ---------------- missing files ----------------

def test_missing_files_yield_nulls(tmp_path):
    sampler = _host_sampler(tmp_path)  # stat/meminfo do not exist
    sample = sampler.sample_once()
    assert sample["cpu_percent"] is None
    assert sample["mem_used_mb"] is None
    assert sample["mem_total_mb"] is None
    assert "ts" in sample


# ---------------- memory ----------------

def test_host_mem_from_meminfo(tmp_path):
    (tmp_path / "meminfo").write_text(
        "MemTotal:       204800 kB\n"
        "MemFree:         51200 kB\n"
        "MemAvailable:   102400 kB\n",
        encoding="utf-8")
    sample = _host_sampler(tmp_path).sample_once()
    assert sample["mem_total_mb"] == 200.0
    assert sample["mem_used_mb"] == 100.0, "used = MemTotal - MemAvailable"


def test_meminfo_falls_back_to_mem_free():
    parsed = parse_meminfo("MemTotal: 204800 kB\nMemFree: 102400 kB\n")
    assert parsed == (100.0, 200.0)


def test_cgroup_mem_files(tmp_path):
    (tmp_path / "memory.current").write_text("20971520\n", encoding="utf-8")  # 20 MiB
    (tmp_path / "memory.max").write_text("max\n", encoding="utf-8")
    sampler = ResourceSampler(
        scope="cgroup",
        cgroup_mem_current_path=str(tmp_path / "memory.current"),
        cgroup_mem_max_path=str(tmp_path / "memory.max"))
    sample = sampler.sample_once()
    assert sample["mem_used_mb"] == 20.0
    assert sample["mem_total_mb"] is None, "'max' means unlimited"
    (tmp_path / "memory.max").write_text("104857600\n", encoding="utf-8")  # 100 MiB
    sample = sampler.sample_once()
    assert sample["mem_total_mb"] == 100.0


# ---------------- parsing helpers ----------------

def test_parse_proc_stat():
    # total = 600, idle + iowait = 450 -> busy = 150
    assert parse_proc_stat("cpu  100 20 30 400 50 0 0 0 0 0\nintr 123\n") == (150.0, 600.0)
    assert parse_proc_stat("no cpu line here\n") is None
    assert parse_proc_stat("cpu \n") is None


def test_parse_cpu_stat_usec():
    assert parse_cpu_stat_usec("usage_usec 123\nuser_usec 1\n") == 123.0
    assert parse_cpu_stat_usec("garbage\n") is None
    assert parse_cpu_stat_usec("usage_usec abc\n") is None


def test_parse_bytes():
    assert parse_bytes("1024\n") == 1024.0
    assert parse_bytes("max\n") is None
    assert parse_bytes("\n") is None
    assert parse_bytes("junk\n") is None


def test_summarize_samples():
    samples = [
        {"cpu_percent": None, "mem_used_mb": 100.0},
        {"cpu_percent": 10.0, "mem_used_mb": 110.0},
        {"cpu_percent": 30.0, "mem_used_mb": None},
    ]
    agg = summarize_samples(samples)
    assert agg["cpu"] == {"min": 10.0, "mean": 20.0, "max": 30.0}
    assert agg["mem_used_mb"] == {"min": 100.0, "mean": 105.0, "max": 110.0}
    empty = summarize_samples([])
    assert empty["cpu"] == {"min": None, "mean": None, "max": None}
    assert empty["mem_used_mb"] == {"min": None, "mean": None, "max": None}


# ---------------- collection, disk, result document ----------------

def test_collect_and_result_document(tmp_path):
    (tmp_path / "stat").write_text("cpu  100 0 0 900 0 0 0 0 0 0\n", encoding="utf-8")
    sampler = _host_sampler(tmp_path, interval=0.01, disk_path=str(tmp_path))
    samples = sampler.collect(seconds=0.05)
    assert len(samples) >= 2
    result = sampler.result()
    assert result["scope"] == "host"
    assert result["interval_s"] == 0.01
    assert result["seconds"] is not None
    assert result["disk_path"] == str(tmp_path)
    assert result["disk"]["total_gb"] > 0
    assert result["disk"]["used_gb"] is not None
    assert len(result["samples"]) == len(samples)
    assert "cpu" in result["aggregate"] and "mem_used_mb" in result["aggregate"]


def test_disk_usage_of_missing_path(tmp_path):
    sampler = _host_sampler(tmp_path, disk_path=str(tmp_path / "no-such-dir"))
    assert sampler.disk() == {"total_gb": None, "used_gb": None, "free_gb": None}


# ---------------- CLI smoke (real system files of the container) ----------------

def test_cli_main(tmp_path):
    out = tmp_path / "res.json"
    rc = bench_resources.main(["--seconds", "2", "--interval", "0.5",
                               "--path", str(tmp_path), "--out", str(out)])
    assert rc == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["scope"] in ("host", "cgroup")
    assert len(payload["samples"]) >= 2
    assert payload["disk_path"] == str(tmp_path)
    assert payload["disk"]["total_gb"] > 0
    assert "aggregate" in payload
