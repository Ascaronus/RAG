"""CPU/RAM/disk resource sampler for benchmark runs (stdlib only).

Sources (every path is a constructor parameter, so tests can inject fake
files; nothing is read from hardcoded locations inside the methods):

* CPU, host scope: deltas of ``/proc/stat`` -- share of ALL cores in
  percent: ``100 * delta_busy / delta_total`` where ``delta_total`` sums
  every field of the aggregate ``cpu`` line and ``delta_busy`` subtracts
  idle + iowait.
* CPU, cgroup scope: ``/sys/fs/cgroup/cpu.stat`` (``usage_usec``) --
  percent of the cgroup quota: ``delta_usage_usec / delta_wall_seconds /
  1e6 * 100``, capped at 999 (a multi-core container can exceed 100).
* RAM, host scope: ``/proc/meminfo`` (MemTotal - MemAvailable).
* RAM, cgroup scope: ``memory.current`` / ``memory.max`` (bytes; the
  ``max`` token means unlimited and yields a null total).
* Disk: ``shutil.disk_usage`` at the measured path.

Scope ``auto`` picks ``cgroup`` when ``memory.current`` exists, otherwise
``host``. Missing files never raise: the affected fields are ``null``.
The first CPU sample is always ``null`` (there is no delta yet).

Usage:
    python -m bench.bench_resources [--interval S] [--seconds N]
                                    [--scope auto|host|cgroup]
                                    [--path DIR] [--out results.json]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import threading
import time
from datetime import datetime, timezone

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DEFAULT_PROC_STAT = "/proc/stat"
DEFAULT_MEMINFO = "/proc/meminfo"
DEFAULT_CGROUP_CPU_STAT = "/sys/fs/cgroup/cpu.stat"
DEFAULT_CGROUP_MEMORY_CURRENT = "/sys/fs/cgroup/memory.current"
DEFAULT_CGROUP_MEMORY_MAX = "/sys/fs/cgroup/memory.max"

# cgroup CPU percent is relative to the quota and may exceed 100 on
# multi-core containers; the cap keeps a stuck counter from reporting
# absurd values (documented in the module docstring).
CPU_PERCENT_CAP = 999.0


def parse_proc_stat(text: str) -> tuple[float, float] | None:
    """(busy_ticks, total_ticks) from the aggregate ``cpu`` line, or None.

    ``total`` sums every numeric field of the line; ``busy`` subtracts
    idle and iowait (field order: user nice system idle iowait irq
    softirq steal guest guest_nice).
    """
    for line in text.splitlines():
        if not line.startswith("cpu "):
            continue
        parts = line.split()
        try:
            fields = [float(x) for x in parts[1:]]
        except ValueError:
            return None
        if not fields:
            return None
        total = sum(fields)
        idle = fields[3] + (fields[4] if len(fields) > 4 else 0.0)
        return total - idle, total
    return None


def parse_meminfo(text: str) -> tuple[float, float] | None:
    """(used_mb, total_mb) from MemTotal/MemAvailable (kB), or None.

    Older kernels without MemAvailable fall back to MemFree.
    """
    vals: dict[str, float] = {}
    for line in text.splitlines():
        key, sep, rest = line.partition(":")
        if not sep:
            continue
        try:
            vals[key.strip()] = float(rest.strip().split()[0])
        except (ValueError, IndexError):
            continue
    total = vals.get("MemTotal")
    avail = vals.get("MemAvailable", vals.get("MemFree"))
    if total is None or avail is None:
        return None
    return round((total - avail) / 1024.0, 1), round(total / 1024.0, 1)


def parse_cpu_stat_usec(text: str) -> float | None:
    """``usage_usec`` from a cgroup ``cpu.stat`` file, or None."""
    for line in text.splitlines():
        key, sep, rest = line.partition(" ")
        if sep and key.strip() == "usage_usec":
            try:
                return float(rest.strip())
            except ValueError:
                return None
    return None


def parse_bytes(text: str) -> float | None:
    """Integer byte count; the cgroup ``max`` token yields None (unlimited)."""
    token = text.strip()
    if not token or token == "max":
        return None
    try:
        return float(token)
    except ValueError:
        return None


def summarize_samples(samples: list[dict]) -> dict:
    """min/mean/max of the non-null cpu_percent and mem_used_mb samples."""
    cpus = [s["cpu_percent"] for s in samples if s.get("cpu_percent") is not None]
    mems = [s["mem_used_mb"] for s in samples if s.get("mem_used_mb") is not None]

    def block(vals: list[float]) -> dict:
        if not vals:
            return {"min": None, "mean": None, "max": None}
        return {"min": round(min(vals), 1),
                "mean": round(sum(vals) / len(vals), 1),
                "max": round(max(vals), 1)}

    return {"cpu": block(cpus), "mem_used_mb": block(mems)}


class ResourceSampler:
    """Samples CPU/RAM at a fixed interval; every system path is injectable.

    ``wall_clock`` is injectable too (tests advance it manually and rewrite
    the fake source files); sample timestamps always come from the real
    wall clock. ``start()``/``stop()`` run collection in a daemon thread
    (embedded mode used by bench_live/bench_soak); ``collect(seconds)``
    blocks for a fixed duration (standalone CLI mode).
    """

    def __init__(self, scope: str = "auto", interval: float = 1.0,
                 disk_path: str | None = None,
                 proc_stat_path: str = DEFAULT_PROC_STAT,
                 meminfo_path: str = DEFAULT_MEMINFO,
                 cgroup_cpu_path: str = DEFAULT_CGROUP_CPU_STAT,
                 cgroup_mem_current_path: str = DEFAULT_CGROUP_MEMORY_CURRENT,
                 cgroup_mem_max_path: str = DEFAULT_CGROUP_MEMORY_MAX,
                 wall_clock=time.monotonic):
        if scope not in ("auto", "host", "cgroup"):
            raise ValueError(f"scope must be auto/host/cgroup, got {scope!r}")
        if interval <= 0:
            raise ValueError("interval must be > 0")
        self.interval = float(interval)
        self.proc_stat_path = proc_stat_path
        self.meminfo_path = meminfo_path
        self.cgroup_cpu_path = cgroup_cpu_path
        self.cgroup_mem_current_path = cgroup_mem_current_path
        self.cgroup_mem_max_path = cgroup_mem_max_path
        self.disk_path = disk_path or REPO_ROOT
        self._clock = wall_clock
        self.scope = self._detect_scope() if scope == "auto" else scope
        self._samples: list[dict] = []
        # host: (busy, total) ticks of the previous sample; cgroup:
        # (usage_usec, wall) of the previous sample; None until the first
        # successful read (the first CPU sample is therefore null).
        self._prev_cpu: tuple[float, float] | None = None
        self._elapsed: float | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _detect_scope(self) -> str:
        return "cgroup" if os.path.isfile(self.cgroup_mem_current_path) else "host"

    def _read(self, path: str) -> str | None:
        try:
            with open(path, encoding="utf-8", errors="replace") as f:
                return f.read()
        except OSError:
            return None

    def _cpu_percent(self, wall: float) -> float | None:
        """CPU percent for this sample; None on the first sample or no data.

        host: 100 * delta_busy / delta_total (share of ALL cores).
        cgroup: delta usage_usec / delta wall seconds / 1e6 * 100 (share of
        the quota), capped at CPU_PERCENT_CAP.
        """
        if self.scope == "cgroup":
            text = self._read(self.cgroup_cpu_path)
            usage = parse_cpu_stat_usec(text) if text is not None else None
            prev = self._prev_cpu
            self._prev_cpu = None if usage is None else (usage, wall)
            if usage is None or prev is None:
                return None
            d_usage = usage - prev[0]
            d_wall = wall - prev[1]
            if d_wall <= 0 or d_usage < 0:
                return None
            return min(CPU_PERCENT_CAP, round(d_usage / d_wall / 1e6 * 100.0, 1))
        text = self._read(self.proc_stat_path)
        cur = parse_proc_stat(text) if text is not None else None
        prev = self._prev_cpu
        self._prev_cpu = cur
        if cur is None or prev is None:
            return None
        d_total = cur[1] - prev[1]
        d_busy = cur[0] - prev[0]
        if d_total <= 0:
            return None
        return round(100.0 * d_busy / d_total, 1)

    def _mem(self) -> tuple[float | None, float | None]:
        """(used_mb, total_mb): host via /proc/meminfo, cgroup via memory.*."""
        if self.scope == "cgroup":
            text = self._read(self.cgroup_mem_current_path)
            if text is None:
                return None, None
            current = parse_bytes(text)
            if current is None:
                return None, None
            max_text = self._read(self.cgroup_mem_max_path)
            total = parse_bytes(max_text) if max_text is not None else None
            return (round(current / 1048576.0, 1),
                    round(total / 1048576.0, 1) if total is not None else None)
        text = self._read(self.meminfo_path)
        parsed = parse_meminfo(text) if text is not None else None
        if parsed is None:
            return None, None
        return parsed

    def sample_once(self) -> dict:
        """One sample: CPU percent (None without a delta) + memory + ts."""
        wall = self._clock()
        cpu = self._cpu_percent(wall)
        used, total = self._mem()
        return {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "cpu_percent": cpu,
            "mem_used_mb": used,
            "mem_total_mb": total,
        }

    def collect(self, seconds: float | None = None) -> list[dict]:
        """Sample every ``interval`` until ``seconds`` elapsed or stop().

        ``seconds=None`` collects until ``stop()`` is called (background
        mode). The first sample is taken immediately; returns a copy of the
        samples collected so far.
        """
        start = self._clock()
        while not self._stop.is_set():
            self._samples.append(self.sample_once())
            if seconds is not None and self._clock() - start >= seconds:
                break
            if self._stop.wait(self.interval):
                break
        self._elapsed = self._clock() - start
        return list(self._samples)

    def start(self) -> None:
        """Background collection (embedded mode for the other harnesses)."""
        self._stop.clear()
        self._thread = threading.Thread(target=self.collect,
                                        kwargs={"seconds": None}, daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 10.0) -> None:
        """Signal the background thread and wait for it to finish."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None

    def disk(self) -> dict:
        try:
            usage = shutil.disk_usage(self.disk_path)
        except OSError:
            return {"total_gb": None, "used_gb": None, "free_gb": None}
        gb = 1024.0 ** 3
        return {"total_gb": round(usage.total / gb, 2),
                "used_gb": round(usage.used / gb, 2),
                "free_gb": round(usage.free / gb, 2)}

    def result(self) -> dict:
        """Full result document: disk + samples + aggregate summary."""
        return {
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "scope": self.scope,
            "interval_s": self.interval,
            "seconds": round(self._elapsed, 3) if self._elapsed is not None else None,
            "disk_path": self.disk_path,
            "disk": self.disk(),
            "samples": list(self._samples),
            "aggregate": summarize_samples(self._samples),
        }


def _write_json(payload: str, out_path: str) -> int:
    try:
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(payload + "\n")
    except OSError as e:
        print(f"bench-resources: cannot write {out_path}: {e}", file=sys.stderr)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="CPU/RAM/disk resource sampler for benchmark runs (stdlib only)")
    ap.add_argument("--interval", type=float, default=1.0,
                    help="seconds between samples (default 1.0)")
    ap.add_argument("--seconds", type=int, default=60,
                    help="total sampling time in seconds (default 60)")
    ap.add_argument("--scope", choices=["auto", "host", "cgroup"], default="auto",
                    help="auto: cgroup when memory.current exists, else host (default auto)")
    ap.add_argument("--path", default=REPO_ROOT,
                    help="directory whose filesystem is measured for disk usage (default: repo root)")
    ap.add_argument("--out", default="", help="also write the result JSON to this path")
    args = ap.parse_args(argv)

    if args.interval <= 0:
        ap.error("--interval must be > 0")
    if args.seconds < 1:
        ap.error("--seconds must be >= 1")

    sampler = ResourceSampler(scope=args.scope, interval=args.interval,
                              disk_path=args.path)
    samples = sampler.collect(seconds=float(args.seconds))
    result = sampler.result()

    agg = result["aggregate"]
    cpu_label = "cgroup quota" if result["scope"] == "cgroup" else "all cores"
    print(f"bench-resources: scope={result['scope']} "
          f"interval={result['interval_s']}s samples={len(samples)}")
    print(f"cpu_percent ({cpu_label}): min={agg['cpu']['min']} "
          f"mean={agg['cpu']['mean']} max={agg['cpu']['max']}")
    print(f"mem_used_mb: min={agg['mem_used_mb']['min']} "
          f"mean={agg['mem_used_mb']['mean']} max={agg['mem_used_mb']['max']}")
    disk = result["disk"]
    print(f"disk {result['disk_path']}: total={disk['total_gb']}GB "
          f"used={disk['used_gb']}GB free={disk['free_gb']}GB")

    payload = json.dumps(result, ensure_ascii=False)
    if args.out:
        return _write_json(payload, args.out)
    print(payload)
    return 0


if __name__ == "__main__":
    sys.exit(main())
