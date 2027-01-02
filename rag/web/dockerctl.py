"""Docker actions for the panel, allow-list enforced (TB-55, RAG-74).

The panel never gets a raw docker call — every operation is checked against
``rag.control``'s allow-list (``ALLOWED_DOCKER_OPS`` x ``ALLOWED_SERVICES``)
before anything is executed.

Transport (RAG-74, feature flag — default OFF): with ``RAG_DOCKER_PROXY_URL``
set (the compose proxy mode) every docker CLI call is pointed at the scoped
proxy (``rag/dockerproxy.py``) through ``DOCKER_HOST``; the proxy is the only
container that may hold the host socket and it forwards just the allow-listed
panel operations (fail-closed). Without the variable the CLI uses the ambient
environment as before — the historical direct ``/var/run/docker.sock`` mount —
so an upgrade never changes behaviour on its own. Socket/proxy access is
root-equivalent on the host, which is why the panel must stay off the public
internet (Tailscale/loopback binding, reverse proxy).

Status is read with ``docker inspect``; start/stop/restart shell out to the
docker CLI (installed in the image). Every call is bounded by a timeout so a
wedged container cannot pin a panel request.
"""
import os
import subprocess

from rag import control

from rag.web import settings

DOCKER_TIMEOUT = 30


def container_for(service: str) -> str | None:
    return settings.CONTAINER_NAMES.get(service)


def docker(args: list[str]) -> tuple[bool, str]:
    """Run the docker CLI; (ok, output). Never raises.

    ``RAG_DOCKER_PROXY_URL`` (RAG-74 proxy mode) routes the CLI through the
    scoped proxy via ``DOCKER_HOST``; when unset the ambient environment
    decides (legacy direct-socket mode, unchanged)."""
    env = None
    proxy_url = os.environ.get("RAG_DOCKER_PROXY_URL", "").strip()
    if proxy_url:
        env = {**os.environ, "DOCKER_HOST": proxy_url}
    try:
        proc = subprocess.run(
            ["docker", *args],
            capture_output=True, text=True, timeout=DOCKER_TIMEOUT, env=env,
        )
        output = (proc.stdout or proc.stderr).strip()
        return proc.returncode == 0, output[:500]
    except (OSError, subprocess.TimeoutExpired) as e:
        return False, str(e)[:300]


def service_status(service: str) -> dict:
    """{"service", "container", "status": running|exited|...|unknown}."""
    name = container_for(service)
    if name is None:
        return {"service": service, "container": None, "status": "unknown"}
    ok, out = docker(["inspect", "-f", "{{.State.Status}}", name])
    return {"service": service, "container": name,
            "status": out if ok else "unknown"}


def container_limits(container: str) -> dict | None:
    """Current resource limits of a container: {"cpus", "memory_mb"}.

    ``docker inspect`` of ``.HostConfig.NanoCpus`` / ``.HostConfig.Memory``:
    0 means "not set" (unlimited). Returns None when the container cannot be
    inspected (missing or not running). Never raises."""
    ok, out = docker(["inspect", "--format",
                      "{{.HostConfig.NanoCpus}} {{.HostConfig.Memory}}", container])
    if not ok:
        return None
    parts = out.split()
    if len(parts) != 2:
        return None
    try:
        nano_cpus = int(parts[0])
        memory = int(parts[1])
    except ValueError:
        return None
    return {"cpus": nano_cpus / 1e9, "memory_mb": memory / 1048576}


def service_action(op: str, service: str) -> dict:
    """Allow-listed start/stop/restart. Returns {"ok", "op", "service", "detail"}."""
    ok, reason = control.validate_docker_op(op, service)
    if not ok:
        return {"ok": False, "op": op, "service": service, "detail": reason}
    name = container_for(service)
    if name is None:
        return {"ok": False, "op": op, "service": service, "detail": "unknown service"}
    ok, out = docker([op, name])
    return {"ok": ok, "op": op, "service": service,
            "detail": out if not ok else "ok"}


def all_status() -> list[dict]:
    return [service_status(s) for s in ("qdrant", "indexer", "api", "mcp", "web")]


def all_stats() -> dict:
    """CPU/RAM of the RUNNING rag containers (docker stats --no-stream).

    Stopped containers are absent here (stats shows running ones only); their
    state is in all_status(). Never raises."""
    names = [settings.CONTAINER_NAMES[s]
             for s in ("qdrant", "indexer", "api", "mcp", "web")]
    ok, out = docker(["stats", "--no-stream", "--format",
                      "{{.Name}}|{{.CPUPerc}}|{{.MemUsage}}|{{.MemPerc}}", *names])
    stats: dict = {}
    if ok:
        for line in out.splitlines():
            parts = line.split("|")
            if len(parts) == 4:
                stats[parts[0]] = {"cpu_percent": parts[1],
                                   "mem_usage": parts[2],
                                   "mem_percent": parts[3]}
    return stats


def disk_usage() -> list:
    """Host docker disk overview (docker system df). Never raises.

    The CLI template field is TotalCount, not Total (the docker 27 CLI in
    the web image rejects {{.Total}} for the df rows)."""
    ok, out = docker(["system", "df", "--format",
                      "{{.Type}}|{{.TotalCount}}|{{.Active}}|{{.Size}}|{{.Reclaimable}}"])
    rows = []
    if ok:
        for line in out.splitlines():
            parts = line.split("|")
            if len(parts) == 5:
                rows.append({"type": parts[0], "total": parts[1],
                             "active": parts[2], "size": parts[3],
                             "reclaimable": parts[4]})
    return rows