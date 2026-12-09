"""Docker actions for the panel, allow-list enforced (TB-55).

The container talks to the host docker socket; the panel never gets a raw
docker call — every operation is checked against ``rag.control``'s allow-list
(``ALLOWED_DOCKER_OPS`` x ``ALLOWED_SERVICES``) before anything is executed.
Socket access is root-equivalent on the host, which is why the panel must
stay off the public internet (Tailscale/loopback binding, reverse proxy).

Status is read with ``docker inspect``; start/stop/restart shell out to the
docker CLI (installed in the image). Every call is bounded by a timeout so a
wedged container cannot pin a panel request.
"""
import subprocess

from rag import control

from rag.web import settings

DOCKER_TIMEOUT = 30


def container_for(service: str) -> str | None:
    return settings.CONTAINER_NAMES.get(service)


def docker(args: list[str]) -> tuple[bool, str]:
    """Run the docker CLI; (ok, output). Never raises."""
    try:
        proc = subprocess.run(
            ["docker", *args],
            capture_output=True, text=True, timeout=DOCKER_TIMEOUT,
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