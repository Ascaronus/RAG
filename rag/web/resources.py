"""Resource limits view and management for the panel.

The table below mirrors the resource contract in docker-compose.yml
(``deploy.resources.limits`` per service; total budget 2.7 CPU / 10496 MiB).
GET /resources reports, per service: the current limits (docker inspect),
the live usage (best-effort, docker stats), the recommended values from the
contract and an acceptability status against the single allowed range.

POST /resources applies a selection with ``docker update`` and persists it to
the control volume (``resources.json`` via the rag.control helpers), so the
choice survives panel restarts - ``docker update`` itself does not survive
container recreation, hence the startup re-apply (``reapply_selected``).
"""
import re

from rag import control
from rag.web import dockerctl, settings

# service -> container + recommended limits (the docker-compose.yml contract).
# Container names come from settings.CONTAINER_NAMES (single source of truth).
SERVICES: dict[str, dict] = {
    "qdrant": {"container": settings.CONTAINER_NAMES["qdrant"],
               "cpus": 0.8, "memory_mb": 2048},
    "indexer": {"container": settings.CONTAINER_NAMES["indexer"],
                "cpus": 1.0, "memory_mb": 4096},
    "api": {"container": settings.CONTAINER_NAMES["api"],
            "cpus": 0.5, "memory_mb": 3584},
    "mcp": {"container": settings.CONTAINER_NAMES["mcp"],
            "cpus": 0.2, "memory_mb": 512},
    "web": {"container": settings.CONTAINER_NAMES["web"],
            "cpus": 0.2, "memory_mb": 256},
}

# one allowed range for every service (the POST validation bounds)
ALLOWED_RANGE = {"cpus": {"min": 0.1, "max": 4.0},
                 "memory_mb": {"min": 128, "max": 8192}}

# status of a service's limits: ok | unlimited | below_min | critical | missing
SELECTION_FILE = "resources.json"

# docker stats memory units (MemUsage), factor to MiB
_MEM_FACTORS = {"b": 1 / 1048576, "kib": 1 / 1024, "mib": 1.0,
                "gib": 1024.0, "tib": 1024.0 * 1024}


# --- status and usage ----------------------------------------------------------------

def status_of(limits: dict | None) -> str:
    """ok | unlimited | below_min | critical | missing for measured limits."""
    if limits is None:
        return "missing"
    cpus = limits["cpus"]
    memory_mb = limits["memory_mb"]
    if cpus == 0 or memory_mb == 0:
        return "unlimited"  # a limit was left unset (docker reports 0)
    if cpus > ALLOWED_RANGE["cpus"]["max"] or memory_mb > ALLOWED_RANGE["memory_mb"]["max"]:
        return "critical"
    if cpus < ALLOWED_RANGE["cpus"]["min"] or memory_mb < ALLOWED_RANGE["memory_mb"]["min"]:
        return "below_min"
    return "ok"


def _parse_mem_mib(text: str) -> float | None:
    """Used-memory part of a docker stats MemUsage ("100MiB / 3.5GiB")."""
    used = text.split("/")[0].strip()
    m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*([A-Za-z]*)", used)
    if not m:
        return None
    factor = _MEM_FACTORS.get(m.group(2).lower())
    if factor is None:
        return None
    return float(m.group(1)) * factor


def _usage_for(stats: dict, container: str) -> dict | None:
    """Best-effort {"cpus", "memory_mb"} from all_stats(); None if absent."""
    st = stats.get(container)
    if not st:
        return None
    cpus = None
    memory_mb = None
    try:
        cpus = float(str(st.get("cpu_percent", "")).strip().rstrip("%")) / 100.0
    except ValueError:
        pass
    memory_mb = _parse_mem_mib(str(st.get("mem_usage", "")))
    if cpus is None and memory_mb is None:
        return None
    return {"cpus": cpus, "memory_mb": memory_mb}


# --- GET view -------------------------------------------------------------------------

def read_selected() -> dict | None:
    """The persisted selection (service -> record) from the control volume."""
    data = control._read_json(SELECTION_FILE)
    if not data:
        return None
    services = data.get("services")
    return services if isinstance(services, dict) and services else None


def resources_response() -> dict:
    """The full /resources payload (see the module docstring)."""
    stats = dockerctl.all_stats()
    services: dict = {}
    limits_cpus = 0.0
    limits_memory_mb = 0.0
    for name, cfg in SERVICES.items():
        container = cfg["container"]
        limits = dockerctl.container_limits(container)
        status = status_of(limits)
        usage = None if status == "missing" else _usage_for(stats, container)
        if limits is not None:
            # unlimited services contribute their set fields only (unset ones
            # are 0 anyway); missing containers are not summed at all
            limits_cpus += limits["cpus"]
            limits_memory_mb += limits["memory_mb"]
        services[name] = {
            "container": container,
            "limits": limits,
            "limits_set": bool(limits and limits["cpus"] > 0
                               and limits["memory_mb"] > 0),
            "usage": usage,
            "recommended": {"cpus": cfg["cpus"], "memory_mb": cfg["memory_mb"]},
            "status": status,
        }
    return {
        "allowed_range": ALLOWED_RANGE,
        "services": services,
        "totals": {
            "recommended_cpus": round(sum(c["cpus"] for c in SERVICES.values()), 6),
            "recommended_memory_mb": sum(c["memory_mb"] for c in SERVICES.values()),
            "limits_cpus": round(limits_cpus, 6),
            "limits_memory_mb": round(limits_memory_mb, 6),
        },
        "selected": read_selected(),
    }


# --- POST: validation, apply, persist -----------------------------------------------------

def validate_selection(service: str, cpus: float | None,
                       memory_mb: float | None) -> tuple[int, str] | None:
    """Check a POST payload; (status, detail) or None when valid."""
    if service not in SERVICES:
        return (404, f"unknown service {service!r}; "
                     f"known services: {', '.join(sorted(SERVICES))}")
    if cpus is None and memory_mb is None:
        return 422, "at least one of cpus/memory_mb is required"
    for field, value in (("cpus", cpus), ("memory_mb", memory_mb)):
        if value is None:
            continue
        bounds = ALLOWED_RANGE[field]
        if not (bounds["min"] <= value <= bounds["max"]):
            return (422, f"{field} must be within "
                         f"[{bounds['min']}, {bounds['max']}], got {value}")
    return None


def _fmt(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else str(value)


def update_args(service: str, cpus: float | None,
                memory_mb: float | None) -> list[str]:
    """docker CLI args: only the given flags are passed to ``docker update``."""
    args = ["update"]
    if cpus is not None:
        args += ["--cpus", _fmt(cpus)]
    if memory_mb is not None:
        args += ["--memory", _fmt(memory_mb) + "m"]
    args.append(SERVICES[service]["container"])
    return args


def save_selection(service: str, cpus: float | None, memory_mb: float | None,
                   requested_by: str) -> dict:
    """Merge the selection into resources.json (control volume).

    Reuses the rag.control JSON helpers; other services' records are kept."""
    data = control._read_json(SELECTION_FILE) or {}
    services = dict(data.get("services") or {})
    record = dict(services.get(service) or {})
    if cpus is not None:
        record["cpus"] = cpus
    if memory_mb is not None:
        record["memory_mb"] = memory_mb
    record["updated_at"] = control.utc_now()
    record["by"] = requested_by
    services[service] = record
    control._write_json(SELECTION_FILE, {"services": services})
    return services


# --- startup re-apply -------------------------------------------------------------------

def reapply_selected() -> None:
    """Re-apply the persisted selections at panel start (best-effort).

    ``docker update`` does not survive container recreation, so every start
    re-applies resources.json for the running containers. Each step is logged
    to stdout; any failure is contained per-service and never breaks the
    application start."""
    try:
        selected = read_selected()
    except Exception as e:  # a broken file must never break the start
        print(f"[resources] cannot read selections: {e}", flush=True)
        return
    if not selected:
        return
    for service, record in selected.items():
        try:
            _reapply_one(service, record)
        except Exception as e:
            print(f"[resources] apply failed for {service}: {e}", flush=True)


def _reapply_one(service: str, record) -> None:
    if service not in SERVICES:
        print(f"[resources] skipping unknown service {service!r}", flush=True)
        return
    if not isinstance(record, dict):
        print(f"[resources] skipping malformed record for {service!r}", flush=True)
        return
    cpus = record.get("cpus")
    memory_mb = record.get("memory_mb")
    if cpus is None and memory_mb is None:
        return
    if dockerctl.service_status(service).get("status") != "running":
        print(f"[resources] skipping {service}: container not running", flush=True)
        return
    args = update_args(service, cpus, memory_mb)
    ok, out = dockerctl.docker(args)
    if ok:
        print(f"[resources] applied {service}: {' '.join(args[1:-1])}", flush=True)
    else:
        print(f"[resources] docker update failed for {service}: {out}", flush=True)
