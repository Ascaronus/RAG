"""Control plane (TB-55): file-based commands between the web panel and services.

Why files and not HTTP: the indexer has no HTTP server (it is a poll loop)
and the API must not expose a privileged port; the services already share
volumes, so commands travel as small JSON files on the ``rag-control``
volume (``RAG_CONTROL_DIR``, default ``/control``). One writer per file —
the panel writes commands, the indexer consumes them — no locking needed.

Files:
- ``pause.json``      — {"paused": bool, ...}: the indexer skips cycles and
  stops mid-cycle at a safe point (a saved batch boundary), so progress is
  kept and search keeps working over the existing index;
- ``trigger.json``    — a sync command: {"command_id", "scope": "all"|"source",
  "source": null|"owner/repo"|"name:slug", "full": bool, ...}. ``full``
  distinguishes a full rebuild (state entry reset, everything re-embedded)
  from a change check. The indexer acks by command_id, so a repeated click
  with the same id is never executed twice;
- ``ack.json``        — {"command_id", "result", "message", "finished_at"}:
  the result of the last processed command (the panel shows progress+result);
- ``rerank.json``     — {"mode": "none"|"blend"|"ce", ...}: the requested
  reranker mode; the API resolves it over the env default on every request
  (the file survives API restarts — "requested state" is durable), while
  the ACTUAL state (model loaded, errors) is reported by /status;
- ``audit.jsonl``     — append-only audit: initiator, time, component,
  parameters, result of every control command.

Hard rule: a command is only ever one of the allow-listed operations
(``ALLOWED_DOCKER_OPS`` / ``ALLOWED_SERVICES`` for the docker actions the
panel performs) — the panel never gets a raw docker socket call.
"""
import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path

CONTROL_DIR = Path(os.environ.get("RAG_CONTROL_DIR", "/control"))

RERANK_MODES = ("none", "blend", "ce")

# The panel may only perform these docker actions on these services.
ALLOWED_DOCKER_OPS = frozenset({"start", "stop", "restart", "status"})
ALLOWED_SERVICES = frozenset({"qdrant", "indexer", "api", "mcp", "web"})


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def new_command_id() -> str:
    return f"cmd-{uuid.uuid4().hex[:12]}"


def _write_json(name: str, data: dict):
    CONTROL_DIR.mkdir(parents=True, exist_ok=True)
    path = CONTROL_DIR / name
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, default=str), encoding="utf-8")
    tmp.replace(path)


def _read_json(name: str) -> dict | None:
    try:
        data = json.loads((CONTROL_DIR / name).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


# --- pause ---------------------------------------------------------------------

def is_paused() -> bool:
    data = _read_json("pause.json")
    return bool(data and data.get("paused"))


def set_paused(paused: bool, requested_by: str, command_id: str = "") -> dict:
    data = {
        "paused": bool(paused),
        "requested_at": utc_now(),
        "requested_by": requested_by,
        "command_id": command_id or new_command_id(),
    }
    _write_json("pause.json", data)
    audit({"component": "control", "operation": "pause" if paused else "resume",
           "params": {"paused": bool(paused)}, "initiator": requested_by,
           "command_id": data["command_id"]})
    return data


# --- sync trigger ----------------------------------------------------------------

def read_trigger() -> dict | None:
    return _read_json("trigger.json")


def clear_trigger():
    try:
        (CONTROL_DIR / "trigger.json").unlink()
    except OSError:
        pass


def issue_trigger(scope: str = "all", source: str | None = None, full: bool = False,
                  requested_by: str = "", command_id: str = "") -> dict:
    """The panel-side command writer. Scope: "all" or "source" (+ source key)."""
    if scope not in ("all", "source"):
        raise ValueError(f"scope must be all|source, got {scope!r}")
    if scope == "source" and not source:
        raise ValueError("scope=source requires a source key")
    data = {
        "command_id": command_id or new_command_id(),
        "scope": scope,
        "source": source,
        "full": bool(full),
        "requested_at": utc_now(),
        "requested_by": requested_by,
    }
    _write_json("trigger.json", data)
    audit({"component": "control", "operation": "sync",
           "params": {"scope": scope, "source": source, "full": bool(full)},
           "initiator": requested_by, "command_id": data["command_id"]})
    return data


def write_ack(command: dict, result: str, message: str = ""):
    _write_json("ack.json", {
        "command_id": command.get("command_id"),
        "result": result,
        "message": str(message)[:300],
        "finished_at": utc_now(),
    })


def read_ack() -> dict | None:
    return _read_json("ack.json")


def last_acked_id() -> str | None:
    ack = _read_json("ack.json")
    return ack.get("command_id") if ack else None


def is_duplicate(command: dict | None) -> bool:
    """A command whose id was already acked must never run again (double click)."""
    if not command:
        return False
    return command.get("command_id") is not None and command["command_id"] == last_acked_id()


# --- reranker override -------------------------------------------------------------

def read_rerank_override() -> str | None:
    """The requested reranker mode, or None (use the env default). Invalid -> None."""
    data = _read_json("rerank.json")
    mode = data.get("mode") if data else None
    return mode if mode in RERANK_MODES else None


def resolve_rerank_mode(default: str) -> str:
    """Effective mode: the control file wins over the env default when valid."""
    return read_rerank_override() or default


def set_rerank(mode: str, requested_by: str, command_id: str = "") -> dict:
    if mode not in RERANK_MODES:
        raise ValueError(f"mode must be one of {RERANK_MODES}, got {mode!r}")
    data = {
        "mode": mode,
        "requested_at": utc_now(),
        "requested_by": requested_by,
        "command_id": command_id or new_command_id(),
    }
    _write_json("rerank.json", data)
    audit({"component": "control", "operation": "rerank",
           "params": {"mode": mode}, "initiator": requested_by,
           "command_id": data["command_id"]})
    return data


# --- audit ---------------------------------------------------------------------------

def audit(entry: dict):
    """Append one audit record (initiator, time, component, params, result)."""
    try:
        CONTROL_DIR.mkdir(parents=True, exist_ok=True)
        record = {"ts": utc_now(), **entry}
        with (CONTROL_DIR / "audit.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
    except OSError:
        # the audit write must never break the command path; the command itself
        # is still acked, the gap is visible in the service log
        print("[control] audit write failed", flush=True)


def read_audit(limit: int = 200) -> list[dict]:
    """The last ``limit`` audit records, oldest first."""
    try:
        lines = (CONTROL_DIR / "audit.jsonl").read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    out = []
    for line in lines[-limit:]:
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


# --- docker allowlist (the panel-side actions, executed by the web module) ------------

def validate_docker_op(op: str, service: str) -> tuple[bool, str]:
    """Allow-list check for a docker action. Returns (ok, reason)."""
    if op not in ALLOWED_DOCKER_OPS:
        return False, f"operation {op!r} is not in the allow list"
    if service not in ALLOWED_SERVICES:
        return False, f"service {service!r} is not in the allow list"
    return True, ""
