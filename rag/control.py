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
  "source": null|"owner/repo"|"name:slug", "full": bool, "action": "sync"
  |"bg_rollback", ...}. ``full`` distinguishes a full rebuild (state entry
  reset, everything re-embedded) from a change check; ``action`` (additive,
  defaults to ``"sync"`` for older writers) selects ``"bg_rollback"`` -- the
  blue-green alias switch back plus the state restore, no sync. The indexer
  acks by command_id, so a repeated click with the same id is never executed
  twice;
- ``ack.json``        — {"command_id", "result", "message", "finished_at"}:
  the result of the last processed command (the panel shows progress+result);
- ``rerank.json``     — {"mode": "none"|"blend"|"ce", ...}: the requested
  reranker mode; the API resolves it over the env default on every request
  (the file survives API restarts — "requested state" is durable), while
  the ACTUAL state (model loaded, errors) is reported by /status;
- ``audit.jsonl``     — append-only audit: initiator, time, component,
  parameters, result of every control command.

Configuration files (state, not one-shot commands; the panel is the only
writer, consumers re-read them by stat with a TTL — see
:func:`get_schedule` / :func:`get_disabled_sources` / :func:`get_mcp_tools` /
:func:`get_model_plan` and ``rag/web/users.py`` for the users store):

- ``users.json``      — panel users: {"version": 1, "users": [...]};
- ``schedule.json``   — indexer schedule overrides: {"version": 1,
  "interval_sec"?, "window"?, "sync_on_start"?, "updated_at", "updated_by"};
- ``sources.json``    — disabled sources: {"version": 1, "disabled": [...], ...};
- ``mcp_tools.json``  — MCP tool set: {"version": 1, "tools": [...], ...};
- ``models.json``     — embedding-model plan: {"version": 1,
  "models": [{"name", "model", "dim", "default"?, "collection"?}, ...],
  "updated_at", "updated_by"} — the panel-declared plan the indexer applies
  at startup (control > env ``RAG_EMBED_MODELS`` > the single-model default;
  a change needs an indexer restart plus a full re-index).
- ``retrieval_providers.json`` — retrieval-provider plan: {"version": 1,
  "providers": [{"name", "kind", "enabled"?, "contract"?, "weight"?,
  "enforces_acl"?, "config"?}, ...], "defaults"?: {...}, "updated_at",
  "updated_by"} — the panel-declared search-provider plan (control > env
  ``RAG_RETRIEVAL_PROVIDERS`` > the local-only default; the authoritative
  semantic validation is ``rag.retrieval.config.parse_retrieval_plan``).

Hard rule: a command is only ever one of the allow-listed operations
(``ALLOWED_DOCKER_OPS`` / ``ALLOWED_SERVICES`` for the docker actions the
panel performs) — the panel never gets a raw docker socket call.
"""
import json
import os
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

# rag.secrets is a shared stdlib-only building block (like control.py itself);
# it is NOT the indexer package - the "no indexer imports" rule stays intact
from rag.secrets import scrub_diagnostic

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
                  requested_by: str = "", command_id: str = "",
                  action: str = "sync") -> dict:
    """The panel-side command writer. Scope: "all" or "source" (+ source key).

    ``action`` (additive, default ``"sync"``) selects what the indexer runs
    for the command: ``"sync"`` is the historical behaviour (older trigger
    files never carried the field and readers default it), ``"bg_rollback"``
    switches the blue-green aliases back to the previous committed versions
    and restores the indexer state -- no sync runs for it. An unknown action
    is a ``ValueError`` (the same fail-fast shape as the scope check).
    """
    if scope not in ("all", "source"):
        raise ValueError(f"scope must be all|source, got {scope!r}")
    if scope == "source" and not source:
        raise ValueError("scope=source requires a source key")
    if action not in ("sync", "bg_rollback"):
        raise ValueError(f"action must be sync|bg_rollback, got {action!r}")
    data = {
        "command_id": command_id or new_command_id(),
        "scope": scope,
        "source": source,
        "full": bool(full),
        "action": action,
        "requested_at": utc_now(),
        "requested_by": requested_by,
    }
    _write_json("trigger.json", data)
    audit({"component": "control", "operation": "sync",
           "params": {"scope": scope, "source": source, "full": bool(full),
                      "action": action},
           "initiator": requested_by, "command_id": data["command_id"]})
    return data


def write_ack(command: dict, result: str, message: str = ""):
    """Ack the last processed command. ``message`` is sanitized BEFORE the
    truncation (RAG-46): a control error must never carry a secret into
    ack.json, which the panel shows. Known secret VALUES are the caller's
    job (the indexer masks the git token when it builds the message); this
    shared module applies the format recognition only. A sanitization failure
    yields a safe code, never the raw text."""
    try:
        safe = scrub_diagnostic(str(message))
    except Exception:
        safe = "message withheld (sanitization failed)"
    _write_json("ack.json", {
        "command_id": command.get("command_id"),
        "result": result,
        "message": safe[:300],
        "finished_at": utc_now(),
    })


def read_ack() -> dict | None:
    """The last ack. The message is sanitized on read as well: an ack written
    by an older version may still carry a raw error text (RAG-46)."""
    ack = _read_json("ack.json")
    if ack and isinstance(ack.get("message"), str):
        ack = dict(ack)
        try:
            ack["message"] = scrub_diagnostic(ack["message"])[:300]
        except Exception:
            ack["message"] = "message withheld (sanitization failed)"
    return ack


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


# --- panel-managed config files (TTL-cached, fail-safe) ----------------------------------
#
# users.json / schedule.json / sources.json / mcp_tools.json / models.json
# are configuration, not one-shot commands: the panel (web) is the only writer,
# consumers re-read them by stat with a TTL (the get_acl_store pattern in
# rag/api/deps.py).
# Priority is uniform: control file > environment variable > code default; a
# missing field falls back to env. A broken file never takes a consumer down:
# the previous behaviour (env/default) applies and the problem is logged once
# per transition into the broken state (users.json additionally reports
# ``users_reload_error`` to the audit journal — see rag/web/users.py).

CONFIG_RELOAD_TTL = 5.0

# cache state per config file path: {"mtime", "at", "value", "bad"}; keyed by
# the resolved path so a monkeypatched CONTROL_DIR (tests) never sees a stale
# entry from another directory.
_config_cache: dict[str, dict] = {}
_config_cache_lock = threading.Lock()


def _stat_mtime(file_path: Path) -> float | None:
    """The file mtime, or None when the stat fails (missing file, I/O error)."""
    try:
        return os.stat(file_path).st_mtime
    except OSError:
        return None


def _read_config_cached(name: str, validate) -> object | None:
    """TTL-cached read of a panel-managed config file (fail-safe).

    ``validate`` receives the parsed dict (version already checked) and
    returns the payload for consumers, or raises ``ValueError`` when the file
    is broken as a whole. Missing file -> None (env/default applies). Broken
    file -> one warning per transition into the broken state, then None (the
    previous behaviour applies). The cache short-circuits both the read and
    the warning while the mtime is unchanged.
    """
    path = CONTROL_DIR / name
    now = time.monotonic()
    with _config_cache_lock:
        key = str(path)
        entry = _config_cache.get(key)
        if entry is not None and now - entry["at"] < CONFIG_RELOAD_TTL:
            return entry["value"]
        mtime = _stat_mtime(path)
        if entry is not None and mtime == entry["mtime"]:
            entry["at"] = now  # unchanged (including "still missing")
            return entry["value"]
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            _config_cache[key] = {"mtime": None, "at": now, "value": None,
                                  "bad": False}
            return None
        except (OSError, ValueError):
            data = None
        if not isinstance(data, dict) or data.get("version") != 1:
            value = None
        else:
            try:
                value = validate(data)
            except ValueError:
                value = None
        bad = value is None
        if bad and not (entry and entry["bad"]):
            print(f"[control] {name}: invalid config file ({path}); falling "
                  f"back to env/default", flush=True)
        _config_cache[key] = {"mtime": mtime, "at": now, "value": value,
                              "bad": bad}
        return value


def invalidate_config(name: str):
    """Drop the cached read of a config file (the panel's write path).

    The panel is the writer AND a reader of the same files: right after a
    write (or a delete) it invalidates its own cache entry so the next read
    reflects the change immediately instead of waiting for the TTL.
    """
    _config_cache.pop(str(CONTROL_DIR / name), None)


def _valid_name_list(raw: list) -> list[str]:
    """Trim, drop empties, collapse duplicates (first occurrence wins)."""
    out: list[str] = []
    seen: set[str] = set()
    for item in raw:
        if not isinstance(item, str):
            raise ValueError("entries must be strings")
        name = item.strip()
        if not name or name in seen:
            continue
        seen.add(name)
        out.append(name)
    return out


def _warn_dropped_field(field: str, reason: str):
    print(f"[control] schedule.json: invalid {field} ({reason}); field "
          f"ignored, env applies", flush=True)


def _validate_schedule(data: dict) -> dict:
    """schedule.json -> only the VALID override fields (+ updated_* passthrough).

    A field with an invalid value is dropped (the consumer falls back to env
    for that field); the file as a whole is only broken when it is not a dict
    or its version is not 1 (handled by the caller).
    """
    out: dict = {}
    interval = data.get("interval_sec")
    if isinstance(interval, int) and not isinstance(interval, bool) and interval > 0:
        out["interval_sec"] = interval
    elif "interval_sec" in data:
        _warn_dropped_field("interval_sec", "not a positive integer")
    window = data.get("window")
    if isinstance(window, str):
        out["window"] = window
    elif "window" in data:
        _warn_dropped_field("window", "not a string")
    on_start = data.get("sync_on_start")
    if isinstance(on_start, bool):
        out["sync_on_start"] = on_start
    elif "sync_on_start" in data:
        _warn_dropped_field("sync_on_start", "not a boolean")
    for meta in ("updated_at", "updated_by"):
        if isinstance(data.get(meta), str):
            out[meta] = data[meta]
    return out


def get_schedule() -> dict | None:
    """Panel-managed schedule overrides, or None (no file / broken file).

    Only valid fields are present (``interval_sec``, ``window``,
    ``sync_on_start``); a field with an invalid value is dropped so the
    consumer falls back to env for it. ``updated_at``/``updated_by`` are
    passed through when present. The indexer consults this at the top of
    every loop iteration (control > env > code default).
    """
    return _read_config_cached("schedule.json", _validate_schedule)


def get_disabled_sources() -> list[str] | None:
    """Sources disabled from the panel, or None (no file / broken file).

    A missing/broken file means "nothing disabled" at the consumer (env and
    code defaults apply); an empty list is a valid state (everything on).
    """
    def validate(data: dict) -> list[str]:
        raw = data.get("disabled")
        if not isinstance(raw, list):
            raise ValueError("disabled must be a list of source names")
        return _valid_name_list(raw)

    return _read_config_cached("sources.json", validate)


def get_mcp_tools() -> list[str] | None:
    """Panel-managed MCP tool set, or None (no file / broken file).

    An empty tool list is treated as broken: disabling every tool through a
    malformed file must not happen silently — the env base (``RAG_MCP_TOOLS``
    or all tools) applies instead. Unknown names are the consumer's problem
    (the MCP server ignores them with a warning, keeping its known set).
    """
    def validate(data: dict) -> list[str]:
        raw = data.get("tools")
        if not isinstance(raw, list):
            raise ValueError("tools must be a list of tool names")
        names = _valid_name_list(raw)
        if not names:
            raise ValueError("tools must not be empty")
        return names

    return _read_config_cached("mcp_tools.json", validate)


def get_model_plan() -> list | None:
    """The embedding-model plan declared from the panel (models.json), or None.

    Structural read only (the payload must be a non-empty list); the
    authoritative semantic validation (names/dims/collections/default) is
    ``rag.indexer.models.parse_embed_models`` applied by ``active_models()``.
    An empty list counts as broken (the same fail-safe rule as the MCP tool
    set: a malformed file must never empty the plan — the env baseline
    applies instead). A missing/broken file means None (env > default
    applies). Priority: control file > env > default. Stdlib-only on
    purpose: control.py is imported by every service and must not pull the
    indexer package.
    """
    def validate(data: dict) -> list:
        raw = data.get("models")
        if not isinstance(raw, list):
            raise ValueError("models must be a list of plan entries")
        if not raw:
            raise ValueError("models must not be empty")
        return raw

    return _read_config_cached("models.json", validate)


def get_retrieval_plan() -> dict | None:
    """The retrieval-provider plan declared from the panel, or None.

    Structural read only (``providers`` must be a non-empty list,
    ``defaults`` an object when present); the authoritative semantic
    validation (names/kinds/contract/weights/default selection) is
    ``rag.retrieval.config.parse_retrieval_plan`` applied by
    ``active_retrieval_plan()``. An empty list counts as broken (the same
    fail-safe rule as the model plan). A missing/broken file means None
    (env > default applies). Priority: control file > env > default.
    Stdlib-only on purpose, like every control read.
    """
    def validate(data: dict) -> dict:
        raw = data.get("providers")
        if not isinstance(raw, list):
            raise ValueError("providers must be a list of provider entries")
        if not raw:
            raise ValueError("providers must not be empty")
        defaults = data.get("defaults")
        if defaults is not None and not isinstance(defaults, dict):
            raise ValueError("defaults must be an object")
        out: dict = {"providers": raw}
        if defaults is not None:
            out["defaults"] = defaults
        return out

    return _read_config_cached("retrieval_providers.json", validate)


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
