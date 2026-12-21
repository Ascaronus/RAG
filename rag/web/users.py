"""Panel user management: the merged user store behind RAG_WEB_USERS.

The panel authenticates against two sources, merged at lookup time:

- ``RAG_WEB_USERS`` (env, ``rag.web.settings.USERS``): the bootstrap/legacy
  store — a JSON mapping of name -> {password_hash, role, sensitive};
- ``users.json`` on the control volume (``RAG_CONTROL_DIR``): the store the
  panel manages through the /control/users endpoints, format (version 1)::

      {"version": 1, "users": [{"name": ..., "password_hash": ...,
                                "roles": ["view"|"manage"|"sensitive"],
                                "enabled": bool, "updated_at": str}]}

Merge rules (the documented priorities):

- on a name collision the ENV user wins — the file entry is shadowed and the
  name is managed through .env + panel restart (the CRUD endpoints reject
  updates/deletes of env names with 409);
- among duplicates INSIDE the file the first occurrence wins (a duplicate is
  a manual-edit anomaly; the panel's own CRUD never creates one);
- a disabled file user is invisible to :func:`lookup` — the session dies
  exactly like for a removed user.

Password hashes use the ``pbkdf2_sha256$...`` format of ``RAG_WEB_USERS``
(``rag.web.auth.hash_password`` — imported lazily inside the CRUD functions
because auth.py imports this module). Hashes and passwords never reach the
HTTP responses, the audit journal or the log; listings carry name/roles/
enabled/source/updated_at only.

Lifecycle (the fail-fast/fail-safe principle of the control files):

- startup: a users.json that exists but fails validation raises RuntimeError
  at import — the panel must not start with a silently wrong user store;
- hot reload: the file is re-read through a stat cache with a 5 s TTL (the
  ``rag/api/deps.py::get_acl_store`` pattern); a broken file at reload time
  keeps the previous store, prints a warning and journals a system
  ``users_reload_error`` audit record;
- a missing users.json is the normal bootstrap state (env users only); the
  first panel write creates the file atomically (``control._write_json``).
"""
import json
import threading
import time
from pathlib import Path

from fastapi import HTTPException

from rag import control
from rag.web import settings

ROLES = ("view", "manage", "sensitive")
MIN_PASSWORD_LENGTH = 10

# The hot-reload cache (the get_acl_store pattern): {"data": the validated
# file entries or None until the first successful load, "mtime": the mtime
# the data was loaded from, "at": the monotonic time of the last check}.
_users_cache: dict = {"data": None, "mtime": None, "at": 0.0}
_users_lock = threading.Lock()
USERS_RELOAD_TTL = 5.0


# --- file access -----------------------------------------------------------------------

def _users_path() -> Path:
    """The users.json path on the control volume."""
    return control.CONTROL_DIR / "users.json"


def _validate_entry(raw, index: int) -> dict:
    """One validated users.json entry; ValueError with a field-level detail.

    The panel is the only writer and always emits the full contract shape, so
    any deviation (a missing field, a wrong type, an unknown role) means the
    file was edited by hand or corrupted — the whole file is rejected. The
    messages carry field paths only, never values: the detail text is safe to
    journal."""
    if not isinstance(raw, dict):
        raise ValueError(f"users[{index}] is not an object")
    name = raw.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"users[{index}].name must be a non-empty string")
    password_hash = raw.get("password_hash")
    if not isinstance(password_hash, str) or not password_hash:
        raise ValueError(f"users[{index}].password_hash must be a non-empty string")
    roles = raw.get("roles")
    if (not isinstance(roles, list) or not roles
            or any(not isinstance(r, str) or r not in ROLES for r in roles)):
        raise ValueError(f"users[{index}].roles must be a non-empty list of "
                         + "/".join(ROLES))
    enabled = raw.get("enabled")
    if not isinstance(enabled, bool):
        raise ValueError(f"users[{index}].enabled must be a boolean")
    updated_at = raw.get("updated_at")
    if not isinstance(updated_at, str):
        raise ValueError(f"users[{index}].updated_at must be a string")
    return {"name": name, "password_hash": password_hash,
            "roles": list(roles), "enabled": enabled,
            "updated_at": updated_at}


def _load_users_file(path: Path) -> list[dict]:
    """Read and validate users.json.

    FileNotFoundError propagates when the file is missing (the caller treats
    it as the env-only state); any content problem raises ValueError with the
    detail text used by the reload journal. Duplicate names are NOT a file
    error: the first occurrence wins (documented merge rule)."""
    text = path.read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except ValueError as e:
        raise ValueError(f"not valid JSON: {e}") from e
    if not isinstance(data, dict):
        raise ValueError("not a JSON object")
    if data.get("version") != 1:
        raise ValueError("version must be 1")
    users = data.get("users")
    if not isinstance(users, list):
        raise ValueError("no 'users' list")
    return [_validate_entry(entry, i) for i, entry in enumerate(users)]


def _journal_reload_error(e: Exception):
    """Warning + system audit record for a failed hot reload; never raises.

    The events volume is mounted read-only in the web container, so the
    journal channel of the panel is the control audit (audit.jsonl); the
    detail text carries the validation message only — no hash, no password."""
    print(f"[users] hot reload failed; keeping the previous store: {e}",
          flush=True)
    try:
        control.audit({"component": "web", "operation": "users_reload_error",
                       "params": {"detail": f"users.json: {e}"},
                       "initiator": "system", "command_id": "",
                       "result": "error"})
    except Exception:  # pragma: no cover - control.audit guards its own I/O
        pass  # journaling must never break authentication


def _file_users() -> list[dict]:
    """The current users.json entries, hot-reloaded through a stat TTL cache.

    - missing file: the env users are the whole store (deleting users.json
      resets the panel to env-only, by design — the first panel write
      bootstraps the file again);
    - unchanged mtime within the TTL: the cached entries;
    - broken file at reload time: the previous entries are kept, a warning is
      printed and ``users_reload_error`` is journaled (fail-safe); the retry
      happens on the next TTL expiry, like the ACL store.

    The returned list belongs to the cache: callers must not mutate it (the
    CRUD functions copy before writing)."""
    now = time.monotonic()
    with _users_lock:
        if (_users_cache["data"] is not None and _users_cache["at"]
                and now - _users_cache["at"] < USERS_RELOAD_TTL):
            return _users_cache["data"]
        path = _users_path()
        try:
            mtime = path.stat().st_mtime
        except OSError:
            mtime = None
        if mtime is None:
            _users_cache.update(data=[], mtime=None, at=now)
            return _users_cache["data"]
        if _users_cache["data"] is not None and mtime == _users_cache["mtime"]:
            _users_cache["at"] = now
            return _users_cache["data"]
        try:
            loaded = _load_users_file(path)
        except (OSError, ValueError) as e:
            _journal_reload_error(e)
            _users_cache["at"] = now
            return _users_cache["data"] or []
        _users_cache.update(data=loaded, mtime=mtime, at=now)
        return _users_cache["data"]


def _invalidate_cache():
    """Force the next read to re-parse the file (after a panel write)."""
    with _users_lock:
        _users_cache.update(data=None, mtime=None, at=0.0)


def _save_entries(entries: list[dict]):
    """Write users.json atomically (the panel is the single writer)."""
    control._write_json("users.json", {"version": 1, "users": entries})
    _invalidate_cache()


# --- the merged store --------------------------------------------------------------------

def _env_roles(cfg: dict) -> list[str]:
    """The roles list of an env entry: view|manage from ``role`` plus the
    separate ``sensitive`` right."""
    roles = ["manage"] if cfg.get("role") == "manage" else ["view"]
    if cfg.get("sensitive"):
        roles.append("sensitive")
    return roles


def _env_record(cfg: dict) -> dict:
    """The env entry as a lookup record; env users are always enabled."""
    roles = _env_roles(cfg)
    return {"password_hash": str(cfg.get("password_hash", "")),
            "role": "manage" if "manage" in roles else "view",
            "sensitive": "sensitive" in roles,
            "source": "env", "enabled": True,
            # the env store carries no timestamps: "" marks "unknown"
            "updated_at": ""}


def lookup(name: str) -> dict | None:
    """The effective record for ``name``, or None when unknown or disabled.

    The record shape: ``{"password_hash", "role", "sensitive", "source",
    "enabled", "updated_at"}``; ``role`` is "manage" when the roles carry it,
    else "view"; ``sensitive`` mirrors the separate right. The env store wins
    over the file on name collisions; a disabled file user is invisible here
    (the session dies like for a removed user)."""
    cfg = settings.USERS.get(name)
    if isinstance(cfg, dict):
        return _env_record(cfg)
    for entry in _file_users():
        if entry["name"] == name:
            if not entry["enabled"]:
                return None
            return {"password_hash": entry["password_hash"],
                    "role": "manage" if "manage" in entry["roles"] else "view",
                    "sensitive": "sensitive" in entry["roles"],
                    "source": "file", "enabled": True,
                    "updated_at": entry["updated_at"]}
    return None


def list_users() -> list[dict]:
    """The merged user list for the panel, sorted by name.

    Env entries first (they win the merge), then the file entries not shadowed
    by an env name. No hashes and no secrets: name/roles/enabled/source/
    updated_at only."""
    out: list[dict] = []
    seen: set[str] = set()
    for name, cfg in settings.USERS.items():
        if not isinstance(cfg, dict):
            continue  # a malformed env entry is ignored, not fatal
        out.append({"name": name, "roles": _env_roles(cfg), "enabled": True,
                    "source": "env", "updated_at": ""})
        seen.add(name)
    for entry in _file_users():
        if entry["name"] in seen:
            continue  # shadowed by the env entry (documented priority)
        seen.add(entry["name"])
        out.append({"name": entry["name"], "roles": list(entry["roles"]),
                    "enabled": entry["enabled"], "source": "file",
                    "updated_at": entry["updated_at"]})
    out.sort(key=lambda item: item["name"])
    return out


def _active_manage_count(exclude: str = "") -> int:
    """The number of active manage users in the merged store.

    Active = enabled AND carrying the manage role. ``exclude`` skips one name
    (the user being updated/deleted). A file entry shadowed by an env name is
    not counted — the env entry (always enabled) is the effective one."""
    count = 0
    seen: set[str] = set()
    for name, cfg in settings.USERS.items():
        if not isinstance(cfg, dict):
            continue
        seen.add(name)
        if cfg.get("role") == "manage":
            count += 1
    for entry in _file_users():
        name = entry["name"]
        if name in seen:
            continue  # shadowed by the env entry counted above
        seen.add(name)
        if name != exclude and entry["enabled"] and "manage" in entry["roles"]:
            count += 1
    return count


# --- CRUD (the panel writer side) ---------------------------------------------------------

def _clean_roles(values) -> list[str] | None:
    """Validate a client roles list: a non-empty subset of ROLES.

    Values are trimmed, empties dropped and duplicates collapsed (order kept);
    None means "invalid" and the caller turns it into a 400."""
    if not isinstance(values, list):
        return None
    out: list[str] = []
    for v in values:
        if not isinstance(v, str):
            return None
        v = v.strip()
        if not v:
            continue
        if v not in ROLES:
            return None
        if v not in out:
            out.append(v)
    return out or None


def create_user(body, by: str) -> dict:
    """Create a panel user in users.json.

    Validations (400): non-empty name, password of at least
    ``MIN_PASSWORD_LENGTH`` characters, roles a non-empty subset of
    ``ROLES``. A name that already exists in the merged store — env or file —
    is 409. The password is hashed with ``auth.hash_password`` (the
    ``pbkdf2_sha256$...`` format of RAG_WEB_USERS; the import is lazy because
    auth.py imports this module) and the hash is the only secret that reaches
    the file — it is never returned or audited. ``by`` is the acting user;
    the audit entry is written by the caller (the file format carries no
    updated_by)."""
    name = (body.name or "").strip()
    if not name:
        raise HTTPException(status_code=400, detail="name must not be empty")
    password = body.password or ""
    if len(password) < MIN_PASSWORD_LENGTH:
        raise HTTPException(
            status_code=400,
            detail=f"password must be at least {MIN_PASSWORD_LENGTH} characters")
    roles = _clean_roles(body.roles)
    if roles is None:
        raise HTTPException(
            status_code=400,
            detail=f"roles must be a non-empty subset of {'/'.join(ROLES)}")
    if name in settings.USERS or any(e["name"] == name for e in _file_users()):
        raise HTTPException(status_code=409,
                            detail=f"user {name!r} already exists")
    from rag.web import auth  # lazy: auth.py imports this module (cycle break)
    entries = [dict(e) for e in _file_users()]
    entries.append({"name": name,
                    "password_hash": auth.hash_password(password),
                    "roles": roles,
                    "enabled": bool(body.enabled),
                    "updated_at": control.utc_now()})
    _save_entries(entries)
    return {"ok": True, "name": name, "roles": roles,
            "enabled": bool(body.enabled)}


def update_user(name: str, body, by: str) -> dict:
    """Partial update of a file user: password, roles and/or enabled.

    An env user is managed through .env + restart (409); an unknown name is
    404; an invalid password or roles list is 400. Lockout guard: the last
    active manage user of the merged store can neither lose the manage role
    nor be disabled (409) — the panel must never lock itself out. ``by`` is
    the acting user for the caller's audit entry."""
    if name in settings.USERS:
        raise HTTPException(
            status_code=409,
            detail=f"user {name!r} is defined by RAG_WEB_USERS; "
                   "edit .env and restart the panel to change it")
    entries = [dict(e) for e in _file_users()]
    target = None
    for entry in entries:
        if entry["name"] == name:
            target = entry
            break
    if target is None:
        raise HTTPException(status_code=404, detail=f"user {name!r} not found")
    new_roles = target["roles"]
    new_enabled = target["enabled"]
    if body.roles is not None:
        cleaned = _clean_roles(body.roles)
        if cleaned is None:
            raise HTTPException(
                status_code=400,
                detail=f"roles must be a non-empty subset of {'/'.join(ROLES)}")
        new_roles = cleaned
    if body.password is not None:
        if len(body.password) < MIN_PASSWORD_LENGTH:
            raise HTTPException(
                status_code=400,
                detail=f"password must be at least {MIN_PASSWORD_LENGTH} characters")
        from rag.web import auth  # lazy: auth.py imports this module (cycle break)
        target["password_hash"] = auth.hash_password(body.password)
    if body.enabled is not None:
        new_enabled = bool(body.enabled)
    # lockout guard: demoting or disabling the last active manage user of the
    # merged store would lock the panel out of its own management endpoints
    if (target["enabled"] and "manage" in target["roles"]
            and ("manage" not in new_roles or not new_enabled)
            and _active_manage_count(exclude=name) == 0):
        raise HTTPException(
            status_code=409,
            detail=f"user {name!r} is the last active manage user; "
                   "promote or enable another manage user first")
    target["roles"] = new_roles
    target["enabled"] = new_enabled
    target["updated_at"] = control.utc_now()
    _save_entries(entries)
    return {"ok": True, "name": name, "roles": new_roles,
            "enabled": new_enabled}


def delete_user(name: str, by: str) -> dict:
    """Remove a file user from users.json.

    An env user is managed through .env + restart (409); an unknown name is
    404; the last active manage user of the merged store cannot be deleted
    (409, lockout guard). Duplicates of the name (a manual-edit anomaly) are
    removed together — the panel keeps names unique. ``by`` is the acting
    user for the caller's audit entry."""
    if name in settings.USERS:
        raise HTTPException(
            status_code=409,
            detail=f"user {name!r} is defined by RAG_WEB_USERS; "
                   "edit .env and restart the panel to change it")
    entries = [dict(e) for e in _file_users()]
    removed = [e for e in entries if e["name"] == name]
    if not removed:
        raise HTTPException(status_code=404, detail=f"user {name!r} not found")
    was_active_manage = any(e["enabled"] and "manage" in e["roles"]
                            for e in removed)
    if was_active_manage and _active_manage_count(exclude=name) == 0:
        raise HTTPException(
            status_code=409,
            detail=f"user {name!r} is the last active manage user; "
                   "promote or enable another manage user first")
    remaining = [e for e in entries if e["name"] != name]
    _save_entries(remaining)
    return {"ok": True, "name": name}


# --- startup fail-fast ---------------------------------------------------------------------

def _startup_check():
    """Fail fast when users.json exists but fails validation.

    The panel must not start with a silently wrong user store — the same
    pattern as the ACL store (rag/api/deps.py). A missing file is the normal
    bootstrap state (env users only)."""
    try:
        _load_users_file(_users_path())
    except FileNotFoundError:
        return
    except (OSError, ValueError) as e:
        raise RuntimeError(f"users.json is invalid at {_users_path()}: {e}") from e


_startup_check()
