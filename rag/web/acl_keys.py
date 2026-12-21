"""API key management for the panel (TB-62 phase 3, epic TB-64).

The web panel edits the same ``acl.json`` the API reads: the file lives on
the control volume (``RAG_ACL_FILE``, ``/control/acl.json`` in the container,
the web container has read-write access to it). The API hot-reloads the file
by mtime (see ``rag/api/deps.py``), so panel edits take effect without a
restart; this module only needs to write the file through
``rag.acl.save_acl_file`` (atomic write + ``.bak`` backup + validation).

File format (version 1)::

    {"version": 1, "keys": [{"name": ..., "key": "<secret>",
                             "kb": [...], "source": [...], "repo": [...]}]}

Secret handling:

- Secrets live in the file in plain text (same as TB-59) and are read here
  only to manipulate entries; they are NEVER logged and NEVER written to the
  audit (the caller in main.py audits only non-secret fields).
- ``list_keys`` returns the key value masked via ``acl.mask_secret`` unless
  the user has the ``sensitive`` right, which receives the full value.
- ``create_key`` never accepts a secret from the client: it generates one
  with ``secrets.token_urlsafe(32)`` and returns it exactly once in the
  creation response so the creator can distribute it.
- ``rotate_key`` regenerates the secret of an existing key (the name and the
  scopes stay) and returns the new secret exactly once; the old secret stops
  working after the api's next hot reload (<= 5 s), without a restart.

An empty ``RAG_ACL_FILE`` means the feature is off: every entry point raises
a clear ``HTTPException`` (503) instead of failing with a 500.
"""
import json
import os
import secrets
from datetime import datetime, timezone
from pathlib import Path

from fastapi import HTTPException

from rag import acl

# the feature-disabled status: the ACL management endpoints exist but the
# panel has no RAG_ACL_FILE configured, so there is nothing to manage
NOT_CONFIGURED = 503


def acl_file_path() -> str:
    """The ``RAG_ACL_FILE`` value (trimmed); empty means the feature is off."""
    return os.environ.get("RAG_ACL_FILE", "").strip()


def _require_configured() -> str:
    """The ACL file path, or a clear 503 when RAG_ACL_FILE is not set."""
    path = acl_file_path()
    if not path:
        raise HTTPException(
            status_code=NOT_CONFIGURED,
            detail="ACL key management is not configured: set RAG_ACL_FILE")
    return path


def _read_entries(path: str) -> list[dict]:
    """The raw version-1 key entries from the ACL file.

    A missing file is treated as an empty key list (the first key created
    through the panel bootstraps the file). An existing but unreadable or
    malformed file raises ``HTTPException`` (500): the panel must not
    overwrite a broken file with a guess about its content. The entries are
    returned as parsed; full-document validation happens in
    ``acl.save_acl_file`` before anything is written. Secrets are never
    logged here.
    """
    if not os.path.isfile(path):
        return []
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as e:
        raise HTTPException(status_code=500, detail=f"cannot read the ACL file: {e}")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        raise HTTPException(status_code=500,
                            detail="the ACL file is not valid JSON")
    if not isinstance(data, dict):
        raise HTTPException(status_code=500, detail="the ACL file is not a JSON object")
    entries = data.get("keys")
    if not isinstance(entries, list):
        raise HTTPException(status_code=500, detail="the ACL file has no 'keys' list")
    return entries


def _clean_scope(values) -> list[str]:
    """Trim the scope values, drop empties and duplicates, keep the order."""
    out: list[str] = []
    for v in values or []:
        if not isinstance(v, str):
            continue
        v = v.strip()
        if v and v not in out:
            out.append(v)
    return out


def _display(entry: dict, sensitive: bool) -> dict:
    """One entry for a response: full secret for a sensitive user, else mask."""
    secret = str(entry.get("key", ""))
    item = {"name": entry.get("name"),
            "key": secret if sensitive else acl.mask_secret(secret)}
    for dim in acl.SCOPES:
        item[dim] = _clean_scope(entry.get(dim))
    return item


# --- CRUD operations -------------------------------------------------------------------

def list_keys(user: dict) -> dict:
    """All file-defined keys for the panel; masked unless the user is sensitive.

    Only the ACL file entries are listed; the legacy env keys
    (``RAG_API_KEYS``/``RAG_API_KEY``) are not part of this file and stay
    managed through the environment (they are shown on /connection)."""
    path = _require_configured()
    sensitive = bool(user.get("sensitive"))
    entries = _read_entries(path)
    keys = [_display(e, sensitive) for e in entries if isinstance(e, dict)]
    return {"keys": keys}


def create_key(body, user: dict) -> dict:
    """Create a scoped key; the secret is generated here, never taken from the client.

    ``body`` carries ``name`` plus the ``kb``/``source``/``repo`` scope lists
    (a pydantic model in main.py). A duplicate ``name`` is rejected with 409;
    the entry must carry at least one scope value (``acl.validate_new_key_entry``,
    400 on violation). The full secret is returned ONCE in the result so the
    creator can distribute it; subsequent listings show it masked (unless the
    viewer has the ``sensitive`` right)."""
    path = _require_configured()
    entries = _read_entries(path)
    name = (body.name or "").strip()
    if any(isinstance(e, dict) and str(e.get("name", "")).strip() == name
           for e in entries):
        raise HTTPException(status_code=409,
                            detail=f"a key named {name!r} already exists")
    secret = secrets.token_urlsafe(32)
    if any(isinstance(e, dict) and e.get("key") == secret for e in entries):
        # astronomically unlikely (token_urlsafe(32)); refuse rather than
        # produce a file that fails validation on save
        raise HTTPException(status_code=409, detail="generated key collides; retry")
    entry = {"name": name, "key": secret}
    for dim in acl.SCOPES:
        values = _clean_scope(getattr(body, dim, None))
        if values:
            entry[dim] = values
    try:
        acl.validate_new_key_entry(entry)
    except acl.AclError as e:
        raise HTTPException(status_code=400, detail=str(e))
    entries.append(entry)
    try:
        acl.save_acl_file(entries, path)
    except acl.AclError as e:
        raise HTTPException(status_code=400, detail=str(e))
    result = _display(entry, sensitive=True)
    result["note"] = ("this is the only response that carries the full key "
                      "value; store it now")
    return result


def update_key(name: str, body, user: dict) -> dict:
    """Replace the scopes of an existing key; the name and the secret stay.

    ``body`` carries the new ``kb``/``source``/``repo`` lists. An unknown
    ``name`` is 404; a result with no scope value left is 400 (a key must
    stay scoped; unscoped is reserved for the legacy env keys)."""
    path = _require_configured()
    entries = _read_entries(path)
    target = None
    for e in entries:
        if isinstance(e, dict) and str(e.get("name", "")).strip() == name:
            target = e
            break
    if target is None:
        raise HTTPException(status_code=404, detail=f"key {name!r} not found")
    updated = dict(target)
    for dim in acl.SCOPES:
        values = _clean_scope(getattr(body, dim, None))
        if values:
            updated[dim] = values
        else:
            updated.pop(dim, None)
    if not any(updated.get(dim) for dim in acl.SCOPES):
        raise HTTPException(
            status_code=400,
            detail="at least one of kb/source/repo must be set: "
                   "a key cannot become unscoped")
    try:
        acl.validate_new_key_entry(updated)
    except acl.AclError as e:
        raise HTTPException(status_code=400, detail=str(e))
    # write the updated entry back in place, keeping every other entry as-is
    new_entries = [updated if e is target else e for e in entries]
    try:
        acl.save_acl_file(new_entries, path)
    except acl.AclError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return _display(updated, sensitive=bool(user.get("sensitive")))


def delete_key(name: str, user: dict) -> dict:
    """Revoke a key by removing its entry from the ACL file.

    An unknown ``name`` is 404. The API picks the change up on its next hot
    reload, so revocation takes effect without a restart."""
    path = _require_configured()
    entries = _read_entries(path)
    new_entries = [e for e in entries
                   if not (isinstance(e, dict)
                           and str(e.get("name", "")).strip() == name)]
    if len(new_entries) == len(entries):
        raise HTTPException(status_code=404, detail=f"key {name!r} not found")
    try:
        acl.save_acl_file(new_entries, path)
    except acl.AclError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"ok": True, "name": name}


# --- key rotation -------------------------------------------------------------------

def rotate_key(name: str) -> dict:
    """Regenerate the secret of an existing key; name and scopes stay.

    The entry is rewritten in place through ``acl.save_acl_file`` (atomic
    write + ``.bak`` backup + validation), so the api picks the change up on
    its next hot reload (<= 5 s) and the OLD secret stops working without a
    restart. The new secret is generated here (``secrets.token_urlsafe(32)``)
    and returned exactly once in the result — it is never stored anywhere
    else and never reaches the audit (the caller audits only the name).

    An unknown ``name`` is 404; a key without scopes cannot be produced (the
    entry keeps its scopes, so ``save_acl_file`` validation passes as-is).
    Env keys (``RAG_API_KEYS``/``RAG_API_KEY``) are not part of this file and
    are not rotatable here — they change through the environment + restart.
    """
    path = _require_configured()
    entries = _read_entries(path)
    target = None
    for e in entries:
        if isinstance(e, dict) and str(e.get("name", "")).strip() == name:
            target = e
            break
    if target is None:
        raise HTTPException(status_code=404, detail=f"key {name!r} not found")
    new_secret = secrets.token_urlsafe(32)
    if any(isinstance(e, dict) and e is not target and e.get("key") == new_secret
           for e in entries):
        # astronomically unlikely (token_urlsafe(32)); refuse rather than
        # produce a file that fails validation on save
        raise HTTPException(status_code=409, detail="generated key collides; retry")
    updated = dict(target)
    updated["key"] = new_secret
    # write the rotated entry back in place, keeping every other entry as-is
    new_entries = [updated if e is target else e for e in entries]
    try:
        acl.save_acl_file(new_entries, path)
    except acl.AclError as e:
        raise HTTPException(status_code=400, detail=str(e))
    return {"name": name, "key": new_secret,
            "rotated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}