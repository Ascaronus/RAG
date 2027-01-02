"""Panel-side backup management: list, snapshot and restore rag.backup bundles.

Bundles live on a dedicated docker volume (``rag-backups``): the api container
mounts it read-write and executes ``python -m rag.backup`` (the only component
with Qdrant access and the indexer state); the web container mounts it
read-only — it reads the manifests and triggers the commands through the host
docker socket with a FIXED argv (the pattern of resources.py: the allow-list
of rag.control guards the service actions; backup commands are not service
actions, so the argv is built here from constants only — no user input ever
reaches the command line except the validated bundle name).

Security: the bundle name is the only client-supplied path fragment and it is
validated against ``[A-Za-z0-9._-]+`` (path traversal is a 400); the manifest
and the docker output never carry key values (rag.backup checksums and copies
the ACL file as raw bytes); responses carry names, sizes and flags only.

Lessons (RAG-75): the panel asks for the lessons store on EVERY snapshot
(``--include-lessons``, body default true) so agent memory is covered without
opt-in; rag.backup skips the item with a log line when the store file is
absent (feature off is a legitimate state, not an error). The ACL store stays
explicit opt-in (``--include-acl``): it carries key material.
"""
import json
import os
import re
from pathlib import Path

from fastapi import HTTPException

from rag import backup
from rag.web import dockerctl, settings

# The web-side view of the bundle volume (the api container mounts the same
# volume at API_BACKUPS_DIR; the compose mount is fixed, the env exists so a
# non-standard deployment can point the panel at its own mount).
BACKUPS_DIR = Path(os.environ.get("RAG_BACKUPS_DIR", "/backups"))

# The bundle directory INSIDE the api container — the fixed target of the
# snapshot --out argument and of the restore --manifest path.
API_BACKUPS_DIR = "/backups"

# A bundle name is a server-generated UTC stamp (rag.backup.utc_stamp); the
# mask rejects anything that could escape the volume (path traversal, shell
# metacharacters are not reachable anyway — dockerctl.docker takes an argv).
# The dot-only names (".", "..") are rejected on top of the mask: they match
# it yet resolve to a parent directory, which must never reach the command.
NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")


def _read_manifest(name: str) -> dict | None:
    """The bundle manifest as read locally, or None when unreadable."""
    path = BACKUPS_DIR / name / backup.MANIFEST_NAME
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return manifest if isinstance(manifest, dict) else None


def _manifest_summary(manifest: dict) -> dict:
    """The display fields of a manifest: created, size, collections, side files."""
    items = [item for item in (manifest.get("items") or [])
             if isinstance(item, dict)]
    kinds = {item.get("kind") for item in items}
    return {
        "created_at": manifest.get("created"),
        "size_bytes": sum(int(item.get("size") or 0) for item in items),
        "collections": sorted({item["collection"] for item in items
                               if item.get("kind") == backup.KIND_SNAPSHOT
                               and item.get("collection")}),
        "with_acl": backup.KIND_ACL in kinds,
        "has_graph": backup.KIND_GRAPH in kinds,
        "has_state": backup.KIND_STATE in kinds,
        "has_lessons": backup.KIND_LESSONS in kinds,
    }


def list_backups() -> list[dict]:
    """Every readable bundle in BACKUPS_DIR, newest first.

    A directory counts as a bundle only when its manifest.json is present and
    parses; an unreadable manifest hides the bundle from the list (the data
    may still be restorable by hand — the list is a view, not a guarantee).
    """
    out: list[dict] = []
    if not BACKUPS_DIR.is_dir():
        return out
    for child in BACKUPS_DIR.iterdir():
        if not child.is_dir():
            continue
        manifest = _read_manifest(child.name)
        if manifest is None:
            continue
        entry = {"name": child.name}
        entry.update(_manifest_summary(manifest))
        out.append(entry)
    out.sort(key=lambda entry: entry["name"], reverse=True)
    return out


def create_backup(with_acl: bool, with_lessons: bool = True) -> dict:
    """Take a snapshot bundle through the api container; return its summary.

    The bundle name is a server-generated UTC stamp (rag.backup.utc_stamp) —
    the client never chooses it. The command is the fixed argv
    ``docker exec <api> python -m rag.backup snapshot --out /backups/<name>``
    (``--include-acl`` when requested; ``--include-lessons`` by default —
    rag.backup skips the item when the store file is absent); a docker failure
    is a 502 carrying the command output (names and messages only — never
    secrets).
    """
    name = backup.utc_stamp()
    args = ["exec", settings.CONTAINER_NAMES["api"], "python", "-m",
            "rag.backup", "snapshot", "--out", f"{API_BACKUPS_DIR}/{name}"]
    if with_acl:
        args.append("--include-acl")
    if with_lessons:
        args.append("--include-lessons")
    ok, out = dockerctl.docker(args)
    if not ok:
        raise HTTPException(
            status_code=502,
            detail=f"backup snapshot failed: {out or 'docker command failed'}")
    manifest = _read_manifest(name)
    if manifest is None:
        raise HTTPException(
            status_code=502,
            detail=f"backup {name!r} reported success but its manifest "
                   f"is not readable under {BACKUPS_DIR}")
    result = {"name": name}
    result.update(_manifest_summary(manifest))
    return result


def restore_backup(name: str, confirm: bool) -> dict:
    """Restore a bundle through the api container; return its summary.

    ``confirm`` must be true (the caller confirms an explicit 400 otherwise —
    a restore replaces live collections); the name is validated against
    NAME_RE (traversal is a 400); a bundle without a readable manifest is a
    404. The command is the fixed argv ``docker exec <api> python -m
    rag.backup restore --manifest /backups/<name>/manifest.json``; the
    restore itself is fail-fast and complete-before-mutation (rag.backup).
    """
    if not confirm:
        raise HTTPException(
            status_code=400,
            detail="restore requires confirm: true (it replaces live data)")
    if not NAME_RE.match(name or "") or name in (".", ".."):
        raise HTTPException(status_code=400, detail=f"invalid backup name {name!r}")
    manifest = _read_manifest(name)
    if manifest is None:
        raise HTTPException(status_code=404, detail=f"backup {name!r} not found")
    args = ["exec", settings.CONTAINER_NAMES["api"], "python", "-m",
            "rag.backup", "restore", "--manifest",
            f"{API_BACKUPS_DIR}/{name}/{backup.MANIFEST_NAME}"]
    ok, out = dockerctl.docker(args)
    if not ok:
        raise HTTPException(
            status_code=502,
            detail=f"backup restore failed: {out or 'docker command failed'}")
    result = {"name": name, "restored": True}
    result.update(_manifest_summary(manifest))
    return result
