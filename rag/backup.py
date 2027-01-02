"""Per-tenant backup and restore with checksum verification (epic TB-64, item 7).

A bundle is one directory: a Qdrant snapshot file per DENSE collection plus an
optional set of side files (the ACL store, the link graph, the indexer state,
the lessons store), all listed in ``manifest.json`` with their sha256 and size. The snapshot side
is the tenant plan when ``RAG_TENANT_ISOLATION`` is on (every planned
``tenant_<kb>`` collection; the sparse mirrors are not snapshotted here -- the
indexer rebuilds them via lex-reconcile/backfill) and the single shared
``config.COLLECTION`` when it is off.

Restore is fail-fast and complete BEFORE any mutation: every bundle file is
checked for existence, size and sha256 first, so a corrupt bundle never leaves
a half-restored state. Snapshots are recovered through the Qdrant snapshot
upload endpoint (an existing collection is deleted first, with a stdout
warning); side files are copied atomically (tmp + replace, the
``rag.acl.save_acl_file`` convention) and re-verified after the copy.

Security: the ACL file (and every other bundled file) is copied as raw bytes
and checksummed; its content is never parsed, printed or logged. stdout, the
manifest and error messages carry file names, collection names and paths only
-- never key values.

Usage:
    python -m rag.backup snapshot --out <dir> [--include-acl] [--include-graph]
                                  [--include-state]
    python -m rag.backup restore --manifest <dir>/manifest.json [--qdrant-url URL]
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

from rag import config
from rag.qdrant import Qdrant, QdrantError

MANIFEST_VERSION = 1
MANIFEST_NAME = "manifest.json"

# bundle item kinds: one Qdrant snapshot per dense collection plus the four
# optional side files
KIND_SNAPSHOT = "snapshot"
KIND_ACL = "acl"
KIND_GRAPH = "graph"
KIND_STATE = "state"
KIND_LESSONS = "lessons"
_SIDEBAR_KINDS = (KIND_ACL, KIND_GRAPH, KIND_STATE, KIND_LESSONS)

# The lessons store default path — keep in sync with rag.api.settings.LESSONS_FILE
LESSONS_DEFAULT_PATH = "/lessons/lessons.json"

_CHUNK = 1024 * 1024


class BackupError(RuntimeError):
    """A backup/restore failure.

    The message carries file names, collection names and paths only -- never
    file contents, never secrets.
    """


# ---------------- helpers ------------------------------------------------------


def utc_stamp() -> str:
    """Compact UTC timestamp for file names: ``20261212T170000Z``."""
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def utc_now() -> str:
    """UTC ISO stamp for the manifest ``created`` field."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path) -> str:
    """The sha256 hex of a file's content (streamed, no size limit)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(_CHUNK)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def target_collections() -> list[str]:
    """The dense collections a bundle covers.

    Tenant isolation on (read live from ``rag.config``): every planned tenant
    dense collection (``tenant.planned_kbs()`` -> ``tenant.tenant_collection``).
    Off: the single shared ``config.COLLECTION``. Sparse mirrors are never part
    of a bundle -- the indexer rebuilds them (lex-reconcile/backfill).
    """
    if config.TENANT_ISOLATION:
        from rag import tenant
        return [tenant.tenant_collection(kb) for kb in tenant.planned_kbs()]
    return [config.COLLECTION]


# ---------------- side file locations (same env-driven paths the services use)


def acl_source_path() -> Path | None:
    """The ACL store file (``RAG_ACL_FILE``); None when the feature is off."""
    raw = os.environ.get("RAG_ACL_FILE", "").strip()
    return Path(raw) if raw else None


def graph_source_path() -> Path:
    """The link graph file (``graph.json`` on the repos volume)."""
    from rag.indexer import graph_store
    return graph_store.graph_path()


def state_source_path() -> Path:
    """The indexer state file (``state.json``, or the per-worker file in
    distributed mode)."""
    from rag.indexer import state
    return state.state_path()


def lessons_source_path() -> Path:
    """The lessons store file (``RAG_LESSONS_FILE`` on the rag-lessons volume;
    the api default). Unlike the ACL store there is always a path: with the
    feature off the file simply does not exist (RAG-75)."""
    raw = os.environ.get("RAG_LESSONS_FILE", "").strip()
    return Path(raw) if raw else Path(LESSONS_DEFAULT_PATH)


def restore_target_path(kind: str) -> Path:
    """Where a restored side file goes: the same env-driven location the
    services read it from."""
    if kind == KIND_ACL:
        path = acl_source_path()
        if path is None:
            raise BackupError("acl: RAG_ACL_FILE is not set; cannot restore the ACL store")
        return path
    if kind == KIND_GRAPH:
        return graph_source_path()
    if kind == KIND_STATE:
        return state_source_path()
    if kind == KIND_LESSONS:
        return lessons_source_path()
    raise BackupError(f"unknown bundle item kind: {kind!r}")


def _side_file_specs(include_acl: bool, include_graph: bool,
                     include_state: bool, include_lessons: bool
                     ) -> list[tuple[str, bool, object]]:
    """``(kind, enabled, path resolver)`` triples in the manifest order."""
    return [
        (KIND_ACL, include_acl, acl_source_path),
        (KIND_GRAPH, include_graph, graph_source_path),
        (KIND_STATE, include_state, state_source_path),
        (KIND_LESSONS, include_lessons, lessons_source_path),
    ]


# ---------------- bundle creation ----------------------------------------------


def _write_manifest(out: Path, manifest: dict) -> None:
    """Write the manifest atomically (tmp + replace, the save_acl_file pattern).

    The manifest carries names, paths, sizes and checksums only -- never
    secrets, so a plain JSON dump is safe here.
    """
    path = out / MANIFEST_NAME
    tmp = Path(str(path) + ".tmp")
    text = json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def create_snapshot_bundle(out_dir, *, include_acl: bool = False,
                           include_graph: bool = False, include_state: bool = False,
                           include_lessons: bool = False,
                           client=None, log=print) -> dict:
    """Take the bundle into ``out_dir`` and write its manifest; returns the dict.

    ``client``: the Qdrant client seam (anything with ``create_snapshot`` and
    ``download_snapshot``); None builds the shared client from ``rag.config``.
    ``log``: the report sink (defaults to print). Bundled side files are copied
    as raw bytes; their content is never parsed or logged.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if client is None:
        client = Qdrant(config.QDRANT_URL, config.QDRANT_API_KEY)
    collections = target_collections()
    log(f"[backup] target collections: {', '.join(collections)}")
    stamp = utc_stamp()
    items: list[dict] = []
    for coll in collections:
        desc = client.create_snapshot(coll)
        snap_name = desc.get("name") if isinstance(desc, dict) else None
        if not snap_name:
            raise BackupError(f"qdrant returned no snapshot name for collection {coll}")
        file_name = f"{coll}-{stamp}.snapshot"
        dest = out / file_name
        client.download_snapshot(coll, snap_name, dest)
        # Download integrity: cross-check the fields the server description
        # carries (size always, checksum when present); the manifest sha256 is
        # computed from the file itself below.
        size = dest.stat().st_size
        expected_size = desc.get("size")
        if isinstance(expected_size, int) and expected_size != size:
            dest.unlink(missing_ok=True)
            raise BackupError(f"snapshot download size mismatch for collection {coll}")
        expected_sum = desc.get("checksum")
        if isinstance(expected_sum, str) and expected_sum:
            if sha256_file(dest) != expected_sum.lower():
                dest.unlink(missing_ok=True)
                raise BackupError(f"snapshot download checksum mismatch for collection {coll}")
        items.append({
            "kind": KIND_SNAPSHOT,
            "name": snap_name,
            "collection": coll,
            "file": file_name,
            "sha256": sha256_file(dest),
            "size": size,
        })
        log(f"[backup] {coll}: {file_name} ({size} bytes)")
    for kind, enabled, resolve in _side_file_specs(include_acl, include_graph,
                                                   include_state, include_lessons):
        if not enabled:
            continue
        src = resolve()
        if src is None:
            raise BackupError(f"{kind}: the source location is not configured")
        src = Path(src)
        if not src.is_file():
            if kind == KIND_LESSONS:
                # The panel asks for lessons on every snapshot (RAG-75); a
                # deployment without the feature simply has no store file --
                # a legitimate state, not a misconfiguration (unlike the ACL
                # store, where an explicit opt-in with a missing file errors).
                log(f"[backup] {kind}: no store file at {src}, skipping")
                continue
            raise BackupError(f"{kind}: source file not found: {src}")
        dest = out / src.name
        shutil.copy2(src, dest)  # raw bytes only; the content is never parsed
        size = dest.stat().st_size
        items.append({
            "kind": kind,
            "name": src.name,
            "file": src.name,
            "sha256": sha256_file(dest),
            "size": size,
        })
        log(f"[backup] {kind}: {src.name} ({size} bytes)")
    manifest = {"version": MANIFEST_VERSION, "created": utc_now(), "items": items}
    _write_manifest(out, manifest)
    log(f"[backup] done: {len(items)} item(s), manifest {MANIFEST_NAME}")
    return manifest


# ---------------- bundle restore ------------------------------------------------


def _validate_item(item: dict, bundle_dir: Path) -> None:
    """One bundle item: the file must exist with the manifest size and sha256.

    Runs for EVERY item before any mutation (fail-fast); the error message
    carries the file name only.
    """
    if not isinstance(item, dict):
        raise BackupError("manifest item is not an object")
    kind = item.get("kind")
    file_name = item.get("file")
    if kind not in (KIND_SNAPSHOT,) + _SIDEBAR_KINDS:
        raise BackupError(f"manifest item has unknown kind: {kind!r}")
    if not isinstance(file_name, str) or not file_name:
        raise BackupError(f"manifest item {kind!r} has no file name")
    path = bundle_dir / file_name
    if not path.is_file():
        raise BackupError(f"bundle file missing: {file_name}")
    size = path.stat().st_size
    expected_size = item.get("size")
    if not isinstance(expected_size, int) or size != expected_size:
        raise BackupError(
            f"bundle file size mismatch: {file_name} "
            f"(expected {expected_size}, got {size})")
    if sha256_file(path) != item.get("sha256"):
        raise BackupError(f"bundle file checksum mismatch: {file_name}")
    if kind == KIND_SNAPSHOT and not item.get("collection"):
        raise BackupError(f"snapshot item for {file_name} has no collection")


def _restore_side_file(src: Path, dest: Path, expected_sha256: str) -> None:
    """Copy a side file into place atomically and verify the checksum twice.

    The copy goes to ``dest + ".tmp"`` in the same directory and is verified
    before ``os.replace`` puts it in place (the ``rag.acl.save_acl_file``
    convention); the sha256 is checked again after the replace. The file
    content is never read beyond the checksum.
    """
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(dest) + ".tmp")
    shutil.copy2(src, tmp)
    if sha256_file(tmp) != expected_sha256:
        tmp.unlink(missing_ok=True)
        raise BackupError(f"copy verification failed for {dest.name}")
    os.replace(tmp, dest)
    if sha256_file(dest) != expected_sha256:
        raise BackupError(f"post-replace verification failed for {dest.name}")


def _restore_snapshot(item: dict, bundle_dir: Path, client, log) -> None:
    """Recover one collection from its bundle snapshot.

    The collection is re-created from scratch: an existing one is deleted
    first (a restore operation, warned about on stdout), then the file goes
    through the Qdrant snapshot-upload endpoint, which stores it and recovers
    the collection from it in one synchronous call (the manifest sha256 is
    passed as the server-side checksum).
    """
    coll = item["collection"]
    src = bundle_dir / item["file"]
    if client.collection_exists(coll):
        log(f"[restore] WARNING: collection {coll} exists and will be DELETED "
            "before recovery")
        client.delete_collection(coll)
    client.upload_snapshot(coll, src, checksum=item.get("sha256", ""))
    log(f"[restore] {coll}: recovered from {item['file']}")


def restore_bundle(manifest_path, *, client=None, log=print) -> dict:
    """Validate every bundle file, then restore it; returns the report dict.

    Validation is fail-fast and complete BEFORE any mutation: every item's
    file is checked for existence, size and sha256 first, so a corrupt bundle
    never leaves a half-restored state. Snapshots are recovered through the
    Qdrant client; side files are copied atomically and re-verified. The
    report carries names, collections and paths only -- never secrets.
    """
    manifest_path = Path(manifest_path)
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise BackupError(f"cannot read manifest {manifest_path}: {e}") from None
    if not isinstance(manifest, dict) or manifest.get("version") != MANIFEST_VERSION:
        raise BackupError(f"unsupported manifest version: {manifest.get('version')!r}")
    items = manifest.get("items")
    if not isinstance(items, list) or not items:
        raise BackupError("manifest has no items")
    bundle_dir = manifest_path.parent
    # phase 1: validate ALL files before any mutation (fail-fast)
    for item in items:
        _validate_item(item, bundle_dir)
    log(f"[restore] manifest ok: {len(items)} item(s), "
        f"created {manifest.get('created', '?')}")
    if client is None:
        client = Qdrant(config.QDRANT_URL, config.QDRANT_API_KEY)
    # phase 2: restore
    report: dict = {"snapshots": [], "files": []}
    for item in items:
        kind = item["kind"]
        if kind == KIND_SNAPSHOT:
            _restore_snapshot(item, bundle_dir, client, log)
            report["snapshots"].append(item["collection"])
        elif kind in _SIDEBAR_KINDS:
            dest = restore_target_path(kind)
            _restore_side_file(bundle_dir / item["file"], dest, item["sha256"])
            report["files"].append({"kind": kind, "path": str(dest)})
            log(f"[restore] {kind}: restored to {dest} (sha256 verified)")
        else:
            raise BackupError(f"unknown bundle item kind: {kind!r}")
    log(f"[restore] done: {len(report['snapshots'])} collection(s), "
        f"{len(report['files'])} file(s)")
    return report


# ---------------- CLI ------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m rag.backup",
        description="Per-tenant backup and restore with checksum verification.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_snap = sub.add_parser("snapshot", help="take a snapshot bundle")
    p_snap.add_argument("--out", required=True, help="bundle output directory")
    p_snap.add_argument("--include-acl", action="store_true",
                        help="include the ACL store file (RAG_ACL_FILE)")
    p_snap.add_argument("--include-graph", action="store_true",
                        help="include the link graph (graph.json)")
    p_snap.add_argument("--include-state", action="store_true",
                        help="include the indexer state (state.json)")
    p_snap.add_argument("--include-lessons", action="store_true",
                        help="include the lessons store (RAG_LESSONS_FILE); "
                             "skipped with a log line when the file is absent")

    p_rest = sub.add_parser("restore", help="restore a bundle")
    p_rest.add_argument("--manifest", required=True,
                        help="path to the bundle manifest.json")
    p_rest.add_argument("--qdrant-url", default="",
                        help="Qdrant URL (default: the rag.config QDRANT_URL)")

    args = parser.parse_args(argv)
    try:
        if args.command == "snapshot":
            create_snapshot_bundle(
                args.out,
                include_acl=args.include_acl,
                include_graph=args.include_graph,
                include_state=args.include_state,
                include_lessons=args.include_lessons,
            )
        else:
            client = None
            if args.qdrant_url:
                client = Qdrant(args.qdrant_url, config.QDRANT_API_KEY)
            restore_bundle(args.manifest, client=client)
    except (BackupError, QdrantError, OSError) as e:
        # Connection problems (OSError/URLError) and Qdrant answers land here:
        # the message carries names and paths only, never secrets.
        print(f"[backup] error: {e}", file=sys.stderr, flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())