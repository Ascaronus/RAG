"""Per-tenant backup and restore (epic TB-64, item 7): tests for rag.backup.

All against a fake Qdrant client (the test_tenant* convention: a fake records
every call and the feature flag is patched on ``rag.config``), no live Qdrant
and no network. Covered:

- the bundle manifest: one item per target dense collection with a valid
  sha256/size; the tenant plan vs the single shared collection;
- the fail-fast restore validation: a corrupt, truncated or missing bundle
  file stops the restore BEFORE any mutation (no delete, no upload);
- the ACL side file: copied with the same checksum, atomically restored, and
  its secret content never reaches stdout or the manifest (masking);
- the lessons side file (RAG-75): copied with checksum, skipped gracefully
  when the store file is absent (feature off), restored to the env-driven
  target (RAG_LESSONS_FILE, default path as a module constant);
- the CLI wiring: the flags reach the bundle functions, --qdrant-url reaches
  the client, and a connection failure exits 1 with a readable message.
"""
import hashlib
import json
import os
import urllib.error

import pytest

from rag import backup, config

SECRET = "super-secret-acl-key-0123456789"


class FakeQdrant:
    """``rag.qdrant.Qdrant`` stand-in: records calls, serves canned snapshots.

    ``existing`` lists the collections that exist; a snapshot creation for an
    unknown collection raises the Qdrant 404 shape (a ``RuntimeError``, the
    ``QdrantError`` base).
    """

    def __init__(self, existing=()):
        self.existing = list(existing)
        self.calls: list[tuple] = []
        self.snapshots: dict[str, bytes] = {}
        self.deleted: list[str] = []
        self.uploaded: list[tuple[str, bytes, str]] = []  # (collection, data, checksum)

    def create_snapshot(self, collection):
        self.calls.append(("create_snapshot", collection))
        if collection not in self.existing:
            raise RuntimeError(
                f"POST /collections/{collection}/snapshots: HTTP 404: not found")
        data = b"fake-snapshot-bytes:" + collection.encode()
        self.snapshots[collection] = data
        return {"name": f"{collection}-20261212T000000Z.snapshot", "size": len(data)}

    def download_snapshot(self, collection, snapshot_name, dest_path):
        self.calls.append(("download_snapshot", collection, snapshot_name))
        data = self.snapshots[collection]
        with open(dest_path, "wb") as f:
            f.write(data)
        return len(data)

    def collection_exists(self, collection):
        self.calls.append(("collection_exists", collection))
        return collection in self.existing

    def delete_collection(self, collection):
        self.calls.append(("delete_collection", collection))
        self.deleted.append(collection)
        if collection in self.existing:
            self.existing.remove(collection)
        return {"result": True}

    def upload_snapshot(self, collection, file_path, checksum=""):
        self.calls.append(("upload_snapshot", collection))
        with open(file_path, "rb") as f:
            data = f.read()
        if checksum and hashlib.sha256(data).hexdigest() != checksum:
            raise RuntimeError("snapshot checksum mismatch")
        self.uploaded.append((collection, data, checksum))
        return {"result": True}


@pytest.fixture
def isolation_off(monkeypatch):
    """The default mode: one shared collection."""
    monkeypatch.setattr(config, "TENANT_ISOLATION", False)
    monkeypatch.setattr(config, "COLLECTION", "code")


@pytest.fixture
def isolation_on(monkeypatch):
    """Tenant isolation: two named kbs plus the default -> three planned pairs."""
    monkeypatch.setattr(config, "TENANT_ISOLATION", True)
    monkeypatch.setattr(config, "KB_MAP", [
        ("git", "org/repo", "team-a"),
        ("youtrack", None, "team-tickets"),
    ])
    monkeypatch.setattr(config, "KB_DEFAULT", "default")


def _silent(*_args):
    return None


# ---------------- bundle creation ------------------------------------------------


def test_snapshot_bundle_single_collection(isolation_off, tmp_path):
    out = tmp_path / "bundle"
    client = FakeQdrant(existing=["code"])
    manifest = backup.create_snapshot_bundle(out, client=client, log=_silent)
    assert manifest["version"] == 1
    assert manifest["created"].endswith("Z")
    assert len(manifest["items"]) == 1
    item = manifest["items"][0]
    assert item["kind"] == "snapshot"
    assert item["collection"] == "code"
    assert item["file"].startswith("code-") and item["file"].endswith(".snapshot")
    path = out / item["file"]
    assert path.is_file()
    assert item["size"] == path.stat().st_size
    assert item["sha256"] == backup.sha256_file(path)
    # the manifest on disk matches the returned dict
    on_disk = json.loads((out / backup.MANIFEST_NAME).read_text(encoding="utf-8"))
    assert on_disk == manifest


def test_snapshot_bundle_tenant_plan_is_dense_only(isolation_on, tmp_path):
    out = tmp_path / "bundle"
    client = FakeQdrant(existing=["tenant_default", "tenant_team-a",
                                  "tenant_team-tickets"])
    manifest = backup.create_snapshot_bundle(out, client=client, log=_silent)
    collections = [item["collection"] for item in manifest["items"]]
    # every planned kb gets its dense collection, in the planned order
    assert collections == ["tenant_default", "tenant_team-a", "tenant_team-tickets"]
    # sparse mirrors are never part of the bundle (the indexer rebuilds them)
    assert all(not name.endswith("_lex") for name in collections)


def test_snapshot_bundle_unknown_collection_fails(isolation_off, tmp_path):
    out = tmp_path / "bundle"
    client = FakeQdrant(existing=[])  # "code" does not exist -> 404 shape
    with pytest.raises(RuntimeError, match="404"):
        backup.create_snapshot_bundle(out, client=client, log=_silent)


# ---------------- restore: validation is fail-fast and complete ------------------


def test_restore_validates_and_restores_every_item(isolation_off, tmp_path):
    out = tmp_path / "bundle"
    snap_client = FakeQdrant(existing=["code"])
    backup.create_snapshot_bundle(out, client=snap_client, log=_silent)
    item = json.loads((out / backup.MANIFEST_NAME).read_text())["items"][0]
    target = FakeQdrant(existing=[])  # a fresh target: nothing exists there
    report = backup.restore_bundle(out / backup.MANIFEST_NAME, client=target,
                                   log=_silent)
    assert report["snapshots"] == ["code"]
    assert [c for c, _data, _sum in target.uploaded] == ["code"]
    # the uploaded bytes are the bundle file and the checksum reached the
    # server side too
    _coll, data, checksum = target.uploaded[0]
    assert data == (out / item["file"]).read_bytes()
    assert checksum == item["sha256"] == backup.sha256_file(out / item["file"])
    # nothing existed on the target: no deletion happened
    assert target.deleted == []


def test_restore_recreates_existing_collection(isolation_off, tmp_path, capsys):
    out = tmp_path / "bundle"
    snap_client = FakeQdrant(existing=["code"])
    backup.create_snapshot_bundle(out, client=snap_client, log=_silent)
    target = FakeQdrant(existing=["code"])  # the collection exists on the target
    backup.restore_bundle(out / backup.MANIFEST_NAME, client=target, log=print)
    assert target.deleted == ["code"]
    assert [c for c, _data, _sum in target.uploaded] == ["code"]
    stdout = capsys.readouterr().out
    assert "WARNING" in stdout and "code" in stdout


def test_restore_checksum_mismatch_stops_before_any_mutation(isolation_off, tmp_path):
    out = tmp_path / "bundle"
    snap_client = FakeQdrant(existing=["code"])
    manifest = backup.create_snapshot_bundle(out, client=snap_client, log=_silent)
    # corrupt the snapshot file after the bundle was taken: same size, different
    # content -> the checksum check is the one that must fire
    snap_path = out / manifest["items"][0]["file"]
    original = snap_path.read_bytes()
    snap_path.write_bytes(original.replace(b"fake", b"FAKE"))
    assert snap_path.stat().st_size == len(original)  # the size check would pass
    target = FakeQdrant(existing=["code"])
    with pytest.raises(backup.BackupError, match="checksum mismatch"):
        backup.restore_bundle(out / backup.MANIFEST_NAME, client=target, log=_silent)
    assert target.uploaded == []
    assert target.deleted == []


def test_restore_size_mismatch_stops_before_any_mutation(isolation_off, tmp_path):
    out = tmp_path / "bundle"
    snap_client = FakeQdrant(existing=["code"])
    manifest = backup.create_snapshot_bundle(out, client=snap_client, log=_silent)
    (out / manifest["items"][0]["file"]).write_bytes(b"short")
    target = FakeQdrant(existing=["code"])
    with pytest.raises(backup.BackupError, match="size mismatch"):
        backup.restore_bundle(out / backup.MANIFEST_NAME, client=target, log=_silent)
    assert target.uploaded == []
    assert target.deleted == []


def test_restore_missing_file_stops_before_any_mutation(isolation_off, tmp_path):
    out = tmp_path / "bundle"
    snap_client = FakeQdrant(existing=["code"])
    manifest = backup.create_snapshot_bundle(out, client=snap_client, log=_silent)
    (out / manifest["items"][0]["file"]).unlink()
    target = FakeQdrant(existing=["code"])
    with pytest.raises(backup.BackupError, match="missing"):
        backup.restore_bundle(out / backup.MANIFEST_NAME, client=target, log=_silent)
    assert target.uploaded == []
    assert target.deleted == []


def test_restore_validates_all_items_before_restoring_any(isolation_off, tmp_path,
                                                          monkeypatch):
    # a bundle with a snapshot AND an acl file; the acl file (validated last)
    # is corrupt -> the snapshot must NOT be restored either
    acl_file = tmp_path / "acl.json"
    acl_file.write_text(json.dumps({"version": 1, "keys": []}), encoding="utf-8")
    monkeypatch.setenv("RAG_ACL_FILE", str(acl_file))
    out = tmp_path / "bundle"
    snap_client = FakeQdrant(existing=["code"])
    backup.create_snapshot_bundle(out, include_acl=True, client=snap_client,
                                  log=_silent)
    acl_path = out / "acl.json"
    # corrupt the acl copy: same size, different content -> the checksum check
    # (not the size check) is the one that must fire
    original = acl_path.read_bytes()
    acl_path.write_bytes(b"X" * len(original))
    target = FakeQdrant(existing=["code"])
    with pytest.raises(backup.BackupError, match="checksum mismatch"):
        backup.restore_bundle(out / backup.MANIFEST_NAME, client=target, log=_silent)
    # validation ran over every item first: no restore mutation happened at all
    assert target.uploaded == []
    assert target.deleted == []


def test_restore_rejects_bad_manifest(tmp_path):
    bad = tmp_path / "manifest.json"
    bad.write_text(json.dumps({"version": 99, "items": []}), encoding="utf-8")
    with pytest.raises(backup.BackupError, match="version"):
        backup.restore_bundle(bad, client=FakeQdrant(), log=_silent)


# ---------------- side files: acl, graph, state ----------------------------------


def test_include_acl_copies_with_the_same_checksum(isolation_off, tmp_path,
                                                   monkeypatch, capsys):
    acl_file = tmp_path / "acl.json"
    acl_file.write_text(json.dumps({
        "version": 1,
        "keys": [{"name": "team-a", "key": SECRET, "kb": ["team-a"]}],
    }), encoding="utf-8")
    monkeypatch.setenv("RAG_ACL_FILE", str(acl_file))
    out = tmp_path / "bundle"
    client = FakeQdrant(existing=["code"])
    manifest = backup.create_snapshot_bundle(out, include_acl=True,
                                             client=client, log=print)
    acl_item = next(i for i in manifest["items"] if i["kind"] == "acl")
    assert acl_item["file"] == "acl.json"
    assert acl_item["sha256"] == backup.sha256_file(out / "acl.json")
    # the bundled copy is byte-identical to the source
    assert (out / "acl.json").read_bytes() == acl_file.read_bytes()
    # masking: the secret is in neither stdout nor the manifest
    stdout = capsys.readouterr().out
    manifest_text = (out / backup.MANIFEST_NAME).read_text(encoding="utf-8")
    assert SECRET not in stdout
    assert SECRET not in manifest_text


def test_include_acl_without_env_fails(isolation_off, tmp_path, monkeypatch):
    monkeypatch.delenv("RAG_ACL_FILE", raising=False)
    out = tmp_path / "bundle"
    client = FakeQdrant(existing=["code"])
    with pytest.raises(backup.BackupError, match="acl"):
        backup.create_snapshot_bundle(out, include_acl=True, client=client,
                                      log=_silent)


def test_include_graph_missing_file_fails(isolation_off, tmp_path, monkeypatch):
    monkeypatch.setattr(backup, "graph_source_path",
                        lambda: tmp_path / "no-such" / "graph.json")
    out = tmp_path / "bundle"
    client = FakeQdrant(existing=["code"])
    with pytest.raises(backup.BackupError, match="graph"):
        backup.create_snapshot_bundle(out, include_graph=True, client=client,
                                      log=_silent)


def test_graph_and_state_round_trip(isolation_off, tmp_path, monkeypatch):
    repos = tmp_path / "repos"
    repos.mkdir()
    graph_text = '{"org/repo": {"commit": "abc", "files": {"a.py": ["b.py"]}}}'
    state_text = '{"org/repo": {"commit": "abc", "files": {}}}'
    (repos / "graph.json").write_text(graph_text, encoding="utf-8")
    (repos / "state.json").write_text(state_text, encoding="utf-8")
    monkeypatch.setattr(backup, "graph_source_path", lambda: repos / "graph.json")
    monkeypatch.setattr(backup, "state_source_path", lambda: repos / "state.json")
    out = tmp_path / "bundle"
    snap_client = FakeQdrant(existing=["code"])
    manifest = backup.create_snapshot_bundle(out, include_graph=True,
                                             include_state=True, client=snap_client,
                                             log=_silent)
    kinds = {i["kind"] for i in manifest["items"]}
    assert kinds == {"snapshot", "graph", "state"}
    # restore into a different (empty) location
    repos2 = tmp_path / "repos2"
    monkeypatch.setattr(backup, "graph_source_path", lambda: repos2 / "graph.json")
    monkeypatch.setattr(backup, "state_source_path", lambda: repos2 / "state.json")
    target = FakeQdrant(existing=[])
    report = backup.restore_bundle(out / backup.MANIFEST_NAME, client=target,
                                   log=_silent)
    assert (repos2 / "graph.json").read_text(encoding="utf-8") == graph_text
    assert (repos2 / "state.json").read_text(encoding="utf-8") == state_text
    assert {f["kind"] for f in report["files"]} == {"graph", "state"}


def test_restore_acl_is_atomic_and_secret_free(isolation_off, tmp_path, monkeypatch,
                                               capsys):
    src_acl = tmp_path / "acl.json"
    src_acl.write_text(json.dumps({
        "version": 1,
        "keys": [{"name": "reader", "key": SECRET}],
    }), encoding="utf-8")
    monkeypatch.setenv("RAG_ACL_FILE", str(src_acl))
    out = tmp_path / "bundle"
    snap_client = FakeQdrant(existing=["code"])
    backup.create_snapshot_bundle(out, include_acl=True, client=snap_client,
                                  log=_silent)
    # restore into a different target path (the env drives it)
    dest_dir = tmp_path / "restored"
    dest_acl = dest_dir / "acl.json"
    monkeypatch.setenv("RAG_ACL_FILE", str(dest_acl))
    target = FakeQdrant(existing=[])
    report = backup.restore_bundle(out / backup.MANIFEST_NAME, client=target, log=print)
    assert dest_acl.read_bytes() == src_acl.read_bytes()
    assert report["files"] == [{"kind": "acl", "path": str(dest_acl)}]
    # atomic write: the tmp file is gone (tmp + replace convention)
    assert not os.path.exists(str(dest_acl) + ".tmp")
    # masking: the secret never reaches stdout
    stdout = capsys.readouterr().out
    assert SECRET not in stdout


# ---------------- side files: lessons (RAG-75) ----------------------------------


def test_include_lessons_copies_with_the_same_checksum(isolation_off, tmp_path,
                                                       monkeypatch):
    lessons_file = tmp_path / "lessons.json"
    lessons_file.write_text(json.dumps({"version": 1, "records": []}),
                            encoding="utf-8")
    monkeypatch.setenv("RAG_LESSONS_FILE", str(lessons_file))
    out = tmp_path / "bundle"
    client = FakeQdrant(existing=["code"])
    manifest = backup.create_snapshot_bundle(out, include_lessons=True,
                                             client=client, log=_silent)
    item = next(i for i in manifest["items"] if i["kind"] == "lessons")
    assert item["file"] == "lessons.json"
    assert item["sha256"] == backup.sha256_file(out / "lessons.json")
    # the bundled copy is byte-identical to the source
    assert (out / "lessons.json").read_bytes() == lessons_file.read_bytes()


def test_include_lessons_missing_file_skips_gracefully(isolation_off, tmp_path,
                                                       monkeypatch, capsys):
    # feature off (no store file) is a legitimate state: the item is skipped
    # with a log line and the snapshot still succeeds (the panel always asks
    # for lessons — RAG-75)
    monkeypatch.setenv("RAG_LESSONS_FILE",
                       str(tmp_path / "no-such" / "lessons.json"))
    out = tmp_path / "bundle"
    client = FakeQdrant(existing=["code"])
    manifest = backup.create_snapshot_bundle(out, include_lessons=True,
                                             client=client, log=print)
    assert {i["kind"] for i in manifest["items"]} == {"snapshot"}
    assert "skipping" in capsys.readouterr().out


def test_lessons_round_trip(isolation_off, tmp_path, monkeypatch):
    # snapshot with lessons, restore into a DIFFERENT RAG_LESSONS_FILE target
    src = tmp_path / "lessons.json"
    text = json.dumps({"version": 1, "records": [{"id": "abc"}]})
    src.write_text(text, encoding="utf-8")
    monkeypatch.setenv("RAG_LESSONS_FILE", str(src))
    out = tmp_path / "bundle"
    snap_client = FakeQdrant(existing=["code"])
    backup.create_snapshot_bundle(out, include_lessons=True,
                                  client=snap_client, log=_silent)
    dest = tmp_path / "restored" / "lessons.json"
    monkeypatch.setenv("RAG_LESSONS_FILE", str(dest))
    target = FakeQdrant(existing=[])
    report = backup.restore_bundle(out / backup.MANIFEST_NAME, client=target,
                                   log=_silent)
    assert dest.read_text(encoding="utf-8") == text
    assert {"kind": "lessons", "path": str(dest)} in report["files"]
    # atomic write: the tmp file is gone (tmp + replace convention)
    assert not os.path.exists(str(dest) + ".tmp")


def test_lessons_default_path_when_env_absent(isolation_off, tmp_path,
                                              monkeypatch):
    # without RAG_LESSONS_FILE the module default drives both sides
    monkeypatch.delenv("RAG_LESSONS_FILE", raising=False)
    src_default = tmp_path / "lessons-src" / "lessons.json"
    src_default.parent.mkdir(parents=True)
    src_default.write_text('{"version": 1, "records": []}', encoding="utf-8")
    monkeypatch.setattr(backup, "LESSONS_DEFAULT_PATH", str(src_default))
    out = tmp_path / "bundle"
    snap_client = FakeQdrant(existing=["code"])
    manifest = backup.create_snapshot_bundle(out, include_lessons=True,
                                             client=snap_client, log=_silent)
    assert any(i["kind"] == "lessons" for i in manifest["items"])
    dest = tmp_path / "lessons-dst" / "lessons.json"
    dest.parent.mkdir(parents=True)
    monkeypatch.setattr(backup, "LESSONS_DEFAULT_PATH", str(dest))
    target = FakeQdrant(existing=[])
    backup.restore_bundle(out / backup.MANIFEST_NAME, client=target, log=_silent)
    assert dest.is_file()


# ---------------- CLI -------------------------------------------------------------


def test_cli_snapshot_wires_the_flags(isolation_off, tmp_path, monkeypatch):
    captured = {}

    def fake_bundle(out, **kwargs):
        captured.update(out=out, **kwargs)
        return {}

    monkeypatch.setattr(backup, "create_snapshot_bundle", fake_bundle)
    rc = backup.main(["snapshot", "--out", str(tmp_path / "b"),
                      "--include-acl", "--include-graph", "--include-state",
                      "--include-lessons"])
    assert rc == 0
    assert captured == {"out": str(tmp_path / "b"), "include_acl": True,
                        "include_graph": True, "include_state": True,
                        "include_lessons": True}


def test_cli_restore_passes_the_qdrant_url(isolation_off, tmp_path, monkeypatch):
    captured = {}

    def fake_restore(manifest_path, client=None, log=print):
        captured["manifest"] = str(manifest_path)
        captured["client"] = client
        return {}

    monkeypatch.setattr(backup, "restore_bundle", fake_restore)
    monkeypatch.setattr(backup, "Qdrant", lambda url, key="": ("client", url))
    manifest = tmp_path / "manifest.json"
    rc = backup.main(["restore", "--manifest", str(manifest),
                      "--qdrant-url", "http://qdrant:6333"])
    assert rc == 0
    assert captured["manifest"] == str(manifest)
    assert captured["client"] == ("client", "http://qdrant:6333")


def test_cli_connection_error_exits_1(isolation_off, tmp_path, monkeypatch, capsys):
    class UnreachableClient:
        def create_snapshot(self, collection):
            raise urllib.error.URLError("connection refused")

    monkeypatch.setattr(backup, "Qdrant", lambda url, key="": UnreachableClient())
    rc = backup.main(["snapshot", "--out", str(tmp_path / "b")])
    assert rc == 1
    err = capsys.readouterr().err
    assert "connection refused" in err