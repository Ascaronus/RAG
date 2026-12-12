"""Hot reload of the ACL store (TB-62 phase 3): ``deps.get_acl_store()``.

The panel edits ``acl.json`` on the shared volume; the api must pick the
change up without a restart. These tests drive ``get_acl_store`` directly and
through the real ``check_key`` path, with the module cache reset between
tests and ``ACL_RELOAD_TTL`` shrunk via monkeypatch -- no real sleeps:

- empty ``RAG_ACL_FILE``: the module-level ``ACL_STORE`` is returned as-is
  (the test monkeypatch seam stays alive);
- a changed file mtime: the store rebuilds and the new key authenticates;
- a broken file: ``AclError`` does not take the runtime down, the previous
  store keeps working and the failure is journaled best-effort;
- a deleted file: the previous store stays (stat failure, no rebuild).
"""
import json
import os
from types import SimpleNamespace

import pytest

import rag.events as ev
from rag import acl
from rag.api import auth as api_auth
from rag.api import deps

# realistic secret lengths (>= 16); the mask boundary is owned elsewhere
KEY_A = "reload-key-alpha-0123456789"
KEY_B = "reload-key-beta-9876543210"


def _write(path, entries):
    path.write_text(json.dumps({"version": 1, "keys": entries}),
                    encoding="utf-8")


def _bump_mtime(path):
    """Force a different mtime: filesystem granularity alone is not enough."""
    st = os.stat(path)
    os.utime(path, (st.st_atime + 10, st.st_mtime + 10))


def _request(key):
    """A minimal Request stand-in: check_key only reads the x-api-key header."""
    return SimpleNamespace(headers={"x-api-key": key})


@pytest.fixture
def reload_env(tmp_path, monkeypatch):
    """Isolated cache state and TTL: every call stats the file, no sleeps."""
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path / "events")
    # a negative TTL makes the freshness check always expire: the file is
    # stat'ed on every call without any real waiting
    monkeypatch.setattr(deps, "ACL_RELOAD_TTL", -1.0)
    deps._acl_cache.update({"store": None, "mtime": None, "at": 0.0})
    yield tmp_path
    deps._acl_cache.update({"store": None, "mtime": None, "at": 0.0})


# --- the monkeypatch seam: empty RAG_ACL_FILE returns ACL_STORE as-is ----------

def test_empty_acl_file_returns_module_store(reload_env, monkeypatch):
    monkeypatch.delenv("RAG_ACL_FILE", raising=False)
    sentinel = acl.AclStore(by_key={}, enabled=False, file_path="")
    monkeypatch.setattr(deps, "ACL_STORE", sentinel)
    # the attribute is read on every call: tests that patch ACL_STORE work
    assert deps.get_acl_store() is sentinel


def test_blank_acl_file_returns_module_store(reload_env, monkeypatch):
    monkeypatch.setenv("RAG_ACL_FILE", "   ")  # whitespace counts as unset
    sentinel = acl.AclStore(by_key={}, enabled=False, file_path="")
    monkeypatch.setattr(deps, "ACL_STORE", sentinel)
    assert deps.get_acl_store() is sentinel


# --- rebuild on mtime change ------------------------------------------------------

def test_store_rebuilt_when_new_key_written(reload_env, monkeypatch):
    path = reload_env / "acl.json"
    _write(path, [{"name": "alpha", "key": KEY_A, "kb": ["team-a"]}])
    monkeypatch.setenv("RAG_ACL_FILE", str(path))
    store = deps.get_acl_store()
    assert store.authenticate(KEY_A) is not None
    assert store.authenticate(KEY_B) is None
    # the panel writes a second key: the mtime change must rebuild the store
    _write(path, [
        {"name": "alpha", "key": KEY_A, "kb": ["team-a"]},
        {"name": "beta", "key": KEY_B, "kb": ["team-b"]},
    ])
    _bump_mtime(path)
    store = deps.get_acl_store()
    assert store.authenticate(KEY_B).name == "beta"
    # through the real auth path: check_key -> get_acl_store().authenticate
    principal = api_auth.check_key(_request(KEY_B))
    assert principal.name == "beta"
    assert principal.kb == ("team-b",)
    # the old key keeps working: the rebuild replaces, it does not reset
    assert deps.get_acl_store().authenticate(KEY_A).name == "alpha"


def test_store_rebuilt_when_key_removed(reload_env, monkeypatch):
    path = reload_env / "acl.json"
    _write(path, [
        {"name": "alpha", "key": KEY_A, "kb": ["team-a"]},
        {"name": "beta", "key": KEY_B, "kb": ["team-b"]},
    ])
    monkeypatch.setenv("RAG_ACL_FILE", str(path))
    assert deps.get_acl_store().authenticate(KEY_B) is not None
    # revocation through the panel: the entry disappears, mtime changes
    _write(path, [{"name": "alpha", "key": KEY_A, "kb": ["team-a"]}])
    _bump_mtime(path)
    store = deps.get_acl_store()
    assert store.authenticate(KEY_B) is None
    assert store.authenticate(KEY_A) is not None


def test_ttl_cache_defers_reload(reload_env, monkeypatch):
    """Within the TTL window the cached store is kept: no stat, no rebuild."""
    monkeypatch.setattr(deps, "ACL_RELOAD_TTL", 3600.0)
    path = reload_env / "acl.json"
    _write(path, [{"name": "alpha", "key": KEY_A, "kb": ["team-a"]}])
    monkeypatch.setenv("RAG_ACL_FILE", str(path))
    assert deps.get_acl_store().authenticate(KEY_A) is not None
    # the file changes inside the window: the old store is still served
    _write(path, [{"name": "beta", "key": KEY_B, "kb": ["team-b"]}])
    _bump_mtime(path)
    assert deps.get_acl_store().authenticate(KEY_A) is not None
    assert deps.get_acl_store().authenticate(KEY_B) is None
    # once the window expires (TTL shrunk to -1: stat on every call) it reloads
    monkeypatch.setattr(deps, "ACL_RELOAD_TTL", -1.0)
    assert deps.get_acl_store().authenticate(KEY_B).name == "beta"


# --- failures keep the previous store ------------------------------------------------

def test_broken_file_keeps_previous_store(reload_env, monkeypatch):
    path = reload_env / "acl.json"
    _write(path, [{"name": "alpha", "key": KEY_A, "kb": ["team-a"]}])
    monkeypatch.setenv("RAG_ACL_FILE", str(path))
    assert deps.get_acl_store().authenticate(KEY_A) is not None
    # a broken intermediate file must not take the running service down
    path.write_text("{not valid json", encoding="utf-8")
    _bump_mtime(path)
    store = deps.get_acl_store()  # must not raise
    assert store.authenticate(KEY_A) is not None
    # the failure is journaled best-effort, without any secret
    recorded = [e for e in ev.read_events("api")
                if e.get("type") == "acl_reload_error"]
    assert len(recorded) == 1
    assert KEY_A not in recorded[0]["message"]


def test_invalid_entry_keeps_previous_store(reload_env, monkeypatch):
    path = reload_env / "acl.json"
    _write(path, [{"name": "alpha", "key": KEY_A, "kb": ["team-a"]}])
    monkeypatch.setenv("RAG_ACL_FILE", str(path))
    assert deps.get_acl_store().authenticate(KEY_A) is not None
    # a structurally valid but semantically broken entry (duplicate name)
    _write(path, [
        {"name": "alpha", "key": KEY_A, "kb": ["team-a"]},
        {"name": "alpha", "key": KEY_B, "kb": ["team-b"]},
    ])
    _bump_mtime(path)
    store = deps.get_acl_store()  # must not raise
    assert store.authenticate(KEY_A) is not None
    assert store.authenticate(KEY_B) is None


def test_deleted_file_keeps_previous_store(reload_env, monkeypatch):
    path = reload_env / "acl.json"
    _write(path, [{"name": "alpha", "key": KEY_A, "kb": ["team-a"]}])
    monkeypatch.setenv("RAG_ACL_FILE", str(path))
    assert deps.get_acl_store().authenticate(KEY_A) is not None
    # the file vanishes: the stat fails, the previous store stays
    path.unlink()
    store = deps.get_acl_store()  # must not raise
    assert store.authenticate(KEY_A) is not None


def test_first_call_rebuilds_when_env_path_differs_from_import(reload_env,
                                                                monkeypatch):
    """RAG_ACL_FILE appearing after import: the first call rebuilds at once."""
    path = reload_env / "acl.json"
    _write(path, [{"name": "alpha", "key": KEY_A, "kb": ["team-a"]}])
    monkeypatch.setenv("RAG_ACL_FILE", str(path))
    # the import-time store was built without a file (file_path="")
    store = deps.get_acl_store()
    assert store.file_path == str(path)
    assert store.authenticate(KEY_A) is not None