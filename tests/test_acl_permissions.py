"""ACL file permission check (``deps._journal_acl_file_permissions``).

The ACL file carries key secrets in plain text: on POSIX a file readable by
group/other (mode & 0o077) is journalled as ONE ``acl_file_permissions``
event per store load — the startup hook in ``rag.api.main`` and every
successful hot-reload rebuild in ``deps.get_acl_store``. Windows skips the
check (no POSIX mode to inspect); a stat failure is silent; the event
carries the path and the mode only, never a secret value.

The unit tests fake ``os.name``/``os.stat`` so the POSIX contract is
verified on every platform; the real-filesystem tests run on POSIX only.
"""
import json
import os
from types import SimpleNamespace

import pytest

import rag.events as ev
from rag.api import deps, main, settings

KEY_A = "perm-key-alpha-0123456789"


@pytest.fixture
def journal(tmp_path, monkeypatch):
    """The journal into tmp_path; no event noise from a real EVENTS_DIR."""
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path / "events")
    return tmp_path


def _events():
    return [e for e in ev.read_events("api")
            if e.get("type") == "acl_file_permissions"]


def _fake_stat(monkeypatch, path, mode):
    """Pretend ``path`` carries the given mode; every other stat passes through."""
    real = os.stat

    def fake(p, *a, **kw):
        if str(p) == str(path):
            return SimpleNamespace(st_mode=mode, st_mtime=1.0)
        return real(p, *a, **kw)

    monkeypatch.setattr(os, "stat", fake)


# ---------------- unit: the POSIX contract on any platform -------------------------

def test_posix_group_readable_journals_one_event(journal, tmp_path, monkeypatch):
    path = tmp_path / "acl.json"
    path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(os, "name", "posix")
    _fake_stat(monkeypatch, path, 0o100644)
    deps._journal_acl_file_permissions(str(path))
    recorded = _events()
    assert len(recorded) == 1
    event = recorded[0]
    assert event["component"] == "api"
    assert event["operation"] == "acl_load"
    assert event["source"] is None
    assert event["request_id"] is None
    # the path and the mode only
    assert str(path) in event["message"]
    assert "0o644" in event["message"]


def test_posix_owner_only_is_silent(journal, tmp_path, monkeypatch):
    path = tmp_path / "acl.json"
    path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(os, "name", "posix")
    _fake_stat(monkeypatch, path, 0o100600)
    deps._journal_acl_file_permissions(str(path))
    assert _events() == []


def test_windows_skips_the_check(journal, tmp_path, monkeypatch):
    # no POSIX mode to inspect: even a 0644 file journals nothing
    path = tmp_path / "acl.json"
    path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(os, "name", "nt")
    _fake_stat(monkeypatch, path, 0o100644)
    deps._journal_acl_file_permissions(str(path))
    assert _events() == []


def test_stat_failure_is_silent(journal, tmp_path, monkeypatch):
    path = tmp_path / "gone.json"
    monkeypatch.setattr(os, "name", "posix")
    real = os.stat

    def fake(p, *a, **kw):
        if str(p) == str(path):
            raise OSError("no such file")
        return real(p, *a, **kw)

    monkeypatch.setattr(os, "stat", fake)
    deps._journal_acl_file_permissions(str(path))  # must not raise
    assert _events() == []


def test_empty_path_is_silent(journal, monkeypatch):
    monkeypatch.setattr(os, "name", "posix")
    deps._journal_acl_file_permissions("")
    assert _events() == []


# ---------------- unit: the startup hook wiring ---------------------------------------

def test_startup_hook_journals_for_a_group_readable_file(journal, tmp_path,
                                                          monkeypatch):
    path = tmp_path / "acl.json"
    path.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(settings, "ACL_FILE", str(path))
    monkeypatch.setattr(os, "name", "posix")
    _fake_stat(monkeypatch, path, 0o100640)
    main._check_acl_file_permissions()
    recorded = _events()
    assert len(recorded) == 1
    assert "0o640" in recorded[0]["message"]


def test_startup_hook_is_silent_without_acl_file(journal, monkeypatch):
    monkeypatch.setattr(settings, "ACL_FILE", "")
    monkeypatch.setattr(os, "name", "posix")
    main._check_acl_file_permissions()
    assert _events() == []


# ---------------- integration: the hot-reload path on a real file ---------------------

@pytest.mark.skipif(os.name != "posix", reason="POSIX mode check only")
def test_hot_reload_rebuild_journals_once_per_load(journal, tmp_path,
                                                    monkeypatch):
    path = tmp_path / "acl.json"
    path.write_text(json.dumps({"version": 1, "keys": [
        {"name": "alpha", "key": KEY_A, "kb": ["team-a"]},
    ]}), encoding="utf-8")
    os.chmod(path, 0o644)  # group/other readable: the misconfiguration
    monkeypatch.setenv("RAG_ACL_FILE", str(path))
    monkeypatch.setattr(deps, "ACL_RELOAD_TTL", -1.0)  # stat on every call
    deps._acl_cache.update({"store": None, "mtime": None, "at": 0.0})
    try:
        # first call: the import-time store had no file path -> rebuild now
        store = deps.get_acl_store()
        assert store.authenticate(KEY_A) is not None
        assert len(_events()) == 1  # one event for this load
        # a second load of the SAME state (mtime unchanged): no new event
        deps.get_acl_store()
        assert len(_events()) == 1
        # the file changes (still group-readable): one event per new load
        st = os.stat(path)
        os.utime(path, (st.st_atime + 10, st.st_mtime + 10))
        deps.get_acl_store()
        assert len(_events()) == 2
        # tightened to owner-only: further loads journal nothing more
        os.chmod(path, 0o600)
        st = os.stat(path)
        os.utime(path, (st.st_atime + 10, st.st_mtime + 10))
        deps.get_acl_store()
        assert len(_events()) == 2
        # the event never carries the secret
        assert KEY_A not in _events()[0]["message"]
    finally:
        deps._acl_cache.update({"store": None, "mtime": None, "at": 0.0})
        monkeypatch.delenv("RAG_ACL_FILE", raising=False)