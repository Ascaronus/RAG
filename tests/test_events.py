"""Event journal primitives: append/read/prune, heartbeat, previews (TB-55)."""
import os
import time

import rag.events as ev


def test_append_and_read_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path)
    ok = ev.append_event("api", {"type": "search", "request_id": "r1", "ok": True})
    assert ok
    events = ev.read_events("api")
    assert len(events) == 1
    assert events[0]["type"] == "search"
    assert events[0]["ts"].endswith("Z")  # UTC ISO-8601 stamp


def test_unknown_stream_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path)
    try:
        ev.read_events("bogus")
        assert False, "expected ValueError"
    except ValueError:
        pass


def test_read_missing_dir_is_empty(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path / "nope")
    assert ev.read_events("api") == []


def test_since_filter(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path)
    ev.append_event("api", {"type": "search", "ts": "2026-12-09T09:00:00Z"})
    ev.append_event("api", {"type": "search", "ts": "2026-12-09T11:00:00Z"})
    got = ev.read_events("api", since_iso="2026-12-09T10:00:00Z")
    assert [e["ts"] for e in got] == ["2026-12-09T11:00:00Z"]


def test_torn_line_is_skipped(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path)
    ev.append_event("api", {"type": "search", "ok": True})
    day_file = next(tmp_path.glob("api-*.jsonl"))
    with day_file.open("a", encoding="utf-8") as f:
        f.write('{"type": "search", "ok": tru')  # crash mid-write
    got = ev.read_events("api")
    assert len(got) == 1  # the torn line is ignored, the good one is read


def test_preview_scrubs_and_truncates():
    long_q = "x" * 500
    p = ev.preview(long_q)
    assert len(p) == ev.PREVIEW_CHARS
    p2 = ev.preview("password = hunter2example123 and more text")
    assert "hunter2example123" not in p2
    assert "[REDACTED]" in p2


def test_append_never_raises_on_bad_dir(tmp_path, monkeypatch):
    # a path that cannot be a directory forces an OSError; the service must survive
    blocker = tmp_path / "blocker"
    blocker.write_text("file", encoding="utf-8")
    monkeypatch.setattr(ev, "EVENTS_DIR", blocker / "events")
    assert ev.append_event("api", {"type": "search"}) is False


def test_prune_old(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path)
    monkeypatch.setattr(ev, "RETENTION_DAYS", 7)
    old = tmp_path / "api-20200101.jsonl"
    old.write_text("{}\n", encoding="utf-8")
    past = time.time() - 30 * 86400
    os.utime(old, (past, past))
    fresh = tmp_path / "api-29990101.jsonl"
    fresh.write_text("{}\n", encoding="utf-8")
    ev.prune_old()
    assert not old.exists()
    assert fresh.exists()


def test_heartbeat_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path)
    assert ev.read_heartbeat() is None  # missing != zero
    ev.write_heartbeat({"cycle": 3, "phase": "sync"})
    hb = ev.read_heartbeat()
    assert hb["cycle"] == 3 and hb["phase"] == "sync" and hb["ts"].endswith("Z")


def test_run_context():
    rid = ev.new_run_id()
    assert rid.startswith("run-")
    ev.set_run(rid)
    assert ev.current_run() == rid
