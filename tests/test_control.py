"""Control plane primitives (TB-55): pause, triggers, rerank override, audit."""
import json

import pytest

from rag import control


@pytest.fixture(autouse=True)
def control_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(control, "CONTROL_DIR", tmp_path)
    return tmp_path


def test_pause_roundtrip():
    assert control.is_paused() is False
    data = control.set_paused(True, "admin")
    assert control.is_paused() is True
    assert data["requested_by"] == "admin"
    control.set_paused(False, "admin")
    assert control.is_paused() is False


def test_pause_writes_audit(control_dir):
    control.set_paused(True, "admin")
    records = control.read_audit()
    assert len(records) == 1
    assert records[0]["operation"] == "pause"
    assert records[0]["initiator"] == "admin"
    assert records[0]["params"] == {"paused": True}


def test_trigger_validation():
    with pytest.raises(ValueError):
        control.issue_trigger(scope="bogus", requested_by="a")
    with pytest.raises(ValueError):
        control.issue_trigger(scope="source", source=None, requested_by="a")


def test_trigger_issue_read_clear(control_dir):
    data = control.issue_trigger(scope="source", source="owner/repo",
                                 requested_by="admin", full=True)
    assert data["scope"] == "source" and data["full"] is True
    assert data["command_id"].startswith("cmd-")
    got = control.read_trigger()
    assert got["command_id"] == data["command_id"]
    control.clear_trigger()
    assert control.read_trigger() is None


def test_ack_and_duplicate_detection(control_dir):
    trigger = control.issue_trigger(requested_by="admin")
    assert control.is_duplicate(trigger) is False  # nothing acked yet
    control.write_ack(trigger, "ok")
    assert control.last_acked_id() == trigger["command_id"]
    # the same command id must never run again (double click)
    assert control.is_duplicate(control.read_trigger()) is True
    ack = control.read_ack()
    assert ack["result"] == "ok" and ack["finished_at"].endswith("Z")


def test_rerank_override(control_dir):
    # no override file: env default wins
    assert control.read_rerank_override() is None
    assert control.resolve_rerank_mode("none") == "none"
    control.set_rerank("blend", "admin")
    assert control.read_rerank_override() == "blend"
    assert control.resolve_rerank_mode("none") == "blend"
    # invalid mode is rejected at write time
    with pytest.raises(ValueError):
        control.set_rerank("turbo", "admin")
    # a corrupted/invalid file falls back to the default (missing != broken)
    (control_dir / "rerank.json").write_text('{"mode": "bogus"}', encoding="utf-8")
    assert control.resolve_rerank_mode("none") == "none"


def test_audit_appends_and_limits(control_dir):
    for i in range(5):
        control.audit({"operation": f"op{i}", "initiator": "x"})
    assert len(control.read_audit()) == 5
    assert len(control.read_audit(limit=2)) == 2
    # oldest first, last two are op3/op4
    assert [r["operation"] for r in control.read_audit(limit=2)] == ["op3", "op4"]


def test_audit_survives_unwritable_dir(tmp_path, monkeypatch):
    blocker = tmp_path / "blocker"
    blocker.write_text("file", encoding="utf-8")
    monkeypatch.setattr(control, "CONTROL_DIR", blocker / "control")
    # the audit write must never break the command path
    control.audit({"operation": "x"})


def test_docker_allowlist():
    ok, reason = control.validate_docker_op("restart", "indexer")
    assert ok and reason == ""
    ok, reason = control.validate_docker_op("rm", "indexer")
    assert not ok and "allow list" in reason
    ok, reason = control.validate_docker_op("restart", "postgres")
    assert not ok and "allow list" in reason
    # every allowed service is in the frozenset (no typos in the panel wiring)
    assert {"qdrant", "indexer", "api", "mcp", "web"} <= set(control.ALLOWED_SERVICES)


def test_pause_file_is_valid_json(control_dir):
    control.set_paused(True, "admin")
    data = json.loads((control_dir / "pause.json").read_text(encoding="utf-8"))
    assert data["paused"] is True