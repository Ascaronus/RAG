"""CLI-agnostic lessons bridge (offline, fake delivery client).

Covers: the opt-in flag (disabled -> build_client never runs, no output),
the task_end happy path (status JSON, lesson ids AND the rich lessons
entries with titles/excerpts), end-to-end scrubbing (a fake token and a
fake e-mail appear only as [REDACTED] in the delivered payload and in the
queue file), duplicate-event idempotency across two runs, delivery failure
recovery (events stay queued, a later run delivers them exactly once),
--force without task_end, stdin parsing (object / array / {"events": [...]}),
--task-id injection, --quiet, --no-queue, the default queue location,
--event-file and the read-only --reconcile status check (RAG-73: draft /
resolved / unknown from the REST and the MCP rendered shapes). The network
is never touched: build_client is monkeypatched to a fake client.
"""
import importlib.util
import io
import json
import sys
from pathlib import Path

import pytest


# The SDK modules are standalone files (not an installed package): load them by
# path so the tests exercise the shipped modules themselves (the same pattern
# as tests/test_lessons_collector.py).
def _load_sdk_module(name, filename):
    path = (Path(__file__).resolve().parents[1] / "sdk" / "python"
            / filename)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bridge = _load_sdk_module("rag_lessons_bridge_under_test",
                          "rag_lessons_bridge.py")

# Fake secret-shaped values, assembled at runtime so no literal secret shape
# is committed (the same trick as tests/test_lessons_collector.py).
_SECRET_TAIL = "A1b2C3d4E5f6G7h8I9j0"
_FAKE_TOKEN = "gh" + "p_" + _SECRET_TAIL
_FAKE_EMAIL = "ops@example.com"


class FakeClient:
    """Records save_lesson calls; returns a fake lesson id (or raises).

    ``search_lessons`` backs the --reconcile tests: the requested status
    key ("" for confirmed, the comma-joined list for multi-status
    searches) maps to the returned REST-style hits.
    """

    def __init__(self, fail=False):
        self.save_calls = []
        self.fail = fail
        self.search_calls = []
        self.search_answers = {}
        self.fail_search = False

    def save_lesson(self, **kwargs):
        if self.fail:
            raise RuntimeError("api down")
        self.save_calls.append(kwargs)
        return {"ok": True, "id": "fakeid123", "status": "draft"}

    def search_lessons(self, query, **opts):
        self.search_calls.append((query, opts))
        if self.fail_search:
            raise RuntimeError("search down")
        requested = opts.get("status")
        key = (",".join(requested) if isinstance(requested, list)
               else str(requested or "confirmed"))
        return {"results": self.search_answers.get(key, [])}


def _task_end_event(**overrides):
    event = {"event_id": "ev-1", "kind": "task_end", "task_id": "task-1",
             "outcome": "success", "title": "Fix the lock timeout",
             "goal": "make the suite green"}
    event.update(overrides)
    return event


def _setup(monkeypatch, tmp_path, client, zero_backoff=True):
    """Point the bridge at the fake client and isolate the environment.

    The collector's retry backoff is zeroed for the delivery tests: the
    bridge is a one-shot CLI and the backoff semantics themselves are
    covered by tests/test_lessons_collector.py (which also runs with
    retry_base_seconds=0.0). Returns the queue path under tmp_path.
    """
    monkeypatch.setattr(bridge, "build_client", lambda args: client)
    if zero_backoff:
        real_collector = bridge.LessonCollector
        monkeypatch.setattr(
            bridge, "LessonCollector",
            lambda *a, **kw: real_collector(*a, **kw,
                                            retry_base_seconds=0.0))
    for name in ("RAG_LESSONS_COLLECTOR_ENABLED", "RAG_LESSONS_QUEUE",
                 "RAG_API_KEY", "RAG_MCP_URL", "RAG_API_URL"):
        monkeypatch.delenv(name, raising=False)
    return str(tmp_path / "queue.json")


# ---------------- 1) the opt-in flag -----------------------------------------------------

def test_disabled_by_default_does_not_build_client(monkeypatch, capsys):
    built = []
    monkeypatch.setattr(bridge, "build_client",
                        lambda args: built.append(args) or FakeClient())
    monkeypatch.delenv("RAG_LESSONS_COLLECTOR_ENABLED", raising=False)
    assert bridge.main([]) == 0
    assert built == []  # the client factory never ran (no network possible)
    assert capsys.readouterr().out == ""


def test_disabled_with_json_prints_enabled_false(monkeypatch, capsys):
    built = []
    monkeypatch.setattr(bridge, "build_client",
                        lambda args: built.append(args) or FakeClient())
    monkeypatch.delenv("RAG_LESSONS_COLLECTOR_ENABLED", raising=False)
    assert bridge.main(["--json"]) == 0
    assert built == []
    status = json.loads(capsys.readouterr().out)
    assert status["ok"] is True
    assert status["enabled"] is False


def test_env_flag_enables_without_the_cli_flag(monkeypatch, tmp_path, capsys):
    client = FakeClient()
    queue = _setup(monkeypatch, tmp_path, client, zero_backoff=False)
    monkeypatch.setenv("RAG_LESSONS_COLLECTOR_ENABLED", "yes")
    assert bridge.main(["--queue", queue,
                        "--event", json.dumps(_task_end_event())]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["enabled"] is True
    assert status["delivered"] == 1


def test_no_enabled_overrides_the_env_flag(monkeypatch, tmp_path, capsys):
    client = FakeClient()
    queue = _setup(monkeypatch, tmp_path, client)
    monkeypatch.setenv("RAG_LESSONS_COLLECTOR_ENABLED", "1")
    assert bridge.main(["--no-enabled", "--json", "--queue", queue,
                        "--event", json.dumps(_task_end_event())]) == 0
    assert client.save_calls == []
    status = json.loads(capsys.readouterr().out)
    assert status["enabled"] is False


# ---------------- 2) the happy path -------------------------------------------------------

def test_enabled_task_end_delivers(monkeypatch, tmp_path, capsys):
    client = FakeClient()
    queue = _setup(monkeypatch, tmp_path, client)
    assert bridge.main(["--enabled", "--queue", queue,
                        "--event", json.dumps(_task_end_event())]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status == {
        "ok": True, "enabled": True, "accepted": 1, "delivered": 1,
        "errors": 0, "pending": 0, "exhausted": 0, "rejected": 0,
        "rejected_reasons": [], "lesson_ids": ["fakeid123"],
        # the rich form (RAG-73): the delivered draft's scrubbed title and
        # excerpt, so an adapter can ask the owner without extra queries
        "lessons": [{
            "id": "fakeid123",
            "title": "Fix the lock timeout",
            "excerpt": "Goal: make the suite green",
            "kb": "", "repo": "",
        }],
        "note": bridge.NOTE,
    }
    # the note itself carries the owner-question format (criterion 3)
    assert "publish / revoke / keep as draft" in bridge.NOTE
    assert len(client.save_calls) == 1
    payload = client.save_calls[0]
    assert payload["title"] == "Fix the lock timeout"
    assert "make the suite green" in payload["context"]
    assert payload["event_id"].startswith("collector-")


def test_status_line_is_ascii_with_nonascii_title(monkeypatch, tmp_path,
                                                  capsys):
    # H1 regression (RAG-73): a delivered draft may carry a non-ASCII
    # title/excerpt (Cyrillic, CJK, emoji). On Windows a piped stdout uses
    # the legacy locale encoding (cp1251/cp1252), where printing raw
    # non-ASCII raises UnicodeEncodeError; main() swallows it (exit 0) and
    # the whole status line is lost -- the saved draft would get NO reminder,
    # silently. The status is printed with ensure_ascii=True, so the wire
    # line stays pure ASCII (printable under any encoding) and the plugin's
    # JSON.parse / the hook's json.loads decode the \uXXXX escapes back.
    client = FakeClient()
    queue = _setup(monkeypatch, tmp_path, client)
    # "Урок про блокировку 你好 <globe>" built from escapes so this test
    # source stays pure ASCII (the point: the status must survive a legacy
    # Windows pipe encoding).
    title = ("\u0423\u0440\u043e\u043a \u043f\u0440\u043e "
             "\u0431\u043b\u043e\u043a\u0438\u0440\u043e\u0432\u043a\u0443 "
             "\u4f60\u597d \U0001f30d")
    goal = ("\u043f\u0440\u043e\u0432\u0435\u0440\u0438\u0442\u044c "
            "ASCII-\u0441\u0442\u0430\u0442\u0443\u0441 \u043c\u043e\u0441\u0442\u0430")
    event = _task_end_event(event_id="ev-ascii", title=title, goal=goal)
    assert bridge.main(["--enabled", "--json", "--queue", queue,
                        "--event", json.dumps(event)]) == 0
    raw = capsys.readouterr().out
    line = next(ln for ln in raw.splitlines() if ln.startswith("{"))
    # the wire line is pure ASCII and survives a legacy Windows pipe encoding
    assert all(ord(ch) < 128 for ch in line), "status line must be ASCII"
    line.encode("cp1251")  # raises UnicodeEncodeError if raw text leaked (H1)
    line.encode("cp1252")
    assert "\\u" in line  # the non-ASCII text is \uXXXX-escaped, not raw
    # ... and decodes back to the exact title (round trip through the wire)
    status = json.loads(line)
    assert status["lessons"][0]["title"] == title
    assert goal.split()[0] in status["lessons"][0]["excerpt"]


# ---------------- 3) scrubbing end to end ---------------------------------------------------

def test_scrubbing_reaches_payload_and_queue_only(monkeypatch, tmp_path,
                                                  capsys):
    event = _task_end_event(
        event_id="ev-scrub",
        goal=f"contact {_FAKE_EMAIL} with token {_FAKE_TOKEN}")
    # phase 1: the delivery fails -> the scrubbed event stays in the queue file
    failing = FakeClient(fail=True)
    queue = _setup(monkeypatch, tmp_path, failing)
    bridge.main(["--enabled", "--queue", queue, "--event",
                 json.dumps(event)])
    capsys.readouterr()
    queue_text = Path(queue).read_text(encoding="utf-8")
    assert _FAKE_TOKEN not in queue_text
    assert _FAKE_EMAIL not in queue_text
    assert "[REDACTED]" in queue_text

    # phase 2: the working client delivers the queued (scrubbed) event
    working = FakeClient()
    monkeypatch.setattr(bridge, "build_client", lambda args: working)
    assert bridge.main(["--enabled", "--queue", queue,
                        "--event", json.dumps(event)]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["delivered"] == 1
    payload_text = json.dumps(working.save_calls[0], ensure_ascii=False)
    assert _FAKE_TOKEN not in payload_text
    assert _FAKE_EMAIL not in payload_text
    assert "[REDACTED]" in payload_text


# ---------------- 4) idempotency and failure recovery ----------------------------------------

def test_duplicate_event_delivered_once(monkeypatch, tmp_path, capsys):
    event = _task_end_event(event_id="ev-dup")
    # run 1: the delivery fails, the event stays queued
    failing = FakeClient(fail=True)
    queue = _setup(monkeypatch, tmp_path, failing)
    assert bridge.main(["--enabled", "--queue", queue,
                        "--event", json.dumps(event)]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["accepted"] == 1
    assert status["delivered"] == 0
    assert status["errors"] >= 1
    assert status["pending"] == 1

    # run 2: the same event_id is a duplicate; the queued event is delivered
    working = FakeClient()
    monkeypatch.setattr(bridge, "build_client", lambda args: working)
    assert bridge.main(["--enabled", "--queue", queue,
                        "--event", json.dumps(event)]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["rejected"] == 1
    assert "duplicate event" in status["rejected_reasons"]
    assert status["delivered"] == 1
    assert status["lesson_ids"] == ["fakeid123"]
    assert len(working.save_calls) == 1  # saved exactly once


def test_force_delivers_group_without_task_end(monkeypatch, tmp_path, capsys):
    client = FakeClient()
    queue = _setup(monkeypatch, tmp_path, client)
    event = {"event_id": "ev-fix", "kind": "fix", "task_id": "task-1",
             "action": "tweak the retry", "fix": "retry with backoff"}
    # without --force the group is not deliverable (no task_end)
    assert bridge.main(["--enabled", "--queue", queue,
                        "--event", json.dumps(event)]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["delivered"] == 0
    assert status["pending"] == 1
    assert client.save_calls == []
    # with --force the queued event is delivered (the re-record is a duplicate)
    assert bridge.main(["--enabled", "--force", "--queue", queue,
                        "--event", json.dumps(event)]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["delivered"] == 1
    assert status["rejected"] == 1
    assert len(client.save_calls) == 1


# ---------------- 5) event sources -------------------------------------------------------------

@pytest.mark.parametrize("payload,accepted,delivered", [
    (json.dumps(_task_end_event(event_id="ev-a")), 1, 1),
    # an array: the task_end delivers, the fix event alone stays pending
    (json.dumps([_task_end_event(event_id="ev-b"),
                 {"event_id": "ev-c", "kind": "fix", "task_id": "task-1",
                  "fix": "retry with backoff"}]), 2, 1),
    (json.dumps({"events": [_task_end_event(event_id="ev-d")]}), 1, 1),
])
def test_stdin_event_forms(monkeypatch, tmp_path, capsys, payload, accepted,
                           delivered):
    client = FakeClient()
    queue = _setup(monkeypatch, tmp_path, client)
    monkeypatch.setattr(sys, "stdin", io.StringIO(payload))
    assert bridge.main(["--enabled", "--queue", queue]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["accepted"] == accepted
    assert status["delivered"] == delivered


def test_event_file_is_read_and_missing_is_safe(monkeypatch, tmp_path, capsys):
    client = FakeClient()
    queue = _setup(monkeypatch, tmp_path, client)
    event_file = tmp_path / "events.json"
    event_file.write_text(
        json.dumps({"events": [_task_end_event(event_id="ev-file")]}),
        encoding="utf-8")
    assert bridge.main(["--enabled", "--queue", queue,
                        "--event-file", str(event_file)]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["accepted"] == 1
    assert status["delivered"] == 1
    # a missing file is a safe reason, never a crash
    assert bridge.main(["--enabled", "--queue", queue,
                        "--event-file", str(tmp_path / "missing.json")]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["rejected"] == 1
    assert any("unreadable" in reason for reason in status["rejected_reasons"])


def test_task_id_substitution(monkeypatch, tmp_path, capsys):
    client = FakeClient()
    queue = _setup(monkeypatch, tmp_path, client)
    event = {"event_id": "ev-no-task", "kind": "task_end",
             "outcome": "success"}  # no task_id, no title
    assert bridge.main(["--enabled", "--queue", queue, "--task-id", "task-9",
                        "--event", json.dumps(event)]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["accepted"] == 1
    assert status["delivered"] == 1
    payload = client.save_calls[0]
    assert payload["title"] == "Task task-9"  # the fallback uses the id

    # an event that carries its own task_id keeps it
    capsys.readouterr()
    client2 = FakeClient()
    monkeypatch.setattr(bridge, "build_client", lambda args: client2)
    own = {"event_id": "ev-own", "kind": "task_end", "task_id": "own-task",
           "outcome": "success"}  # no title: the fallback reveals the task_id
    assert bridge.main(["--enabled", "--queue", str(tmp_path / "q2.json"),
                        "--task-id", "task-9",
                        "--event", json.dumps(own)]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["delivered"] == 1
    assert client2.save_calls[0]["title"] == "Task own-task"


# ---------------- 6) output and queue modes ----------------------------------------------------

def test_quiet_prints_nothing(monkeypatch, tmp_path, capsys):
    client = FakeClient()
    queue = _setup(monkeypatch, tmp_path, client)
    assert bridge.main(["--enabled", "--quiet", "--queue", queue,
                        "--event", json.dumps(_task_end_event())]) == 0
    assert capsys.readouterr().out == ""
    assert len(client.save_calls) == 1


def test_no_queue_writes_no_file(monkeypatch, tmp_path, capsys):
    client = FakeClient()
    _setup(monkeypatch, tmp_path, client)
    # redirect the default queue location so "no file" is observable
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    assert bridge.main(["--enabled", "--no-queue",
                        "--event", json.dumps(_task_end_event())]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["delivered"] == 1
    assert not (tmp_path / ".rag").exists()  # memory-only: nothing on disk


def test_default_queue_file_is_created_under_home(monkeypatch, tmp_path,
                                                  capsys):
    client = FakeClient()
    _setup(monkeypatch, tmp_path, client)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    assert bridge.main(["--enabled",
                        "--event", json.dumps(_task_end_event())]) == 0
    queue_path = tmp_path / ".rag" / "lessons-queue.json"
    assert queue_path.exists()  # the directory is created on write


# ---------------- 7) the read-only status reconciliation (RAG-73) ------------------------

def _reconcile_payload(*pairs):
    return json.dumps([{"id": lesson_id, "title": title}
                       for lesson_id, title in pairs])


def test_reconcile_draft_state_needs_only_one_search(monkeypatch, tmp_path,
                                                     capsys):
    client = FakeClient()
    _setup(monkeypatch, tmp_path, client)
    client.search_answers["draft"] = [
        {"id": "fakeid123", "status": "draft"}]
    assert bridge.main(["--reconcile",
                        _reconcile_payload(("fakeid123", "Fix the lock"))]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["ok"] is True
    assert status["reconciled"] == 1
    assert status["results"] == [{"id": "fakeid123", "state": "draft"}]
    # a draft hit is positive evidence: the all-status search never runs
    assert len(client.search_calls) == 1
    assert client.search_calls[0][0] == "Fix the lock"
    assert client.save_calls == []  # read-only: nothing is ever saved


def test_reconcile_resolved_state_on_server_evidence(monkeypatch, tmp_path,
                                                     capsys):
    client = FakeClient()
    _setup(monkeypatch, tmp_path, client)
    client.search_answers["draft"] = []  # gone from the drafts ...
    client.search_answers["draft,confirmed,revoked,stale"] = [
        {"id": "fakeid123", "status": "confirmed"}]  # ... confirmed instead
    assert bridge.main(["--reconcile",
                        _reconcile_payload(("fakeid123", "Fix the lock"))]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["results"] == [{"id": "fakeid123", "state": "resolved"}]
    assert len(client.search_calls) == 2  # draft search, then all-status


def test_reconcile_unknown_without_evidence(monkeypatch, tmp_path, capsys):
    client = FakeClient()
    _setup(monkeypatch, tmp_path, client)
    # neither search finds the id: no evidence -> unknown (the reminder
    # stays; a resolved draft is never dropped on a guess)
    assert bridge.main(["--reconcile",
                        _reconcile_payload(("fakeid123", "Fix the lock"))]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["results"] == [{"id": "fakeid123", "state": "unknown"}]
    assert len(client.search_calls) == 2


def test_reconcile_unknown_without_title(monkeypatch, tmp_path, capsys):
    client = FakeClient()
    _setup(monkeypatch, tmp_path, client)
    # no title -> no query possible -> unknown, no search at all
    assert bridge.main(["--reconcile",
                        json.dumps([{"id": "fakeid123"}])]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["results"] == [{"id": "fakeid123", "state": "unknown"}]
    assert client.search_calls == []


def test_reconcile_search_failure_is_unknown(monkeypatch, tmp_path, capsys):
    client = FakeClient()
    _setup(monkeypatch, tmp_path, client)
    client.fail_search = True
    assert bridge.main(["--reconcile",
                        _reconcile_payload(("fakeid123", "Fix the lock"))]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["results"] == [{"id": "fakeid123", "state": "unknown"}]


def test_reconcile_rejects_bad_payload_without_building_client(
        monkeypatch, tmp_path, capsys):
    built = []
    monkeypatch.setattr(bridge, "build_client",
                        lambda args: built.append(args) or FakeClient())
    assert bridge.main(["--reconcile", "not json"]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["ok"] is False
    assert built == []  # the client factory never ran (no network possible)


def test_reconcile_parses_the_mcp_rendered_text(monkeypatch, tmp_path,
                                                capsys):
    # the MCP transport answer is the RENDERED tool text, not JSON hits:
    # the pair pattern reads status=... / id ... from the server render
    class McpStyleClient(FakeClient):
        def search_lessons(self, query, **opts):
            self.search_calls.append((query, opts))
            requested = opts.get("status")
            key = (",".join(requested) if isinstance(requested, list)
                   else str(requested or "confirmed"))
            if key == "draft":
                return {"ok": True,
                        "text": "No lessons found matching the query."}
            return {"ok": True, "text": (
                "### 1. Fix the lock timeout  "
                "(status=confirmed, revision=1, score=0.500)\n"
                "id fakeid123\n")}

    client = McpStyleClient()
    _setup(monkeypatch, tmp_path, client)
    assert bridge.main(["--reconcile",
                        _reconcile_payload(("fakeid123", "Fix the lock"))]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["results"] == [{"id": "fakeid123", "state": "resolved"}]
