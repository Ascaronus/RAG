"""CLI hook translator (examples/agent-lessons/rag_hook.py): mapping + main.

Covers the pure payload mapping for claude-code / codex / gemini / generic
(the event_id schemes, the Bash error heuristics, the deterministic gemini
key and its idempotency, the passthrough shapes, the broken payloads) and
the main() contract (the opt-in gate never spawns, the enabled path calls
the bridge once with the right argv/stdin, the SessionEnd backstop uses
--force with an empty array, a subprocess failure is silent, the confirm
suggestion reaches the CLI stdout per CLI). The network is never touched
and no real subprocess is spawned: subprocess.run is monkeypatched in
every main() test.
"""
import importlib.util
import io
import json
import re
import sys
from pathlib import Path

import pytest


# The example script is a standalone file (not an installed package): load it
# by path so the tests exercise the shipped script itself (the same pattern
# as tests/test_lessons_collector.py).
def _load_hook_module():
    path = (Path(__file__).resolve().parents[1] / "examples"
            / "agent-lessons" / "rag_hook.py")
    spec = importlib.util.spec_from_file_location("rag_hook_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


hook = _load_hook_module()


class _ForbiddenCall(BaseException):
    """Raised when a subprocess must NOT be spawned.

    BaseException on purpose: main() catches Exception only, so a forbidden
    call propagates and fails the test instead of being swallowed.
    """


def _install_fake_run(monkeypatch, stdout="", exc=None):
    """Patch subprocess.run inside the hook module; record every call."""
    recorded = []

    def fake_run(argv, **kwargs):
        recorded.append((argv, kwargs))
        if exc is not None:
            raise exc

        class _Result:
            returncode = 0

        result = _Result()
        result.stdout = stdout
        result.stderr = ""
        return result

    monkeypatch.setattr(hook.subprocess, "run", fake_run)
    return recorded


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch):
    """No developer environment may leak into the gate/scope resolution."""
    for name in ("RAG_LESSONS_COLLECTOR_ENABLED", "RAG_LESSONS_BRIDGE",
                 "RAG_LESSONS_KB", "RAG_LESSONS_REPO"):
        monkeypatch.delenv(name, raising=False)


def _feed(monkeypatch, payload):
    text = payload if isinstance(payload, str) else json.dumps(payload)
    monkeypatch.setattr(sys, "stdin", io.StringIO(text))


def _status(lesson_ids=None, **extra):
    body = {"ok": True, "enabled": True, "accepted": 1, "delivered": 1,
            "errors": 0, "pending": 0, "exhausted": 0, "rejected": 0,
            "rejected_reasons": [], "lesson_ids": lesson_ids or [],
            "note": "lesson draft saved"}
    body.update(extra)
    return json.dumps(body, ensure_ascii=False)


# ---------------- 1) claude-code mapping ------------------------------------------------

def test_claude_stop_maps_to_one_task_end():
    payload = {"hook_event_name": "Stop", "session_id": "sid-1",
               "cwd": "C:/work", "transcript_path": "C:/work/t.jsonl",
               "stop_hook_active": False}
    events = hook.map_hook_payload("claude-code", payload)
    assert len(events) == 1
    event = events[0]
    assert event["kind"] == "task_end"
    assert event["task_id"] == "sid-1"
    # honest outcome: the hook cannot know whether the task succeeded
    assert event["outcome"] == "unverified"
    assert event["event_id"].startswith("claude-sid-1-stop-")
    # the schema limits hold: required fields present, ids within 1..200
    assert 1 <= len(event["event_id"]) <= 200
    assert 1 <= len(event["task_id"]) <= 200


def test_claude_session_end_is_a_backstop():
    assert hook.map_hook_payload(
        "claude-code",
        {"hook_event_name": "SessionEnd", "session_id": "sid-1",
         "reason": "exit"}) == []


def test_claude_post_tool_use_bash_error_becomes_an_attempt():
    payload = {"hook_event_name": "PostToolUse", "session_id": "sid-1",
               "tool_name": "Bash",
               "tool_input": {"command": "npm test -- --quiet"},
               "tool_response": {"error": "boom", "exit_code": 1}}
    events = hook.map_hook_payload("claude-code", payload)
    assert len(events) == 1
    event = events[0]
    assert event["kind"] == "attempt"
    assert event["task_id"] == "sid-1"
    assert event["event_id"].startswith("claude-sid-1-attempt-")
    # the command excerpt and the error text ride along in the error field
    assert "npm test" in event["error"]
    assert "boom" in event["error"]
    assert len(event["error"]) <= 2000


def test_claude_post_tool_use_success_maps_to_nothing():
    payload = {"hook_event_name": "PostToolUse", "session_id": "sid-1",
               "tool_name": "Bash", "tool_input": {"command": "ls"},
               "tool_response": {"exit_code": 0, "stdout": "ok"}}
    assert hook.map_hook_payload("claude-code", payload) == []


def test_claude_post_tool_use_non_bash_maps_to_nothing():
    payload = {"hook_event_name": "PostToolUse", "session_id": "sid-1",
               "tool_name": "Read", "tool_input": {"file_path": "x"},
               "tool_response": {"error": "not found"}}
    assert hook.map_hook_payload("claude-code", payload) == []


def test_huge_bash_error_is_cut_below_the_schema_limit():
    payload = {"hook_event_name": "PostToolUse", "session_id": "sid-1",
               "tool_name": "Bash",
               "tool_input": {"command": "x" * 10000},
               "tool_response": {"error": "e" * 10000, "exit_code": 1}}
    events = hook.map_hook_payload("claude-code", payload)
    assert len(events) == 1
    assert len(events[0]["error"]) <= 2000
    assert events[0]["error"].startswith("Bash: xxx")


def test_long_task_id_keeps_the_kind_suffix():
    # an over-long task_id must not swallow the suffix: otherwise two event
    # kinds of one task collapse into the same id and the collector drops one
    long_id = "t" * 250
    end = hook._mk_event("claude", "task_end", long_id, "stop-42")
    attempt = hook._mk_event("claude", "attempt", long_id,
                             "attempt-42-abcd1234")
    assert len(end["event_id"]) <= 200
    assert len(attempt["event_id"]) <= 200
    assert end["event_id"] != attempt["event_id"]
    assert end["event_id"].endswith("-stop-42")
    assert attempt["event_id"].endswith("-attempt-42-abcd1234")
    assert end["task_id"] == long_id[:200]


# ---------------- 2) codex mapping ----------------------------------------------------------

def test_codex_stop_uses_the_turn_id_in_the_event_id():
    payload = {"hook_event_name": "Stop", "session_id": "sid-9",
               "turn_id": "t42", "stop_hook_active": False,
               "last_assistant_message": "done"}
    events = hook.map_hook_payload("codex", payload)
    assert len(events) == 1
    assert events[0]["kind"] == "task_end"
    assert events[0]["task_id"] == "sid-9"
    assert events[0]["event_id"].startswith("codex-sid-9-stop-t42")
    assert "t42" in events[0]["event_id"]


def test_codex_stop_without_turn_id_falls_back_to_the_minute_bucket():
    events = hook.map_hook_payload(
        "codex", {"hook_event_name": "Stop", "session_id": "sid-9"})
    assert len(events) == 1
    assert re.match(r"^codex-sid-9-stop-\d+$", events[0]["event_id"])
    assert events[0]["outcome"] == "unverified"


def test_codex_session_end_is_a_backstop():
    assert hook.map_hook_payload(
        "codex", {"hook_event_name": "SessionEnd", "session_id": "sid-9",
                  "reason": "other"}) == []


def test_codex_bash_error_attempt_with_is_error():
    payload = {"hook_event_name": "PostToolUse", "session_id": "sid-9",
               "turn_id": "t7", "tool_name": "Bash",
               "tool_input": {"command": "cargo build"},
               "tool_response": {"is_error": True}}
    events = hook.map_hook_payload("codex", payload)
    assert len(events) == 1
    assert events[0]["kind"] == "attempt"
    assert "t7" in events[0]["event_id"]
    assert "cargo build" in events[0]["error"]


# ---------------- 3) gemini mapping -------------------------------------------------------------

def test_gemini_after_agent_maps_to_task_end_with_a_deterministic_key():
    payload = {"hook_event_name": "AfterAgent", "cwd": "C:/work/proj",
               "prompt": "fix the build", "prompt_response": "build is green",
               "stop_hook_active": False}
    events = hook.map_hook_payload("gemini", payload)
    assert len(events) == 1
    event = events[0]
    assert event["kind"] == "task_end"
    assert event["outcome"] == "unverified"
    assert re.match(r"^gemini-[0-9a-f]{8}-\d{4}-\d{2}-\d{2}$",
                    event["task_id"])
    # idempotency: the same payload produces the same event_id, so the
    # collector drops the duplicate instead of saving it twice
    again = hook.map_hook_payload("gemini", dict(payload))
    assert again[0]["event_id"] == event["event_id"]


def test_gemini_after_agent_event_id_follows_the_response():
    base = {"hook_event_name": "AfterAgent", "cwd": "C:/work/proj",
            "prompt": "fix the build"}
    first = hook.map_hook_payload("gemini", dict(base, prompt_response="a"))
    second = hook.map_hook_payload("gemini", dict(base, prompt_response="b"))
    assert first[0]["task_id"] == second[0]["task_id"]  # same cwd+day key
    assert first[0]["event_id"] != second[0]["event_id"]


def test_gemini_after_tool_error_becomes_an_attempt():
    payload = {"hook_event_name": "AfterTool", "cwd": "C:/work",
               "tool_name": "run_shell_command",
               "tool_response": {"error": "x"}}
    events = hook.map_hook_payload("gemini", payload)
    assert len(events) == 1
    assert events[0]["kind"] == "attempt"
    assert events[0]["task_id"].startswith("gemini-")
    assert "x" in events[0]["error"]
    assert len(events[0]["error"]) <= 2000


def test_gemini_after_tool_success_and_session_end_map_to_nothing():
    assert hook.map_hook_payload(
        "gemini", {"hook_event_name": "AfterTool", "cwd": "C:/work",
                   "tool_name": "run_shell_command",
                   "tool_response": {"llmContent": "ok"}}) == []
    assert hook.map_hook_payload(
        "gemini", {"hook_event_name": "SessionEnd", "cwd": "C:/work",
                   "reason": "exit"}) == []


# ---------------- 4) generic and broken payloads ---------------------------------------------------

def test_generic_passthrough_accepts_all_three_shapes():
    event = {"event_id": "g-1", "kind": "task_end", "task_id": "task-1",
             "outcome": "success"}
    assert hook.map_hook_payload("generic", event) == [event]
    assert hook.map_hook_payload("generic", [event]) == [event]
    assert hook.map_hook_payload("generic", {"events": [event]}) == [event]


def test_unknown_cli_and_broken_payloads_map_to_nothing():
    payload = {"hook_event_name": "Stop", "session_id": "sid"}
    assert hook.map_hook_payload("mars", payload) == []
    # a payload without hook_event_name carries no mappable event
    assert hook.map_hook_payload("claude-code", {"session_id": "sid"}) == []
    assert hook.map_hook_payload("codex", {"session_id": "sid"}) == []
    assert hook.map_hook_payload("gemini", {"session_id": "sid"}) == []
    # broken payloads never raise
    assert hook.map_hook_payload("claude-code", None) == []
    assert hook.map_hook_payload("codex", "not a dict") == []
    assert hook.map_hook_payload("gemini", 42) == []
    assert hook.map_hook_payload("generic", None) == []
    assert hook.map_hook_payload("generic", "plain string") == []


# ---------------- 5) main: the opt-in gate -------------------------------------------------------

def test_disabled_does_not_spawn_the_bridge(monkeypatch, capsys):
    calls = []

    def forbidden(*args, **kwargs):
        calls.append((args, kwargs))
        raise _ForbiddenCall("the bridge must not run while disabled")

    monkeypatch.setattr(hook.subprocess, "run", forbidden)
    _feed(monkeypatch, {"hook_event_name": "Stop", "session_id": "sid-1"})
    assert hook.main(["--cli", "claude-code"]) == 0
    assert calls == []  # no process, no network
    assert capsys.readouterr().out == ""


def test_no_enabled_wins_over_a_truthy_env(monkeypatch, capsys):
    calls = []

    def forbidden(*args, **kwargs):
        calls.append((args, kwargs))
        raise _ForbiddenCall("the bridge must not run while disabled")

    monkeypatch.setattr(hook.subprocess, "run", forbidden)
    monkeypatch.setenv("RAG_LESSONS_COLLECTOR_ENABLED", "1")
    _feed(monkeypatch, {"hook_event_name": "Stop", "session_id": "sid-1"})
    assert hook.main(["--cli", "claude-code", "--no-enabled"]) == 0
    assert calls == []
    assert capsys.readouterr().out == ""


# ---------------- 6) main: the enabled path --------------------------------------------------------

def test_enabled_stop_calls_the_bridge_once_and_prints_the_suggestion(
        monkeypatch, capsys):
    recorded = _install_fake_run(monkeypatch, stdout=_status(["lsn-1"]))
    _feed(monkeypatch, {"hook_event_name": "Stop", "session_id": "sid-1"})
    assert hook.main(["--cli", "claude-code", "--enabled"]) == 0
    assert len(recorded) == 1
    argv, kwargs = recorded[0]
    # the bridge script and the session id are in the argv, --json too
    assert argv[1].endswith("rag_lessons_bridge.py")
    assert argv[argv.index("--task-id") + 1] == "sid-1"
    assert "--enabled" in argv
    assert "--json" in argv
    # the events ride on stdin as one JSON array with the single task_end
    events = json.loads(kwargs["input"])
    assert isinstance(events, list) and len(events) == 1
    assert events[0]["kind"] == "task_end"
    assert events[0]["task_id"] == "sid-1"
    # the saved draft triggers the confirm suggestion on the CLI stdout
    out = capsys.readouterr().out
    assert "lsn-1" in out
    assert "confirm_lesson" in out
    # claude-code gets its built-in question tool named (owner's matrix)
    assert "AskUserQuestion" in out


def test_env_flag_enables_without_the_cli_flag(monkeypatch):
    monkeypatch.setenv("RAG_LESSONS_COLLECTOR_ENABLED", "yes")
    recorded = _install_fake_run(monkeypatch, stdout=_status())
    _feed(monkeypatch, {"hook_event_name": "Stop", "session_id": "sid-1"})
    assert hook.main(["--cli", "claude-code"]) == 0
    assert len(recorded) == 1
    assert "--enabled" not in recorded[0][0]  # the bridge reads the env itself


def test_session_end_forces_the_bridge_with_an_empty_array(monkeypatch):
    recorded = _install_fake_run(monkeypatch, stdout=_status())
    _feed(monkeypatch, {"hook_event_name": "SessionEnd", "session_id": "sid-1",
                        "reason": "exit"})
    assert hook.main(["--cli", "claude-code", "--enabled"]) == 0
    assert len(recorded) == 1
    argv, kwargs = recorded[0]
    assert "--force" in argv
    assert json.loads(kwargs["input"]) == []


def test_kb_and_repo_flags_reach_the_bridge(monkeypatch):
    recorded = _install_fake_run(monkeypatch, stdout=_status())
    _feed(monkeypatch, {"hook_event_name": "Stop", "session_id": "sid-1"})
    assert hook.main(["--cli", "claude-code", "--enabled",
                      "--kb", "infra", "--repo", "org/app"]) == 0
    argv = recorded[0][0]
    assert argv[argv.index("--kb") + 1] == "infra"
    assert argv[argv.index("--repo") + 1] == "org/app"


@pytest.mark.parametrize("exc", [TimeoutError("hook time limit"),
                                 OSError("spawn failed")])
def test_subprocess_failure_is_silent_and_exit_zero(monkeypatch, capsys, exc):
    _install_fake_run(monkeypatch, exc=exc)
    _feed(monkeypatch, {"hook_event_name": "Stop", "session_id": "sid-1"})
    assert hook.main(["--cli", "claude-code", "--enabled"]) == 0
    assert capsys.readouterr().out == ""


def test_broken_stdin_still_exits_zero(monkeypatch, capsys):
    recorded = _install_fake_run(monkeypatch, stdout=_status())
    _feed(monkeypatch, "not json at all")
    assert hook.main(["--cli", "claude-code", "--enabled"]) == 0
    assert capsys.readouterr().out == ""
    # no payload -> no events -> the bridge still gets an empty array
    assert len(recorded) == 1
    assert json.loads(recorded[0][1]["input"]) == []


# ---------------- 7) main: the per-CLI output formats ------------------------------------------------

def test_codex_suggestion_is_json_only(monkeypatch, capsys):
    # Codex rejects plain text on the Stop stdout: the whole output is JSON
    recorded = _install_fake_run(monkeypatch,
                                 stdout="noise\n" + _status(["lsn-7"]))
    _feed(monkeypatch, {"hook_event_name": "Stop", "session_id": "sid-1"})
    assert hook.main(["--cli", "codex", "--enabled"]) == 0
    status = json.loads(capsys.readouterr().out)
    assert "lsn-7" in status["systemMessage"]
    assert "confirm_lesson" in status["systemMessage"]
    # codex gets its built-in question tool named (owner's matrix)
    assert "request_user_input" in status["systemMessage"]


def test_generic_prints_the_bridge_status_as_is(monkeypatch, capsys):
    line = _status(["lsn-9"])
    recorded = _install_fake_run(monkeypatch, stdout="noise\n" + line)
    _feed(monkeypatch, {"event_id": "g-1", "kind": "task_end",
                        "task_id": "task-1", "outcome": "success"})
    assert hook.main(["--cli", "generic", "--enabled"]) == 0
    assert capsys.readouterr().out.strip() == line
    # the generic task_id comes from the event itself
    argv = recorded[0][0]
    assert argv[argv.index("--task-id") + 1] == "task-1"


def test_no_lesson_ids_says_nothing(monkeypatch, capsys):
    _install_fake_run(monkeypatch, stdout=_status([]))
    _feed(monkeypatch, {"hook_event_name": "Stop", "session_id": "sid-1"})
    assert hook.main(["--cli", "claude-code", "--enabled"]) == 0
    assert capsys.readouterr().out == ""


def test_suggestion_carries_titles_gist_and_scope(monkeypatch, capsys):
    # RAG-73: the fixed question format -- the draft title and gist (the
    # collector scrubbed them before the queue) plus a concrete scope
    # proposal from the environment defaults, so the agent can ask the
    # owner in human words without extra queries
    monkeypatch.setenv("RAG_LESSONS_KB", "infra")
    monkeypatch.setenv("RAG_LESSONS_REPO", "Ascaronus/RAG")
    _install_fake_run(monkeypatch, stdout=_status(
        ["lsn-8"], lessons=[{"id": "lsn-8",
                             "title": "Fix the lock timeout",
                             "excerpt": "Goal: make the suite green",
                             "kb": "", "repo": ""}]))
    _feed(monkeypatch, {"hook_event_name": "Stop", "session_id": "sid-1"})
    assert hook.main(["--cli", "claude-code", "--enabled"]) == 0
    out = capsys.readouterr().out
    assert "lsn-8" in out
    assert "Fix the lock timeout" in out
    assert "Goal: make the suite green" in out
    assert "kb=infra, repo=Ascaronus/RAG (proposed)" in out
    assert "publish / revoke / keep as draft" in out
    assert "AskUserQuestion" in out  # the claude-code question tool


def test_suggestion_without_scope_default(monkeypatch, capsys):
    # no RAG_LESSONS_KB/REPO: the proposal asks the owner instead of
    # inventing a scope
    _install_fake_run(monkeypatch, stdout=_status(["lsn-1"]))
    _feed(monkeypatch, {"hook_event_name": "Stop", "session_id": "sid-1"})
    assert hook.main(["--cli", "gemini", "--enabled"]) == 0
    out = capsys.readouterr().out
    assert "ask the owner where to save (no default configured)" in out
    assert "ask_user" in out
