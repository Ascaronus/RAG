"""Thin CLI hook translator: agent session events in, lessons bridge out.

One script serves every CLI whose hooks can run a command (Claude Code,
Codex, Gemini CLI, anything else that pipes a JSON payload on stdin): it
reads the hook payload, translates it into schema v1 events and calls the
CLI-agnostic lessons bridge (``sdk/python/rag_lessons_bridge.py``), which
stays the single delivery point (queue, scrubbing, draft assembly, delivery).
The adapter never talks to the RAG server itself and never decides anything
about the lesson -- it only translates and forwards.

Mapping (hook payload -> events):

    CLI           hook           events produced
    ------------  -------------  -------------------------------------------------
    claude-code   Stop           task_end {outcome: unverified} (the hook does
                                 not know whether the task succeeded)
                 SessionEnd      none -- main calls the bridge with --force
                 PostToolUse     attempt when a Bash tool_response carries an
                 (Bash)          error sign (non-empty error / is_error /
                                 non-zero exit_code)
    codex         Stop           task_end {outcome: unverified}; the turn_id
                                 rides into the event_id when present
                 SessionEnd      none -- backstop --force, 2.5 s subprocess
                                 budget (the Codex limit is 3 s)
                 PostToolUse     attempt (the same Bash error heuristics)
    gemini        AfterAgent     task_end {outcome: unverified}; the task_id is
                                 the deterministic key
                                 gemini-<sha1(cwd)[:8]>-<YYYY-MM-DD> and the
                                 event_id hashes the response, so a repeated
                                 payload is deduplicated by the collector
                 SessionEnd      none -- backstop (best effort: the CLI does
                                 not wait for the hook)
                 AfterTool       attempt when tool_response.error is truthy
    generic       any            passthrough: the payload already is one event,
                                 an array of events or {"events": [...]}

Guarantees: opt-in -- with neither ``--enabled`` nor a truthy
``RAG_LESSONS_COLLECTOR_ENABLED`` the script exits 0 without spawning
anything (no process, no network, no output). ``main`` never raises and the
exit code is ALWAYS 0: a broken hook can never change the outcome of the
agent's task. Raw event content and secrets are never printed (the
collector scrubs before the queue); the suggestion carries the lesson ids
with their scrubbed titles/excerpts and the scope proposal, so the agent
can ask the owner in human words without extra queries (RAG-73). String
fields are cut to 1800 chars (the schema limit is 2000) and the command /
error excerpts to 600, so no payload can be rejected for size alone.

Call from a CLI config (merge into the tool's own hook settings; ready-made
snippets live next to this script, the README has the "what goes where"
table):

    claude-code / codex / gemini:
        {"type": "command",
         "command": "python C:/path/to/examples/agent-lessons/rag_hook.py --cli codex"}
    generic (events already in schema v1 shape, straight from stdin):
        echo '[{"event_id": "...", "kind": "task_end", "task_id": "..."}]' |
            python rag_hook.py --cli generic --enabled

Environment:
    RAG_LESSONS_COLLECTOR_ENABLED  opt-in flag (truthy: 1/true/yes/on)
    RAG_LESSONS_BRIDGE             bridge script path (default: the SDK copy
                                   two levels up from this script)
    RAG_LESSONS_KB / RAG_LESSONS_REPO  default scope filters
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# Schema v1 limits: string fields <= 2000, event_id/task_id <= 200. The hook
# cuts its own strings well below the limits so a payload can never be
# rejected for size alone; the excerpts inside one attempt stay small.
_MAX_FIELD = 1800
_MAX_ID = 200
_EXCERPT = 600
TRUTHY = ("1", "true", "yes", "on")
_DEFAULT_TIMEOUT = 20.0
_TIMEOUT_SLACK = 5.0             # subprocess budget = --timeout + slack
_CODEX_SESSION_END_TIMEOUT = 2.5  # the Codex SessionEnd limit is 3 s
_QUESTION_TOOLS = {
    # The owner's compatibility matrix: each CLI's built-in interactive
    # question mechanism. The agent must prefer the in-session question
    # dialog over a plain chat message and never invent unsupported tools.
    "claude-code": "AskUserQuestion",
    "codex": "request_user_input",
    "gemini": "ask_user",
}
_SUGGESTION = ("RAG lesson draft(s) saved: {lessons}. Ask the owner NOW "
               "with an interactive in-session question ({tool}): describe "
               "each lesson in human words (the title and gist above), "
               "offer publish / revoke / keep as draft, and propose the "
               "save scope: {scope}. Repeat the question until the owner "
               "answers; call confirm_lesson only with the explicit owner "
               "consent.")


# --- small helpers -----------------------------------------------------------------

def _minute_bucket() -> int:
    """Minute-resolution bucket: repeated hooks inside one minute share it."""
    return int(time.time() // 60)


def _cut(value, limit: int) -> str:
    """Stringify and cut; never raises (a hook payload can be anything)."""
    try:
        if value is None:
            return ""
        text = value if isinstance(value, str) else str(value)
    except Exception:  # noqa: BLE001 - str() of a broken object
        return ""
    return text[:limit]


def _sha1(text: str, length: int) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:length]


def _mk_event(cli: str, kind: str, task_id: str, event_id_suffix: str, **fields):
    """Build one schema v1 event; every string field is cut to the limit.

    The event_id is ``<cli>-<task_id>-<suffix>``; a task_id that already
    starts with the CLI prefix (the deterministic gemini key) becomes the
    prefix directly, so it never doubles. When the assembled id would exceed
    the schema limit, the prefix is cut so the kind suffix always survives:
    two event kinds of one task must never collapse into the same id (the
    collector would silently drop the second).
    """
    cleaned = {}
    for name, value in fields.items():
        cleaned[name] = value[:_MAX_FIELD] if isinstance(value, str) else value
    task_id = _cut(task_id, _MAX_ID)
    if task_id.startswith(cli + "-"):
        prefix = task_id
    else:
        prefix = f"{cli}-{task_id}"
    event_id = f"{prefix}-{event_id_suffix}"
    if len(event_id) > _MAX_ID:
        # a very long task_id (or turn id) must not swallow the suffix
        if len(event_id_suffix) < _MAX_ID - 1:
            event_id = (f"{prefix[:_MAX_ID - len(event_id_suffix) - 1]}-"
                        f"{event_id_suffix}")
        else:
            event_id = _sha1(event_id_suffix, _MAX_ID)
    event = {"event_id": event_id, "kind": kind, "task_id": task_id}
    event.update(cleaned)
    return event


# --- Bash error heuristics (claude-code / codex) ------------------------------------

def _bash_error_text(tool_response):
    """Error sign inside a Bash tool_response; None when the call looks fine.

    Any of these means "the command failed": a non-empty ``error`` field, a
    truthy ``is_error``, or a non-zero ``exit_code`` / ``exitCode``. Returns a
    short error description (<= 600 chars).
    """
    if not isinstance(tool_response, dict):
        return None
    error = tool_response.get("error")
    if error:
        return _cut(error, _EXCERPT)
    if tool_response.get("is_error"):
        return "tool reported is_error"
    for key in ("exit_code", "exitCode"):
        if key in tool_response:
            text = _cut(tool_response.get(key), 40)
            if text and text not in ("0", "0.0"):
                return f"exit code {text}"
    return None


def _command_text(tool_input) -> str:
    """The Bash command from a tool_input (defensive: object or string)."""
    if isinstance(tool_input, dict):
        return _cut(tool_input.get("command") or "", _EXCERPT)
    if isinstance(tool_input, str):
        return _cut(tool_input, _EXCERPT)
    return ""


def _bash_attempt(cli: str, payload: dict, hook, turn) -> list:
    """One attempt event for a failed Bash tool call (claude-code / codex)."""
    if hook != "PostToolUse" or payload.get("tool_name") != "Bash":
        return []
    error = _bash_error_text(payload.get("tool_response"))
    if error is None:
        return []
    command = _command_text(payload.get("tool_input"))
    stamp = turn or _minute_bucket()
    sid = _cut(payload.get("session_id") or "", _MAX_ID)
    suffix = f"attempt-{stamp}-{_sha1('Bash' + command, 8)}"
    return [_mk_event(cli, "attempt", sid, suffix,
                      error=f"Bash: {command} -> {error}")]


# --- per-CLI mapping -----------------------------------------------------------------

def _map_claude_code(payload: dict) -> list:
    hook = payload.get("hook_event_name")
    sid = _cut(payload.get("session_id") or "", _MAX_ID)
    if hook == "Stop":
        # honest outcome: the hook cannot know whether the task succeeded
        return [_mk_event("claude", "task_end", sid,
                          f"stop-{_minute_bucket()}", outcome="unverified")]
    if hook == "SessionEnd":
        return []  # backstop: main delivers the queue with --force
    return _bash_attempt("claude", payload, hook, None)


def _map_codex(payload: dict) -> list:
    hook = payload.get("hook_event_name")
    sid = _cut(payload.get("session_id") or "", _MAX_ID)
    turn = _cut(payload.get("turn_id") or "", _MAX_ID)
    if hook == "Stop":
        return [_mk_event("codex", "task_end", sid,
                          f"stop-{turn or _minute_bucket()}",
                          outcome="unverified")]
    if hook == "SessionEnd":
        return []  # backstop: --force, the 2.5 s subprocess budget
    return _bash_attempt("codex", payload, hook, turn)


def _gemini_task_id(payload) -> str:
    """Deterministic task key: ``gemini-<sha1(cwd)[:8]>-<YYYY-MM-DD>`` (UTC).

    The Gemini hook payloads document no session_id, so the working directory
    plus the day give a stable correlation key across the hook runs of one
    working day.
    """
    cwd = _cut(payload.get("cwd") if isinstance(payload, dict) else None, 500)
    if not cwd:
        try:
            cwd = os.getcwd()
        except Exception:  # noqa: BLE001 - a missing cwd must not break the hook
            cwd = ""
    day = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    return f"gemini-{_sha1(cwd, 8)}-{day}"


def _map_gemini(payload: dict) -> list:
    hook = payload.get("hook_event_name")
    if hook == "AfterAgent":
        task_key = _gemini_task_id(payload)
        source = payload.get("prompt_response") or payload.get("prompt")
        try:
            blob = json.dumps(source, sort_keys=True, default=str,
                              ensure_ascii=False)
        except Exception:  # noqa: BLE001 - even an odd response hashes fine
            blob = _cut(source, _EXCERPT)
        # idempotent: the same payload hashes to the same event_id, so the
        # collector drops the duplicate instead of saving it twice
        return [_mk_event("gemini", "task_end", task_key,
                          f"end-{_sha1(blob, 12)}", outcome="unverified")]
    if hook == "SessionEnd":
        return []  # backstop (best effort: the Gemini CLI does not wait)
    if hook == "AfterTool":
        tool_response = payload.get("tool_response")
        error = None
        if isinstance(tool_response, dict) and tool_response.get("error"):
            error = _cut(tool_response.get("error"), _EXCERPT)
        if error is None:
            return []
        tool = _cut(payload.get("tool_name") or "tool", 100)
        task_key = _gemini_task_id(payload)
        suffix = f"attempt-{_minute_bucket()}-{_sha1(tool + error, 8)}"
        return [_mk_event("gemini", "attempt", task_key, suffix,
                          error=f"{tool}: {error}")]
    return []


def _generic_events(payload) -> list:
    """Passthrough: one event, an array of events or ``{"events": [...]}``.

    The validation is the collector's job; this function only unwraps the
    three accepted shapes and drops non-object items.
    """
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        events = payload.get("events")
        if isinstance(events, list):
            return [item for item in events if isinstance(item, dict)]
        return [payload]
    return []


def map_hook_payload(cli: str, payload: dict) -> list:
    """Translate one CLI hook payload into schema v1 events (pure function).

    Any payload that cannot be interpreted maps to ``[]`` -- this function
    never raises, because a broken hook payload must never break the agent.
    """
    try:
        if cli == "generic":
            return _generic_events(payload)
        if not isinstance(payload, dict):
            return []
        if cli == "claude-code":
            return _map_claude_code(payload)
        if cli == "codex":
            return _map_codex(payload)
        if cli == "gemini":
            return _map_gemini(payload)
        return []  # unknown CLI: never guess a mapping
    except Exception:  # noqa: BLE001 - the never-raise guarantee
        return []


# --- the CLI entry point ----------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag_hook.py",
        description=("Translate a CLI agent hook payload into lessons-bridge "
                     "events (schema v1). The bridge stays the single "
                     "delivery point; this script only translates."),
    )
    parser.add_argument("--cli", required=True,
                        choices=("claude-code", "codex", "gemini", "generic"),
                        help="which CLI's hook payload arrives on stdin")
    parser.add_argument("--bridge", default=None,
                        help="path to rag_lessons_bridge.py (env "
                             "RAG_LESSONS_BRIDGE; default: the SDK copy two "
                             "levels up from this script)")
    parser.add_argument("--python", default=None,
                        help="interpreter for the bridge (default: the one "
                             "running this script)")
    parser.add_argument("--kb", default=None,
                        help="knowledge base filter (env RAG_LESSONS_KB)")
    parser.add_argument("--repo", default=None,
                        help="repository filter (env RAG_LESSONS_REPO)")
    parser.add_argument("--timeout", type=float, default=_DEFAULT_TIMEOUT,
                        help="per-request timeout in seconds forwarded to the "
                             "bridge (default 20.0)")
    parser.add_argument("--enabled", action=argparse.BooleanOptionalAction,
                        default=None,
                        help="force collection on/off (default: the "
                             "environment flag RAG_LESSONS_COLLECTOR_ENABLED)")
    return parser


def _default_bridge() -> str:
    env = (os.environ.get("RAG_LESSONS_BRIDGE") or "").strip()
    if env:
        return env
    here = Path(__file__).resolve().parent
    return str(here.parent.parent / "sdk" / "python"
                / "rag_lessons_bridge.py")


def _flag_enabled(value) -> bool:
    """``--enabled`` / ``--no-enabled`` win over the environment flag."""
    if value is not None:
        return bool(value)
    return ((os.environ.get("RAG_LESSONS_COLLECTOR_ENABLED") or "")
            .strip().lower() in TRUTHY)


def _hook_task_id(cli: str, payload, events: list) -> str:
    """The ``--task-id`` for the bridge (empty -> the flag is not passed)."""
    if cli == "gemini":
        return _gemini_task_id(payload)
    if cli in ("claude-code", "codex"):
        if isinstance(payload, dict):
            return _cut(payload.get("session_id") or "", _MAX_ID)
        return ""
    for event in events:  # generic: the events carry their own task_id
        if isinstance(event, dict) and event.get("task_id"):
            return _cut(event.get("task_id"), _MAX_ID)
    return ""


def _status_lessons(status: dict) -> list:
    """The saved drafts of one bridge status: the rich ``lessons`` form
    (id + title + excerpt) when present, else the legacy ``lesson_ids``.
    """
    lessons = status.get("lessons")
    if isinstance(lessons, list) and lessons:
        return [item for item in lessons if isinstance(item, dict)
                and item.get("id")]
    ids = status.get("lesson_ids")
    if isinstance(ids, list):
        return [{"id": item} for item in ids if item]
    return []


def _lessons_text(lessons: list) -> str:
    """One compact line per draft: id, title and gist (scrubbed by the
    collector before the queue, so no secret shapes can ride along).
    """
    parts = []
    for item in lessons[:10]:
        chunk = f"id={_cut(item.get('id', ''), 100)}"
        title = _cut(item.get("title", ""), 200).strip()
        if title:
            chunk += f": {title}"
        excerpt = _cut(item.get("excerpt", ""), 200).strip()
        if excerpt:
            chunk += f" -- {excerpt}"
        parts.append(chunk)
    return "; ".join(parts)


def _scope_proposal() -> str:
    """The concrete save-scope proposal from the environment defaults
    (the same RAG_LESSONS_KB / RAG_LESSONS_REPO the bridge saves with).
    """
    kb = (os.environ.get("RAG_LESSONS_KB") or "").strip()
    repo = (os.environ.get("RAG_LESSONS_REPO") or "").strip()
    if kb and repo:
        return f"kb={kb}, repo={repo} (proposed)"
    if kb:
        return f"kb={kb} (proposed); repo: ask the owner"
    if repo:
        return f"repo={repo} (proposed); kb: ask the owner"
    return "ask the owner where to save (no default configured)"


def _report(cli: str, result) -> int:
    """Print the owner-question suggestion when the bridge saved drafts.

    The lesson ids, their scrubbed titles/excerpts (RAG-73: the agent
    needs the draft content to ask in human words without extra queries)
    and a fixed sentence reach the CLI stdout -- never raw event content,
    never secrets: the collector scrubs the events before the queue, and
    the status carries only the delivered draft fields.
    """
    # The suggestion carries the scrubbed lesson title/excerpt, which may
    # be non-ASCII. On Windows a piped stdout uses the legacy locale
    # encoding (cp1251/cp1252): printing raw non-ASCII there raises
    # UnicodeEncodeError and the suggestion would be lost (the hook's
    # never-raise contract swallows it, exit 0, no output). backslashreplace
    # escapes the unprintable code points instead, so the line always
    # reaches the CLI. The guard keeps a test capture stream (which may lack
    # reconfigure) untouched.
    try:
        sys.stdout.reconfigure(errors="backslashreplace")
    except Exception:  # noqa: BLE001 - a capture stream may lack reconfigure
        pass
    stdout = getattr(result, "stdout", "") or ""
    status = None
    raw_line = ""
    for line in reversed(stdout.splitlines()):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            parsed = json.loads(line)
        except Exception:  # noqa: BLE001 - keep looking for the status line
            continue
        if isinstance(parsed, dict):
            status, raw_line = parsed, line
            break
    if not isinstance(status, dict):
        return 0
    lessons = _status_lessons(status)
    if not lessons:
        return 0  # nothing was saved: say nothing
    if cli == "generic":
        print(raw_line)  # the bridge status as-is, one line
        return 0
    tool = _QUESTION_TOOLS.get(
        cli, "your CLI's question tool, or a structured question in the "
             "session chat")
    suggestion = _SUGGESTION.format(lessons=_lessons_text(lessons),
                                    tool=tool, scope=_scope_proposal())
    if cli == "codex":
        # Codex: plain text on the Stop stdout is invalid, JSON only
        # (systemMessage is the supported channel for this event)
        print(json.dumps({"systemMessage": suggestion}, ensure_ascii=True))
    else:
        # claude-code / gemini: one plain-text line; extra output is ignored
        # (the Gemini CLI treats non-JSON stdout as a systemMessage)
        print(suggestion)
    return 0


def _run(args) -> int:
    # 1) the hook payload arrives on stdin; a broken payload is never fatal.
    # The read blocks until EOF -- a CLI that keeps an empty pipe open would
    # hold the hook until its own timeout kills it (the agent's outcome is
    # unaffected; nothing is queued, so nothing is lost).
    raw = ""
    try:
        stdin = sys.stdin
        if (stdin is not None and not getattr(stdin, "closed", False)
                and not stdin.isatty()):
            raw = stdin.read()
    except Exception:  # noqa: BLE001 - an unreadable stdin means no payload
        raw = ""
    try:
        payload = json.loads(raw) if raw.strip() else None
    except Exception:  # noqa: BLE001
        payload = None

    # 2) opt-in gate: disabled -> no bridge process, no network, no output
    if not _flag_enabled(args.enabled):
        return 0

    # 3) translate, then 4) build the bridge argv (events ride on stdin)
    events = map_hook_payload(args.cli, payload)
    task_id = _hook_task_id(args.cli, payload, events)
    backstop = (not events and isinstance(payload, dict)
                and payload.get("hook_event_name") == "SessionEnd")

    kb = args.kb or (os.environ.get("RAG_LESSONS_KB") or "").strip() or None
    repo = (args.repo
            or (os.environ.get("RAG_LESSONS_REPO") or "").strip() or None)

    argv = [args.python or sys.executable, args.bridge or _default_bridge()]
    if args.enabled is True:
        argv.append("--enabled")
    elif args.enabled is False:
        argv.append("--no-enabled")  # unreachable: the gate above exits first
    if task_id:
        argv += ["--task-id", task_id]
    if kb:
        argv += ["--kb", kb]
    if repo:
        argv += ["--repo", repo]
    argv += ["--timeout", str(args.timeout)]
    if backstop:
        argv.append("--force")
    argv.append("--json")

    # 5) run the bridge; the Codex SessionEnd hook is killed by the CLI after
    # 3 s, so that one case keeps a 2.5 s budget, everyone else gets
    # --timeout + slack. Any failure (timeout, spawn error) exits 0 quietly.
    timeout = (_CODEX_SESSION_END_TIMEOUT
               if backstop and args.cli == "codex"
               else args.timeout + _TIMEOUT_SLACK)
    try:
        result = subprocess.run(argv, input=json.dumps(events),
                                capture_output=True, text=True,
                                timeout=timeout)
    except Exception:  # noqa: BLE001 - the task outcome must not change
        return 0
    # 6) translate the bridge status into the CLI's output format
    return _report(args.cli, result)


def main(argv=None) -> int:
    """Entry point: always returns 0; a collection never fails the task."""
    try:
        args = _build_parser().parse_args(argv)
    except SystemExit:
        return 0  # --help or bad flags: the agent's task must not fail
    try:
        return _run(args)
    except SystemExit:
        return 0
    except Exception:  # noqa: BLE001 - the never-raise guarantee
        return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
