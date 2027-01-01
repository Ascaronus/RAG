"""Error sanitization (RAG-46): no secret value or fragment reaches state,
journal, ack or stdout, while the operation and the reason stay readable.

Synthetic fixtures only - no real tokens, no real hosts.
"""
import json
import subprocess

import pytest

import rag.events as ev
from rag import control
from rag.indexer import scrub_state, state as state_mod, sync
from rag.indexer.sources import gitops
from rag.indexer.state import mark_result
from rag.secrets import scrub_diagnostic, scrub_structure

# synthetic fixtures: the marker stands for a leaked secret value
MARKER = "SYNTHMARKETPLACE-DO-NOT-LEAK-9f3a"
TOKEN_URL = f"https://x-access-token:{MARKER}@github.com/org/repo.git"
FRAGMENTS = ("SYNTH", "DO-NOT-LEAK", "9f3a")


def _assert_no_marker(text: str):
    """The marker and any of its distinctive fragments must be absent."""
    assert MARKER not in text
    for frag in FRAGMENTS:
        assert frag not in text


def _assert_fragment_free_of_secret(text: str, secret: str, min_len: int = 6):
    """Not the secret itself nor any substantial piece of it may survive.

    A cut may only leave the REPLACEMENT text behind: every 6-char window of
    the secret is checked, so a marker straddling the truncation boundary
    cannot pass (RAG-46 item 10).
    """
    assert secret not in text
    for i in range(0, max(len(secret) - min_len + 1, 0)):
        assert secret[i:i + min_len] not in text


# --- rag.secrets: the diagnostic layer -----------------------------------------


def test_scrub_diagnostic_known_values():
    out = scrub_diagnostic(f"clone failed: denied for {MARKER}", [MARKER])
    _assert_no_marker(out)
    assert "***" in out
    assert "clone failed" in out  # the operation stays understandable


def test_scrub_diagnostic_formats():
    cases = [
        (TOKEN_URL, MARKER),  # any-scheme user:pass URL (git echoes it)
        ("postgres://svc:pw-secret-123@db.internal:5432/app", "pw-secret-123"),
        ("Bearer abcdefghijklmnopqrstuvwxyz123456", "qrstuvwxyz123456"),
        ("Basic c3ludGhlOnNlY3JldA98MTIzNA==", "c3ludGhlOnNlY3JldA98MTIzNA"),
        ("Authorization: Bearer tok-synthetic-abcdefghij12345", "abcdefghij12345"),
        ("https://api.example.com/v1?api_key=abcdef123456&x=1", "abcdef123456"),
        ("https://api.example.com/v1?password%3Dsyntheticsecret1", "syntheticsecret1"),
    ]
    for text, secret in cases:
        out = scrub_diagnostic(text)
        assert secret not in out, f"secret survived: {text!r} -> {out!r}"


def test_scrub_diagnostic_plain_text_untouched():
    text = "git fetch: exit 128: repository not found (reason stays readable)"
    assert scrub_diagnostic(text) == text


def test_scrub_diagnostic_encoded_query_param():
    # review M-1: decoding must not run before the format recognition - the
    # raw form `abc%20tok...` matches the query-parameter pattern, while the
    # decoded `abc tok...` stops matching (a space is outside the value class)
    out = scrub_diagnostic("https://api.example.com/v1?api_key=abc%20tok1234567890")
    assert "tok1234567890" not in out
    assert "[REDACTED]" in out


def test_scrub_diagnostic_encoded_userinfo():
    # review M-1: `%40` decodes to the `@` that ends the userinfo match early
    # (only the password HEAD would be masked), `%2F` decodes to a `/` no
    # pattern class allows (nothing matches, the password leaks whole)
    secret = "SYNTHPASS-DO-NOT-LEAK-4b7c"
    for text in (
        f"https://user:p%40ss{secret}@host.example/x.git",
        f"https://user:pa%2Fss{secret}@host.example/x.git",
        f"ssh://user:pa%3A{secret}@host.example/repo",
    ):
        out = scrub_diagnostic(text)
        assert secret not in out, f"secret survived: {text!r} -> {out!r}"
        for frag in ("SYNTHPASS", "4b7c"):
            assert frag not in out


def test_scrub_diagnostic_known_value_percent_sequence():
    # review L-1: a known value carrying a literal `%XX` is only found in the
    # RAW form (before decoding); a known value in its decoded form is only
    # found AFTER decoding - both passes must run the known-value masking
    raw_secret = "SYNTH%41VALUE9f3a"
    out = scrub_diagnostic(f"clone failed: denied {raw_secret}", [raw_secret])
    assert raw_secret not in out and "SYNTH" not in out
    out = scrub_diagnostic("clone failed: denied SYNTH%41VALUE9f3a",
                           ["SYNTHAVALUE9f3a"])
    assert "SYNTHAVALUE9f3a" not in out and "SYNTH" not in out


def test_scrub_diagnostic_uppercase_scheme_short_password():
    # review L-2: an upper-case scheme and a short password (the DSN fallback
    # needs >= 6 chars): the userinfo pattern is case-insensitive
    out = scrub_diagnostic("HTTPS://user:ab12SYNTH@host.example/x.git")
    assert "SYNTH" not in out
    assert "[REDACTED]" in out


def test_scrub_structure_nested_values():
    event = {
        "type": "error",
        "message": f"boom {MARKER}",
        "detail": {"error": f"nested {MARKER}", "code": 500},
        "items": [f"list {MARKER}", 42, None],
    }
    out = scrub_structure(event, [MARKER])
    _assert_no_marker(json.dumps(out, ensure_ascii=False))
    assert out["detail"]["code"] == 500
    assert out["items"][1] == 42 and out["items"][2] is None
    assert out["type"] == "error"  # keys and non-strings survive


def test_safe_message_truncates_after_scrubbing(monkeypatch):
    # a KNOWN-VALUE secret of an unknown format straddling the 300-char
    # boundary: truncate-then-scrub would cut it and leave the piece behind,
    # scrub-then-truncate replaces the whole value first (RAG-46 item 10)
    secret = "SYNTHETIC-UNKNOWN-FORMAT-VALUE-9f3a"
    monkeypatch.setattr(sync.settings, "GITHUB_TOKEN", secret)
    raw = "x" * 283 + " " + secret + " tail"  # secret starts at raw pos 298
    msg = sync._safe_message(RuntimeError(raw))
    assert len(msg) <= 300
    _assert_fragment_free_of_secret(msg, secret)


def test_safe_message_scrubs_format_secret_before_the_cut():
    # a format-shaped secret (ghp_...) is recognized even without the caller
    # knowing it; a space separates it from the filler so the lookbehind of
    # the format pattern sees a boundary
    secret = "ghp_" + "A1b2C3d4E5f6G7h8I9j0" * 6
    raw = "x" * 270 + " " + secret + " tail"
    msg = sync._safe_message(RuntimeError(raw))
    assert len(msg) <= 300
    _assert_fragment_free_of_secret(msg, secret)
    assert "[REDACTED]" in msg


# --- gitops: safe git errors ----------------------------------------------------


def _fake_run(result=None, raises=None):
    def run(cmd, **kwargs):
        if raises is not None:
            raise raises
        return result
    return run


def test_git_failure_drops_args_and_scrubs_stderr(tmp_path, monkeypatch):
    monkeypatch.setattr(gitops, "GITHUB_TOKEN", MARKER)
    stderr = (f"fatal: unable to access '{TOKEN_URL}':\n"
              f"Authentication failed for '{MARKER}'\n")
    monkeypatch.setattr(
        subprocess, "run",
        _fake_run(result=subprocess.CompletedProcess([], 1, "", stderr)))
    with pytest.raises(RuntimeError) as ei:
        gitops.git(tmp_path, "clone", "--depth", "50", TOKEN_URL,
                   str(tmp_path / "repo"))
    text = str(ei.value)
    _assert_no_marker(text)
    assert TOKEN_URL not in text
    assert "clone" in text and "exit 1" in text  # operation + exit code stay
    assert "Authentication failed" in text       # the reason stays readable


def test_git_timeout_does_not_leak_the_command(tmp_path, monkeypatch):
    monkeypatch.setattr(gitops, "GITHUB_TOKEN", MARKER)
    monkeypatch.setattr(
        subprocess, "run",
        _fake_run(raises=subprocess.TimeoutExpired(
            cmd=["git", "clone", TOKEN_URL], timeout=600)))
    with pytest.raises(RuntimeError) as ei:
        gitops.git(tmp_path, "clone", TOKEN_URL, str(tmp_path / "repo"))
    text = str(ei.value)
    _assert_no_marker(text)
    assert TOKEN_URL not in text
    assert "clone" in text and "timed out" in text
    # the original exception (whose repr carries the command) is not chained
    assert ei.value.__cause__ is None
    assert ei.value.__suppress_context__ is True


def test_git_launch_error_is_safe(tmp_path, monkeypatch):
    monkeypatch.setattr(gitops, "GITHUB_TOKEN", MARKER)
    monkeypatch.setattr(subprocess, "run", _fake_run(raises=OSError(2, "No such file")))
    with pytest.raises(RuntimeError) as ei:
        gitops.git(tmp_path, "fetch", "origin")
    assert "fetch" in str(ei.value) and "cannot start" in str(ei.value)


def test_git_bytes_failure_is_safe(tmp_path, monkeypatch):
    monkeypatch.setattr(gitops, "GITHUB_TOKEN", MARKER)
    stderr = f"fatal: bad object {MARKER}".encode()
    monkeypatch.setattr(
        subprocess, "run",
        _fake_run(result=subprocess.CompletedProcess([], 128, b"", stderr)))
    with pytest.raises(RuntimeError) as ei:
        gitops.git_bytes(tmp_path, "show", "HEAD:x.py")
    text = str(ei.value)
    _assert_no_marker(text)
    assert "show" in text and "exit 128" in text


def test_git_decode_error_is_safe(tmp_path, monkeypatch):
    # review L-8: the text=True decode failure carries the offending output
    # (which may hold the token URL) in its own str(); the caught message must
    # keep only the operation, with no command and no chained exception
    monkeypatch.setattr(gitops, "GITHUB_TOKEN", MARKER)
    monkeypatch.setattr(
        subprocess, "run",
        _fake_run(raises=UnicodeDecodeError(
            "utf-8", TOKEN_URL.encode() + b"\xff", 0, 1, "invalid start byte")))
    with pytest.raises(RuntimeError) as ei:
        gitops.git(tmp_path, "clone", TOKEN_URL, str(tmp_path / "repo"))
    text = str(ei.value)
    _assert_no_marker(text)
    assert TOKEN_URL not in text
    assert "clone" in text and "UTF-8" in text
    assert ei.value.__cause__ is None
    assert ei.value.__suppress_context__ is True


def test_git_multiline_stderr_network_error_is_safe(tmp_path, monkeypatch):
    # a network failure with a multiline stderr: the token URL on its own
    # line and the reason spread over several lines (RAG-46 item 11)
    monkeypatch.setattr(gitops, "GITHUB_TOKEN", MARKER)
    stderr = (f"Cloning into 'repo'...\n"
              f"fatal: unable to access '{TOKEN_URL}':\n"
              f"Could not resolve host: github.com\n"
              f"error: RPC failed; curl 92 HTTP/2 stream 0 not closed\n")
    monkeypatch.setattr(
        subprocess, "run",
        _fake_run(result=subprocess.CompletedProcess([], 128, "", stderr)))
    with pytest.raises(RuntimeError) as ei:
        gitops.git(tmp_path, "clone", TOKEN_URL, str(tmp_path / "repo"))
    text = str(ei.value)
    _assert_no_marker(text)
    assert TOKEN_URL not in text
    # the operation and the network reason stay readable
    assert "clone" in text and "Could not resolve host" in text


def test_git_error_traceback_carries_no_secret(tmp_path, monkeypatch):
    # the formatted traceback (what an uncaught error would print into the
    # container log / Docker logs) must not carry the marker either
    import traceback

    monkeypatch.setattr(gitops, "GITHUB_TOKEN", MARKER)
    monkeypatch.setattr(
        subprocess, "run",
        _fake_run(result=subprocess.CompletedProcess(
            [], 1, "", f"fatal: access denied for '{TOKEN_URL}'")))
    tb = ""
    try:
        gitops.git(tmp_path, "clone", TOKEN_URL, "d")
    except RuntimeError as e:
        tb = "".join(traceback.format_exception(type(e), e, e.__traceback__))
    assert tb
    _assert_no_marker(tb)
    assert "RuntimeError" in tb  # the failure type stays visible


def test_is_ancestor_failure_is_false_not_a_leak(tmp_path, monkeypatch):
    monkeypatch.setattr(
        subprocess, "run",
        _fake_run(raises=subprocess.TimeoutExpired(cmd=["git"], timeout=60)))
    assert gitops.is_ancestor(tmp_path, "a", "b") is False


# --- sync: one safe message for every sink ---------------------------------------


def test_git_sync_failure_sanitized_in_all_sinks(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(sync.settings, "GITHUB_TOKEN", MARKER)
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path / "events")
    monkeypatch.setattr(sync, "save_state", lambda state: None)

    def boom(slug):
        raise RuntimeError(f"clone {TOKEN_URL} failed: network down")

    monkeypatch.setattr(sync, "sync_repo", boom)
    state: dict = {}
    sync.sync_repo_index(plan=object(), state=state, slug="org/repo")

    out = capsys.readouterr().out
    _assert_no_marker(out)
    assert "org/repo" in out and "git:" in out  # the operation stays clear
    st = state["org/repo"]
    assert st["freshness"]["last_attempt_result"] == "error"
    _assert_no_marker(st["freshness"]["last_attempt_error"])
    _assert_no_marker(json.dumps(state))
    journal = ev.read_events("indexing")
    assert journal and journal[0]["operation"] == "git_sync"
    _assert_no_marker(journal[0]["message"])


def test_source_sync_failure_sanitized(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path / "events")
    monkeypatch.setattr(sync, "save_state", lambda state: None)

    class Src:
        name = "youtrack"
        slug = "host.example"

        def sync(self):
            raise RuntimeError("401 Unauthorized: token rejected (scope leak)")

        def documents(self):
            return iter(())

    state: dict = {}
    sync.sync_source_index(plan=object(), state=state, src=Src())
    key = "youtrack:host.example"
    _assert_no_marker(capsys.readouterr().out)
    _assert_no_marker(json.dumps(state))
    assert state[key]["freshness"]["last_attempt_result"] == "error"


def test_documents_interrupted_sanitized(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path / "events")
    monkeypatch.setattr(sync, "save_state", lambda state: None)

    class Src:
        name = "kiwi"
        slug = "tcms"

        def sync(self):
            pass

        def documents(self):
            raise RuntimeError("stream reset by peer")
            yield  # pragma: no cover - makes this a generator

    state: dict = {}
    sync.sync_source_index(plan=object(), state=state, src=Src())
    _assert_no_marker(capsys.readouterr().out)
    fr = state["kiwi:tcms"]["freshness"]
    assert fr["last_attempt_result"] == "partial"
    _assert_no_marker(fr["last_attempt_error"])


def test_safe_message_never_reprints_the_exception_chain():
    try:
        try:
            raise ValueError(f"inner {MARKER}")
        except ValueError as inner:
            raise RuntimeError(f"outer {TOKEN_URL}") from inner
    except RuntimeError as e:
        msg = sync._safe_message(e)
    _assert_no_marker(msg)
    assert "outer" in msg  # the operation of the outer failure stays


# --- state: error records are sanitized before the save --------------------------


def test_mark_result_sanitizes_the_error_text():
    state: dict = {}
    mark_result(state, "org/repo", "error", f"sync {TOKEN_URL} failed")
    err = state["org/repo"]["freshness"]["last_attempt_error"]
    _assert_no_marker(err)
    assert err


def test_mark_result_plain_error_unchanged():
    state: dict = {}
    mark_result(state, "s", "error", "boom")
    assert state["s"]["freshness"]["last_attempt_error"] == "boom"


# --- events: every field is filtered before the JSONL write -----------------------


def test_append_event_scrubs_every_field(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path)
    ev.append_event("indexing", {
        "type": "error",
        "message": f"boom {TOKEN_URL}",
        "error": "postgres://svc:pw-secret-123@db.internal/app",
        "url": f"https://api.example.com/v1?token=abcdef123456",
        "nested": {"detail": TOKEN_URL, "code": 500},
        "count": 3,
    })
    line = next(tmp_path.glob("indexing-*.jsonl")).read_text(encoding="utf-8")
    _assert_no_marker(line)
    assert "pw-secret-123" not in line
    assert "abcdef123456" not in line
    assert '"code": 500' in line and '"count": 3' in line  # data survives


def test_append_event_api_stream_filtered_too(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path)
    ev.append_event("api", {"type": "error", "message": f"embed {TOKEN_URL}"})
    line = next(tmp_path.glob("api-*.jsonl")).read_text(encoding="utf-8")
    _assert_no_marker(line)


# --- control: ack.json never carries a raw error ----------------------------------


def test_write_ack_sanitizes_and_read_ack_protects_legacy(tmp_path, monkeypatch):
    monkeypatch.setattr(control, "CONTROL_DIR", tmp_path)
    control.write_ack({"command_id": "c1"}, "error", f"cycle failed {TOKEN_URL}")
    ack = json.loads((tmp_path / "ack.json").read_text(encoding="utf-8"))
    _assert_no_marker(ack["message"])
    # an ack written by an older version is sanitized on read
    (tmp_path / "ack.json").write_text(json.dumps({
        "command_id": "c0", "result": "error",
        "message": f"old failure {TOKEN_URL}", "finished_at": "2026-01-01T00:00:00Z",
    }), encoding="utf-8")
    got = control.read_ack()
    _assert_no_marker(got["message"])


# --- the cleanup tool for data written before the fix ------------------------------


def _make_dirty_state(repos):
    # the leaked values are FORMAT-shaped (a token URL): the cleanup tool has
    # no way to know past secret VALUES, it heals what the shared formats catch.
    # A per-worker state file is written too: the tool must cover the
    # distributed layout (state.json + state.<worker>.json) in one run
    entry = {
        "commit": "abc123def",
        "files": {"a.py": {"hash": "h1" * 16, "ids": ["1", "2"]}},
        "failed": {"b.py": {"count": 2, "last_error": f"embed {TOKEN_URL}"}},
        "stats": {"documents": 1},
        "freshness": {
            "last_attempt_at": "2026-12-31T00:00:00Z",
            "last_attempt_result": "error",
            "last_attempt_error": f"sync {TOKEN_URL} failed",
            "last_success_at": None,
        },
    }
    (repos / "state.json").write_text(json.dumps({"org/repo": entry}),
                                      encoding="utf-8")
    worker = dict(entry, commit="fff0001")  # the worker's own commit value
    (repos / "state.w1.json").write_text(json.dumps({"org/repo": worker}),
                                         encoding="utf-8")


def test_scrub_state_tool_heals_written_data(tmp_path, monkeypatch, capsys):
    repos = tmp_path / "repos"
    repos.mkdir()
    monkeypatch.setattr(state_mod, "REPOS_DIR", repos)
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path / "events")
    monkeypatch.setattr(control, "CONTROL_DIR", tmp_path / "control")
    _make_dirty_state(repos)
    # a dirty events file and a dirty ack
    (tmp_path / "events").mkdir()
    (tmp_path / "events" / "indexing-20270101.jsonl").write_text(json.dumps({
        "type": "error", "message": f"old {TOKEN_URL}", "ts": "2027-01-01T00:00:00Z",
    }) + "\n", encoding="utf-8")
    (tmp_path / "control").mkdir()
    (tmp_path / "control" / "ack.json").write_text(json.dumps({
        "command_id": "c0", "result": "error", "message": f"legacy {TOKEN_URL} denied",
    }), encoding="utf-8")

    assert scrub_state.main([]) == 0
    report = capsys.readouterr().out
    assert "record(s) changed" in report

    data = json.loads((repos / "state.json").read_text(encoding="utf-8"))
    rec = data["org/repo"]
    # indexing state preserved: ids, hashes, commit, stats untouched
    assert rec["commit"] == "abc123def"
    assert rec["files"]["a.py"]["hash"] == "h1" * 16
    assert rec["files"]["a.py"]["ids"] == ["1", "2"]
    assert rec["stats"]["documents"] == 1
    assert rec["freshness"]["last_attempt_result"] == "error"
    _assert_no_marker(json.dumps(data))
    assert "sync" in rec["freshness"]["last_attempt_error"]  # reason readable
    # the per-worker state is healed too, its own indexing data preserved
    wdata = json.loads((repos / "state.w1.json").read_text(encoding="utf-8"))
    wrec = wdata["org/repo"]
    assert wrec["commit"] == "fff0001"
    assert wrec["files"]["a.py"]["ids"] == ["1", "2"]
    _assert_no_marker(json.dumps(wdata))
    line = (tmp_path / "events" / "indexing-20270101.jsonl").read_text(encoding="utf-8")
    _assert_no_marker(line)
    ack = json.loads((tmp_path / "control" / "ack.json").read_text(encoding="utf-8"))
    _assert_no_marker(ack["message"])

    # re-run: idempotent, nothing changed, valid JSON everywhere
    scrub_state.main([])
    report2 = capsys.readouterr().out
    assert "0 record(s) changed" in report2 or "0/1 line(s) changed" in report2
    json.loads((repos / "state.json").read_text(encoding="utf-8"))


def test_scrub_state_tool_dry_run_and_archives(tmp_path, monkeypatch, capsys):
    import os
    import time

    repos = tmp_path / "repos"
    repos.mkdir()
    monkeypatch.setattr(state_mod, "REPOS_DIR", repos)
    monkeypatch.setattr(ev, "EVENTS_DIR", tmp_path / "events")
    monkeypatch.setattr(control, "CONTROL_DIR", tmp_path / "control")
    _make_dirty_state(repos)
    events_dir = tmp_path / "events"
    events_dir.mkdir()
    archive = events_dir / "indexing-20260101.jsonl"
    archive.write_text(json.dumps({"type": "error", "message": TOKEN_URL}) + "\n",
                       encoding="utf-8")
    past = time.time() - 30 * 86400
    os.utime(archive, (past, past))

    # dry-run: reports, writes nothing
    scrub_state.main(["--dry-run"])
    out1 = capsys.readouterr().out
    assert out1
    raw = (repos / "state.json").read_text(encoding="utf-8")
    assert MARKER in raw  # untouched
    # the archive is left to the retention prune by default...
    assert "archive" in out1
    assert MARKER in archive.read_text(encoding="utf-8")
    # ...and only scrubbed with the explicit flag
    scrub_state.main(["--include-archives"])
    capsys.readouterr()
    _assert_no_marker(archive.read_text(encoding="utf-8"))
    json.loads(archive.read_text(encoding="utf-8"))


def test_scrub_jsonl_keeps_u2028_records(tmp_path):
    # review L-3: U+2028 inside a string field must not split one valid record
    # into two torn lines (json.dumps(ensure_ascii=False) prints the character
    # literally; splitlines() would cut inside the JSON string)
    path = tmp_path / "api-20270101.jsonl"
    event = {"type": "search", "query": "line\u2028separator",
             "message": f"boom {TOKEN_URL}"}
    path.write_text(json.dumps(event, ensure_ascii=False) + "\n", encoding="utf-8")
    changed, total = scrub_state.scrub_jsonl_file(path, dry_run=False)
    assert total == 1 and changed == 1
    text = path.read_text(encoding="utf-8")
    assert text.count("\n") == 1  # exactly one line, the record was not split
    ev = json.loads(text)  # the whole file is one valid JSON record
    _assert_no_marker(ev["message"])
    assert ev["query"] == "line\u2028separator"  # the exotic character survives
    # idempotent: a second pass reports no change
    changed2, _ = scrub_state.scrub_jsonl_file(path, dry_run=False)
    assert changed2 == 0


def test_scrub_jsonl_keeps_torn_lines(tmp_path):
    # review L-8: a torn line (a crash mid-write) is kept byte-for-byte:
    # rewriting it could hide the damage and the reader skips it anyway; the
    # valid record next to it is still sanitized, no extra newline is added
    path = tmp_path / "api-20270101.jsonl"
    good = json.dumps({"type": "search", "message": f"ok {TOKEN_URL}"},
                      ensure_ascii=False)
    path.write_text(good + "\n" + '{"type": "search", "message": "torn',
                    encoding="utf-8")
    changed, total = scrub_state.scrub_jsonl_file(path, dry_run=False)
    assert changed == 1 and total == 2
    lines = path.read_text(encoding="utf-8").split("\n")
    assert len(lines) == 2
    _assert_no_marker(lines[0])
    assert json.loads(lines[0])["type"] == "search"  # the valid record stays valid
    assert lines[1] == '{"type": "search", "message": "torn'  # torn: untouched
