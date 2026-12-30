"""Client-side lesson collector: schema, scrubbing, queue, delivery.

Covers the agent-side event collector of the Python SDK: the schema v1
allowlist (unknown/missing/invalid fields, duplicates, no-useful-data, the
size cap), the deterministic scrubbing (secret formats and e-mails out,
placeholders kept), the bounded persistent queue (restart survival, corrupt
file reset, TTL expiry -- on load AND at flush time, overflow), the delivery
rules (one lesson per task, chronological assembly, the honest no-fix
solution, late-event revisions, backoff/exhaustion and retry_exhausted), the
never-raise guarantee, the lock-free delivery (a blocked save_lesson never
blocks stats/record of other threads), the recall/report helpers (including
the report scrubbing) and the RagClient.report_lesson_feedback body. The
network is never touched: the collector talks to fake clients, the SDK test
stubs the transport.
"""
import hashlib
import importlib.util
import json
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path


# The SDK modules are standalone files (not an installed package): load them by
# path so the tests exercise the shipped modules themselves (the same pattern
# as tests/test_lessons_mcp.py).
def _load_sdk_module(name, filename):
    path = (Path(__file__).resolve().parents[1] / "sdk" / "python"
            / filename)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


collector = _load_sdk_module("rag_lessons_collector_under_test",
                             "rag_lessons_collector.py")
rag_client = _load_sdk_module("rag_client_feedback_under_test",
                              "rag_client.py")

LessonCollector = collector.LessonCollector

# Fake secret-shaped values, assembled at runtime so no literal secret shape
# is committed (the same trick as tests/test_secrets.py).
_SECRET_TAIL = "A1b2C3d4E5f6G7h8I9j0"
_FAKE_TOKEN = "gh" + "p_" + _SECRET_TAIL
_FAKE_EMAIL = "ops@example.com"


# ---------------- fakes ---------------------------------------------------------

class FakeClient:
    """A stub client: records the calls, the behaviour is configurable."""

    def __init__(self):
        self.save_calls = []
        self.search_calls = []
        self.feedback_calls = []
        self.save_mode = "ok"        # "ok" | "raise" | "not_ok"
        self.search_error = None

    def save_lesson(self, **kwargs):
        self.save_calls.append(kwargs)
        if self.save_mode == "raise":
            raise RuntimeError("api down")
        if self.save_mode == "not_ok":
            return {"ok": False, "error": "rejected by the server"}
        return {"ok": True, "id": "les-1", "status": "draft"}

    def search_lessons(self, query, **kwargs):
        self.search_calls.append((query, kwargs))
        if self.search_error is not None:
            raise self.search_error
        return {"ok": True, "query": query, "results": []}

    def report_lesson_feedback(self, lesson_id, outcome, *, note=None,
                               agent=None):
        self.feedback_calls.append((lesson_id, outcome, note, agent))
        return {"ok": True, "id": lesson_id, "outcome": outcome}


class BareClient:
    """Only the two collector-facing methods: no feedback at all."""

    def save_lesson(self, **kwargs):
        return {"ok": True}

    def search_lessons(self, query, **kwargs):
        return {"ok": True, "results": []}


class ExplodingClient:
    """Every method raises; the collector must not propagate anything."""

    def save_lesson(self, **kwargs):
        raise RuntimeError("save exploded")

    def search_lessons(self, query, **kwargs):
        raise RuntimeError("search exploded")

    def report_lesson_feedback(self, *args, **kwargs):
        raise RuntimeError("feedback exploded")


# ---------------- helpers -------------------------------------------------------

def _event(**overrides):
    """A valid task_failure event with sensible defaults."""
    event = {
        "event_id": "ev-1",
        "kind": "task_failure",
        "task_id": "task-1",
        "action": "reproduce the failure",
    }
    event.update(overrides)
    return event


def _queue_data(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ---------------- 0) the module constants ----------------------------------------

def test_module_constants():
    assert collector.SCHEMA_VERSION == 1
    assert collector.EVENT_KINDS == ("task_end", "task_failure", "attempt",
                                     "fix", "test_run")
    assert collector.OUTCOMES == ("success", "error", "unverified")
    assert collector.MAX_EVENT_BYTES == 16384


# ---------------- 1) the event schema ---------------------------------------------

def test_record_accepts_a_valid_event():
    client = FakeClient()
    c = LessonCollector(client, enabled=True)
    assert c.record(_event(error="lock timeout")) == (True, "accepted")
    stats = c.stats()
    assert stats["accepted"] == 1
    assert stats["pending"] == 1
    assert stats["queue"] == "memory"
    # the optional ts got the default: now, UTC, +00:00
    assert stats["last_error"] == ""


def test_record_rejects_an_unknown_field():
    c = LessonCollector(FakeClient(), enabled=True)
    assert c.record(_event(bogus="x")) == (False, "unknown field: bogus")


def test_record_rejects_a_missing_required_field():
    c = LessonCollector(FakeClient(), enabled=True)
    for name in ("event_id", "kind", "task_id"):
        event = _event(error="x")
        del event[name]
        assert c.record(event) == (False, f"missing required field: {name}")


def test_record_rejects_an_invalid_kind():
    c = LessonCollector(FakeClient(), enabled=True)
    assert c.record(_event(kind="bogus", error="x")) == \
        (False, "invalid kind: bogus")


def test_record_rejects_invalid_ids():
    c = LessonCollector(FakeClient(), enabled=True)
    assert c.record(_event(event_id="", error="x")) == \
        (False, "invalid event_id")
    assert c.record(_event(event_id=123, error="x")) == \
        (False, "invalid event_id")
    assert c.record(_event(task_id="", error="x")) == (False, "invalid task_id")


def test_record_rejects_a_duplicate_event_id():
    client = FakeClient()
    c = LessonCollector(client, enabled=True)
    assert c.record(_event(error="x")) == (True, "accepted")
    assert c.record(_event(error="y", title="a different content")) == \
        (False, "duplicate event")
    assert c.stats()["duplicates"] == 1
    assert c.stats()["pending"] == 1


def test_record_rejects_an_event_without_useful_data():
    c = LessonCollector(FakeClient(), enabled=True)
    # only the required fields: the kind alone is not data
    assert c.record({"event_id": "ev-bare", "kind": "task_failure",
                     "task_id": "task-1"}) == (False, "no useful data")


def test_record_rejects_oversized_or_wrongly_typed_fields():
    c = LessonCollector(FakeClient(), enabled=True)
    assert c.record(_event(title="x" * 301, error="e")) == \
        (False, "invalid field: title")
    assert c.record(_event(goal="g" * 2001, error="e")) == \
        (False, "invalid field: goal")
    assert c.record(_event(ts="x" * 41, error="e")) == \
        (False, "invalid field: ts")
    assert c.record(_event(passed="yes", error="e")) == \
        (False, "invalid field: passed")
    assert c.record(_event(outcome="bogus", error="e")) == \
        (False, "invalid field: outcome")
    assert c.record(_event(links=["l" * 501], error="e")) == \
        (False, "invalid field: links")
    assert c.record(_event(links=[f"l{i}" for i in range(21)], error="e")) == \
        (False, "invalid field: links")
    assert c.record(_event(tags=["t" * 51], error="e")) == \
        (False, "invalid field: tags")
    assert c.record(_event(links="not-a-list", error="e")) == \
        (False, "invalid field: links")


def test_record_rejects_an_oversized_event():
    c = LessonCollector(FakeClient(), enabled=True)
    # every field valid on its own, but the serialized event exceeds 16 KiB
    event = _event(
        goal="g" * 2000, repro="r" * 2000, error="e" * 2000,
        action="a" * 2000, fix="f" * 2000,
        tests_before="b" * 2000, tests_after="a" * 2000,
        links=[f"link-{i}-" + "x" * 480 for i in range(20)],
        tags=[f"tag-{i}" for i in range(20)],
    )
    assert c.record(event) == (False, "event too large")
    assert c.stats()["pending"] == 0


# ---------------- 2) the scrubbing -------------------------------------------------

def test_scrubbing_before_queue_and_send(tmp_path):
    client = FakeClient()
    queue_path = tmp_path / "queue.json"
    c = LessonCollector(client, enabled=True, queue_path=str(queue_path),
                        kb="kb-x")
    c.record(_event(kind="task_failure",
                    error=f"failed with {_FAKE_TOKEN} and {_FAKE_EMAIL}",
                    action=f"ask {_FAKE_EMAIL} for the token"))
    # nothing delivered yet (no task_end), but the queue file is already safe
    raw = queue_path.read_text(encoding="utf-8")
    assert _SECRET_TAIL not in raw
    assert "ops@example.com" not in raw
    assert "[REDACTED]" in raw
    c.record({"event_id": "ev-end", "kind": "task_end", "task_id": "task-1",
              "outcome": "success", "title": "done"})
    assert len(client.save_calls) == 1
    # and the delivered payload is scrubbed the same way
    dumped = json.dumps(client.save_calls[0])
    assert _SECRET_TAIL not in dumped
    assert "ops@example.com" not in dumped
    payload = client.save_calls[0]
    assert "[REDACTED]" in payload["context"]
    assert "[REDACTED]" in payload["mistakes"]


def test_scrub_text_covers_the_key_formats():
    # fake values assembled at runtime: no literal secret shape is committed
    samples = [
        "gh" + "p_" + _SECRET_TAIL,
        "github" + "_pat_" + _SECRET_TAIL,
        "sk-" + _SECRET_TAIL,
        "xapp-" + _SECRET_TAIL + _SECRET_TAIL,
        "AKIA" + "IOSFODNN7EXAMPLE",
        "Bearer " + _SECRET_TAIL + _SECRET_TAIL + _SECRET_TAIL,
        "postgres://user:" + _SECRET_TAIL + "@db.example.com/app",
        "curl -u admin:" + _SECRET_TAIL,
        "password = " + _SECRET_TAIL + "1",
    ]
    for sample in samples:
        scrubbed = collector.scrub_text(sample)
        assert _SECRET_TAIL not in scrubbed, sample
        assert "[REDACTED]" in scrubbed, sample
    # e-mail addresses go too
    assert "user@example.com" not in \
        collector.scrub_text("write to user@example.com please")


def test_scrub_text_keeps_placeholders():
    kept = collector.scrub_text("password = changeme <token> ${API_KEY}")
    assert "changeme" in kept
    assert "<token>" in kept
    assert "${API_KEY}" in kept


# ---------------- 3) the disabled collector ----------------------------------------

def test_disabled_collector_does_not_collect(monkeypatch):
    monkeypatch.delenv("RAG_LESSONS_COLLECTOR_ENABLED", raising=False)
    monkeypatch.delenv("RAG_LESSONS_QUEUE", raising=False)
    client = FakeClient()
    c = LessonCollector(client)  # the default is disabled
    assert c.record(_event(error="x")) == (False, "collector disabled")
    assert c.stats()["pending"] == 0
    # flush is a no-op while disabled
    assert c.flush() == {"delivered": 0, "errors": 0, "pending": 0,
                         "exhausted": 0}
    assert client.save_calls == []
    # recall works regardless of the flag (an explicit agent call)
    assert c.recall("query")["ok"] is True
    assert c.stats()["recalled"] == 1


def test_env_and_explicit_flag(monkeypatch):
    monkeypatch.setenv("RAG_LESSONS_COLLECTOR_ENABLED", "yes")
    assert LessonCollector(FakeClient()).stats()["enabled"] is True
    # an explicit flag wins over the environment
    c = LessonCollector(FakeClient(), enabled=False)
    assert c.stats()["enabled"] is False
    assert c.record(_event(error="x")) == (False, "collector disabled")
    monkeypatch.delenv("RAG_LESSONS_COLLECTOR_ENABLED")
    monkeypatch.setenv("RAG_LESSONS_QUEUE", "/tmp/does-not-matter.json")
    assert LessonCollector(FakeClient(), enabled=False).stats()["enabled"] \
        is False


def test_queue_path_from_env(monkeypatch, tmp_path):
    path = tmp_path / "from-env.json"
    monkeypatch.setenv("RAG_LESSONS_QUEUE", str(path))
    c = LessonCollector(FakeClient(), enabled=True)
    assert c.stats()["queue"] == "file"
    assert c.stats()["queue_path"] == str(path)


# ---------------- 4) the persistence ------------------------------------------------

def test_queue_survives_a_restart(tmp_path):
    client = FakeClient()
    queue_path = str(tmp_path / "queue.json")
    c = LessonCollector(client, enabled=True, queue_path=queue_path)
    assert c.record(_event(kind="task_failure", error="boom")) == \
        (True, "accepted")
    c.close()
    # a new instance sees the queued event and the counters (restart)
    c2 = LessonCollector(FakeClient(), enabled=True, queue_path=queue_path)
    stats = c2.stats()
    assert stats["pending"] == 1
    assert stats["queue_reset"] == 0
    assert stats["accepted"] == 1
    # the event is still not deliverable (no task_end)
    assert c2.flush() == {"delivered": 0, "errors": 0, "pending": 1,
                          "exhausted": 0}


def test_corrupt_queue_file_is_a_clean_start(tmp_path):
    queue_path = tmp_path / "queue.json"
    queue_path.write_text("{not json at all", encoding="utf-8")
    c = LessonCollector(FakeClient(), enabled=True,
                        queue_path=str(queue_path))
    stats = c.stats()
    assert stats["pending"] == 0
    assert stats["queue_reset"] == 1
    assert stats["last_error"]
    # the collector keeps working after the reset
    assert c.record(_event(error="x")) == (True, "accepted")


# ---------------- 5) the TTL ---------------------------------------------------------

def test_old_events_expire_on_load(tmp_path):
    queue_path = tmp_path / "queue.json"
    old_ts = "2020-01-01T00:00:00+00:00"
    data = {
        "version": 1,
        "events": {"ev-old": {"event_id": "ev-old", "kind": "task_failure",
                              "task_id": "task-1", "error": "old",
                              "ts": old_ts, "_queued_at": old_ts}},
        "exhausted": {}, "delivered": {}, "attempts": {}, "next_retry": {},
        "stats": {},
    }
    queue_path.write_text(json.dumps(data), encoding="utf-8")
    c = LessonCollector(FakeClient(), enabled=True, event_ttl_seconds=60,
                        queue_path=str(queue_path))
    stats = c.stats()
    assert stats["pending"] == 0
    assert stats["expired"] == 1


def test_flush_expires_old_events_without_a_restart(monkeypatch):
    # the TTL sweep also runs at claim time (inside flush): an event that
    # went stale while the process keeps running is dropped without a reload
    client = FakeClient()
    c = LessonCollector(client, enabled=True, event_ttl_seconds=60)
    assert c.record(_event(error="boom")) == (True, "accepted")
    assert c.stats()["pending"] == 1
    assert client.save_calls == []  # no task_end: nothing deliverable yet
    # advance the collector's own clock past the TTL
    future = datetime.now(timezone.utc) + timedelta(seconds=120)
    monkeypatch.setattr(collector, "_now", lambda: future)
    result = c.flush(force=True)
    # the expired event was dropped BEFORE any group was claimed
    assert result == {"delivered": 0, "errors": 0, "pending": 0,
                      "exhausted": 0}
    assert client.save_calls == []  # the expired group was never delivered
    stats = c.stats()
    assert stats["expired"] == 1
    assert stats["pending"] == 0
    assert stats["delivery_errors"] == 0


# ---------------- 6) the overflow -----------------------------------------------------

def test_overflow_drops_the_oldest(tmp_path):
    queue_path = tmp_path / "queue.json"
    c = LessonCollector(FakeClient(), enabled=True, max_events=2,
                        queue_path=str(queue_path))
    for i in range(3):
        assert c.record(_event(event_id=f"ev-{i}", kind="task_failure",
                               error=f"boom {i}")) == (True, "accepted")
    stats = c.stats()
    assert stats["pending"] == 2
    assert stats["overflow_dropped"] == 1
    # the oldest event is the one gone
    assert sorted(_queue_data(queue_path)["events"]) == ["ev-1", "ev-2"]


# ---------------- 7) the happy-path delivery -------------------------------------------

def test_flush_delivers_one_lesson_per_task():
    client = FakeClient()
    c = LessonCollector(client, enabled=True, kb="kb-x", repo="org/app",
                        author="agent-1")
    events = [
        {"event_id": "s-1", "kind": "task_failure", "task_id": "task-9",
         "error": "timeout after 30s", "action": "run the suite"},
        {"event_id": "s-2", "kind": "attempt", "task_id": "task-9",
         "action": "raise the timeout", "error": "still timing out"},
        {"event_id": "s-3", "kind": "fix", "task_id": "task-9",
         "fix": "move the retry into a helper with backoff"},
        {"event_id": "s-4", "kind": "test_run", "task_id": "task-9",
         "run_id": "run-1", "tests_before": "3 failed",
         "tests_after": "0 failed", "passed": False},
        {"event_id": "s-5", "kind": "test_run", "task_id": "task-9",
         "run_id": "run-2", "tests_before": "3 failed",
         "tests_after": "0 failed", "passed": True},
        {"event_id": "s-6", "kind": "task_end", "task_id": "task-9",
         "outcome": "success", "title": "Fix the flaky timeout",
         "links": ["https://example.com/ci/9"], "tags": ["ci", "timeout"]},
    ]
    for event in events[:-1]:
        assert c.record(event) == (True, "accepted")
    assert client.save_calls == []  # nothing delivered without a task_end
    # the task_end makes the task deliverable: the auto-flush sends it
    assert c.record(events[-1]) == (True, "accepted")
    assert len(client.save_calls) == 1
    payload = client.save_calls[0]
    assert payload["title"] == "Fix the flaky timeout"
    assert "Error: timeout after 30s" in payload["context"]
    assert payload["solution"] == \
        "move the retry into a helper with backoff"
    assert payload["result"].startswith("Outcome: success.")
    assert ("Run run-1: before: 3 failed; after: 0 failed; passed: False"
            in payload["result"])
    assert ("Run run-2: before: 3 failed; after: 0 failed; passed: True"
            in payload["result"])
    assert "[task_failure] run the suite -> timeout after 30s" \
        in payload["mistakes"]
    assert "[attempt] raise the timeout -> still timing out" \
        in payload["mistakes"]
    assert payload["evidence"] == ["https://example.com/ci/9"]
    assert "auto-collected" in payload["tags"]
    assert "outcome:success" in payload["tags"]
    assert "ci" in payload["tags"] and "timeout" in payload["tags"]
    assert payload["kb"] == "kb-x" and payload["repo"] == "org/app"
    assert payload["confidence"] is None
    assert payload["ttl_seconds"] == 0
    assert payload["source"] == "agent-collector/v1"
    assert payload["author"] == "agent-1"
    # the delivery event_id is deterministic: sha256(kb|repo|task|revision)
    expected = "collector-" + hashlib.sha256(
        "kb-x|org/app|task-9|0".encode()).hexdigest()[:24]
    assert payload["event_id"] == expected
    stats = c.stats()
    assert stats["pending"] == 0
    assert stats["delivered"] == 1
    assert stats["delivery_errors"] == 0


# ---------------- 8) the honest negative result ------------------------------------------

def test_task_without_fix_has_an_honest_solution():
    client = FakeClient()
    c = LessonCollector(client, enabled=True)
    c.record({"event_id": "nf-1", "kind": "task_end", "task_id": "task-nf",
              "outcome": "error", "title": "Broken task"})
    assert len(client.save_calls) == 1
    payload = client.save_calls[0]
    assert payload["solution"] == \
        "No verified solution: the task ended without an applied fix."
    assert payload["result"].startswith("Outcome: error.")
    assert "No test runs recorded." in payload["result"]
    assert payload["mistakes"] == ""
    assert payload["context"] == "Task task-nf (no descriptive events)"


# ---------------- 9) the chronological order ----------------------------------------------

def test_events_are_assembled_chronologically():
    client = FakeClient()
    c = LessonCollector(client, enabled=True)
    base = "2026-12-27T10:00:0"
    # recorded in the REVERSE ts order: the task_end (the latest ts) must be
    # last so the auto-flush does not fire early
    c.record({"event_id": "o-fix", "kind": "fix", "task_id": "task-o",
              "fix": "second fix", "ts": base + "4+00:00"})
    c.record({"event_id": "o-fix2", "kind": "fix", "task_id": "task-o",
              "fix": "first fix", "ts": base + "2+00:00"})
    c.record({"event_id": "o-fail", "kind": "task_failure",
              "task_id": "task-o", "error": "boom", "action": "looked",
              "ts": base + "0+00:00"})
    assert client.save_calls == []
    c.record({"event_id": "o-end", "kind": "task_end", "task_id": "task-o",
              "outcome": "error", "ts": base + "6+00:00"})
    assert len(client.save_calls) == 1
    payload = client.save_calls[0]
    # the fixes follow the ts order, not the record order
    assert payload["solution"] == "first fix\nsecond fix"
    assert payload["mistakes"] == "[task_failure] looked -> boom"


# ---------------- 10) the late event: a new revision ---------------------------------------

def test_a_late_event_re_delivers_a_new_revision():
    client = FakeClient()
    c = LessonCollector(client, enabled=True, kb="kb-x")
    c.record({"event_id": "lr-1", "kind": "task_end", "task_id": "task-lr",
              "outcome": "success", "title": "First round"})
    assert len(client.save_calls) == 1
    first_event_id = client.save_calls[0]["event_id"]
    # a late event of the same task: not deliverable without force ...
    c.record({"event_id": "lr-2", "kind": "fix", "task_id": "task-lr",
              "fix": "an extra fix found later"})
    assert len(client.save_calls) == 1
    # ... but a forced flush re-delivers it as revision 1
    result = c.flush(force=True)
    assert result["delivered"] == 1
    assert len(client.save_calls) == 2
    second_event_id = client.save_calls[1]["event_id"]
    assert second_event_id != first_event_id
    expected = "collector-" + hashlib.sha256(
        "kb-x|None|task-lr|1".encode()).hexdigest()[:24]
    assert second_event_id == expected


# ---------------- 11) the API outage: backoff, exhaustion, retry -----------------------------

def test_delivery_failures_exhaust_and_retry(tmp_path):
    client = FakeClient()
    client.save_mode = "raise"
    queue_path = tmp_path / "queue.json"
    c = LessonCollector(client, enabled=True, max_attempts=3,
                        retry_base_seconds=0.0, retry_max_seconds=0.0,
                        queue_path=str(queue_path))
    c.record({"event_id": "api-1", "kind": "task_end", "task_id": "task-api",
              "outcome": "success", "title": "Will fail"})
    # the auto-flush already failed once; the events stayed in the queue
    stats = c.stats()
    assert stats["delivery_errors"] == 1
    assert stats["pending"] == 1
    assert stats["exhausted"] == 0
    # force through the remaining attempts (the backoff is zero anyway)
    c.flush(force=True)
    c.flush(force=True)
    stats = c.stats()
    assert stats["delivery_errors"] == 3
    assert stats["retries_exhausted"] == 1
    assert stats["exhausted"] == 1
    assert stats["pending"] == 0
    # the exhaustion is visible in the queue file too
    data = _queue_data(queue_path)
    assert "api-1" in data["exhausted"]
    assert data["events"] == {}
    # fix the client and retry: the events go back and are delivered
    client.save_mode = "ok"
    assert c.retry_exhausted() == 1
    result = c.flush(force=True)
    assert result["delivered"] == 1
    stats = c.stats()
    assert stats["exhausted"] == 0
    assert stats["pending"] == 0
    assert client.save_calls[-1]["title"] == "Will fail"


def test_a_rejected_save_counts_as_an_error():
    client = FakeClient()
    client.save_mode = "not_ok"
    c = LessonCollector(client, enabled=True)
    c.record({"event_id": "rj-1", "kind": "task_end", "task_id": "task-rj",
              "outcome": "success", "title": "Rejected"})
    stats = c.stats()
    assert stats["delivery_errors"] == 1
    assert stats["pending"] == 1  # the event stayed for a retry
    assert "ok=False" in stats["last_error"]


# ---------------- 12) the never-raise guarantee -----------------------------------------------

def test_collector_never_raises(tmp_path):
    c = LessonCollector(ExplodingClient(), enabled=True,
                        queue_path=str(tmp_path / "queue.json"))
    # the record itself succeeds; only the delivery inside fails
    assert c.record({"event_id": "nx-1", "kind": "task_end",
                     "task_id": "task-nx", "outcome": "success",
                     "title": "t"}) == (True, "accepted")
    result = c.flush(force=True)
    assert result["errors"] >= 1
    c.close()  # must not raise either
    stats = c.stats()
    assert stats["last_error"]
    assert stats["skipped"] == 0  # the CLIENT failed, not the collector
    # the explicit helpers degrade to error dicts as well
    resp = c.recall("q")
    assert resp["ok"] is False and resp["error"]
    rep = c.report("les-1", "helpful")
    assert rep["ok"] is False and rep["error"]
    assert c.stats()["feedback_reported"] == 0


# ---------------- 13) the recall ---------------------------------------------------------------

def test_recall_passes_the_settings_and_degrades():
    client = FakeClient()
    c = LessonCollector(client, enabled=True, kb="kb-x", repo="org/app",
                        top_k=7, max_tokens=1024)
    assert c.recall("lock timeout")["ok"] is True
    query, kwargs = client.search_calls[-1]
    assert query == "lock timeout"
    assert kwargs == {"kb": "kb-x", "repo": "org/app", "top_k": 7,
                      "max_tokens": 1024}
    # explicit overrides win over the constructor defaults
    c.recall("other", top_k=2, max_tokens=512)
    assert client.search_calls[-1][1]["top_k"] == 2
    assert client.search_calls[-1][1]["max_tokens"] == 512
    assert c.stats()["recalled"] == 2
    # a client error degrades to an error dict (and is not counted)
    client.search_error = RuntimeError("search down")
    resp = c.recall("lock timeout")
    assert resp["ok"] is False
    assert "search down" in resp["error"]
    assert c.stats()["recalled"] == 2


def test_recall_without_kb_repo_uses_the_defaults():
    client = FakeClient()
    c = LessonCollector(client)  # disabled, but recall still works
    c.recall("q")
    _query, kwargs = client.search_calls[-1]
    assert "kb" not in kwargs and "repo" not in kwargs
    assert kwargs["top_k"] == 3 and kwargs["max_tokens"] == 2048


# ---------------- 14) the report ---------------------------------------------------------------

def test_report_calls_the_client_feedback():
    client = FakeClient()
    c = LessonCollector(client)
    resp = c.report("les-1", "helpful", note="worked", agent="agent-x")
    assert resp["ok"] is True
    assert client.feedback_calls == [("les-1", "helpful", "worked",
                                      "agent-x")]
    assert c.stats()["feedback_reported"] == 1
    # note/agent ride only when set
    c.report("les-2", "neutral")
    assert client.feedback_calls[-1] == ("les-2", "neutral", None, None)


def test_report_without_the_method_degrades():
    c = LessonCollector(BareClient())
    resp = c.report("les-1", "helpful")
    assert resp["ok"] is False
    assert "report_lesson_feedback" in resp["error"]
    assert c.stats()["feedback_reported"] == 0


def test_report_scrubs_note_and_agent():
    # note/agent are scrubbed before they are sent, like every string
    client = FakeClient()
    c = LessonCollector(client)
    resp = c.report("les-1", "helpful",
                    note=f"reapplied with {_FAKE_TOKEN} and {_FAKE_EMAIL}",
                    agent=f"agent-of-{_FAKE_EMAIL}")
    assert resp["ok"] is True
    _lesson_id, outcome, note_sent, agent_sent = client.feedback_calls[-1]
    assert outcome == "helpful"
    assert _SECRET_TAIL not in note_sent
    assert "ops@example.com" not in note_sent
    assert "[REDACTED]" in note_sent
    assert "ops@example.com" not in agent_sent
    assert "[REDACTED]" in agent_sent
    assert c.stats()["feedback_reported"] == 1
    # clean values ride through unchanged (no over-scrubbing)
    c.report("les-2", "neutral", note="worked as documented",
             agent="agent-x")
    assert client.feedback_calls[-1] == ("les-2", "neutral",
                                         "worked as documented", "agent-x")


# ---------------- 15) the RagClient.report_lesson_feedback body -------------------------------

def _sdk_client(monkeypatch):
    """A RagClient whose transport is replaced by a (method, path, body) log."""
    client = rag_client.RagClient("http://api.test", "key-1")
    calls = []

    def fake_request(self, method, path, body=None, *, raw=False):
        calls.append((method, path, body))
        return {"ok": True}

    monkeypatch.setattr(rag_client.RagClient, "_request", fake_request)
    return client, calls


def test_sdk_report_lesson_feedback_body(monkeypatch):
    client, calls = _sdk_client(monkeypatch)
    client.report_lesson_feedback("les-1", "helpful")
    assert calls[-1] == ("POST", "/lessons/feedback",
                         {"lesson_id": "les-1", "outcome": "helpful"})
    # the optional fields ride only when set: the body stays minimal
    client.report_lesson_feedback("les-1", "not_helpful",
                                  note="did not help", agent="agent-x")
    assert calls[-1] == ("POST", "/lessons/feedback", {
        "lesson_id": "les-1", "outcome": "not_helpful",
        "note": "did not help", "agent": "agent-x"})


def test_sdk_list_documents_body(monkeypatch):
    client, calls = _sdk_client(monkeypatch)
    client.list_documents()
    # no arguments: the empty body rides and the server defaults apply
    assert calls[-1] == ("POST", "/documents/list", {})
    # only the fields passed ride along
    client.list_documents(filters={"source": "youtrack"}, limit=50, offset=100)
    assert calls[-1] == ("POST", "/documents/list", {
        "filters": {"source": "youtrack"}, "limit": 50, "offset": 100})


# ---------------- 16) concurrent delivery never blocks the collector -------------

def test_delivery_does_not_hold_the_lock():
    # save_lesson runs OUTSIDE the collector lock: while a delivery is in
    # flight, stats() and record() from another thread must complete
    # (event-flag based, no sleep races)
    entered = threading.Event()
    release = threading.Event()
    client = FakeClient()
    original_save = client.save_lesson

    def slow_save(**kwargs):
        entered.set()
        release.wait(timeout=10)
        return original_save(**kwargs)

    client.save_lesson = slow_save
    c = LessonCollector(client, enabled=True)
    assert c.record(_event(error="boom")) == (True, "accepted")

    flushed = {}

    def deliver():
        flushed["result"] = c.flush(force=True)

    worker = threading.Thread(target=deliver, daemon=True)
    worker.start()
    try:
        assert entered.wait(timeout=10), "the delivery never started"
        # stats() and record() must complete WHILE save_lesson is blocked
        done = threading.Event()
        observed = {}

        def concurrent_calls():
            try:
                observed["stats"] = c.stats()
                observed["record"] = c.record(
                    _event(event_id="ev-during", error="late one"))
            except Exception as exc:  # pragma: no cover - defensive
                observed["error"] = exc
            finally:
                done.set()

        reader = threading.Thread(target=concurrent_calls, daemon=True)
        reader.start()
        assert done.wait(timeout=10), \
            "stats()/record() blocked while save_lesson was in flight"
        assert "error" not in observed
        assert observed["record"] == (True, "accepted")
        # the claimed event stays in the queue until the delivery commits
        assert observed["stats"]["pending"] == 1
        # unblock the delivery and wait for the commit
        release.set()
        worker.join(timeout=10)
        assert not worker.is_alive()
        assert flushed["result"]["delivered"] == 1
        # the event recorded during delivery survived (not lost)
        assert flushed["result"]["pending"] == 1
        stats = c.stats()
        assert stats["delivered"] == 1
        assert stats["delivery_errors"] == 0
        assert stats["pending"] == 1
        assert len(client.save_calls) == 1
    finally:
        release.set()  # never leave the worker blocked on an assertion fail
        worker.join(timeout=10)
