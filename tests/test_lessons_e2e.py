"""Agent Memory end-to-end scenarios (ADR-0004, iteration 2).

The automatic-collection contract of the task is exercised end to end: the
SDK event collector (``sdk/python/rag_lessons_collector.py``) feeds a
RagClient-shaped adapter over the IN-PROCESS FastAPI app, so every event
travels through the real routes, auth, services and the lessons JSON core;
only the vector-store seam (``deps.STORE`` / ``deps.get_model``) is faked and
the side-effect directories are isolated. The SDK HTTP hop itself is covered
by the body-tuple tests in tests/test_lessons_mcp.py.

Covers the acceptance checklist items the unit files cannot show alone: the
full "error -> failed attempt -> fix -> passing test runs" scenario against
the real save contract, the honest negative result without a fix, redelivery
after a dropped response (server-side event_id idempotency), the restart +
revision chain that never loses a confirmed version, parallel records under
threads, the write-only key that cannot confirm (and the collector that does
not even offer a confirmation surface), secrets that never reach the queue,
the server, the journal or the metrics, the API outage / exhaustion /
recovery cycle, and the recall + reuse-feedback loop.
"""
import importlib
import importlib.util
import json
import threading
import types
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rag import acl, events, lessons
from rag.api import deps, settings
from rag.api import main as main_mod

# conftest.py sets RAG_API_KEYS to this value before any rag.* import
KEY = "test-key-do-not-use-123456"
HEADERS = {"x-api-key": KEY}
WRITEONLY_KEY = "write-only-key-do-not-use"

# A value in the shared scrubber's SECRET_FORMAT_RE shape (ghp_ + 36 alnum);
# assembled at runtime so no literal secret shape is committed (the same
# trick as tests/test_lessons_collector.py and tests/test_secrets.py).
_SECRET_TAIL = "a1b2c3d4e5f6g7h8i9j0k1l2m3n4o5p6q7r8"
SECRET_TOKEN = "gh" + "p_" + _SECRET_TAIL
SECRET_EMAIL = "ops@example.com"

_LESSONS_ENV = ("RAG_LESSONS_ENABLED", "RAG_LESSONS_FILE",
                "RAG_LESSONS_COLLECTION", "RAG_LESSONS_SIM_THRESHOLD")


# ---------------- the collector module (loaded by path, standalone) ---------------

def _load_collector():
    path = (Path(__file__).resolve().parents[1] / "sdk" / "python"
            / "rag_lessons_collector.py")
    spec = importlib.util.spec_from_file_location(
        "rag_lessons_collector_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


collector_mod = _load_collector()


def _load_bridge():
    """The CLI-agnostic bridge, loaded by path (standalone SDK module)."""
    path = (Path(__file__).resolve().parents[1] / "sdk" / "python"
            / "rag_lessons_bridge.py")
    spec = importlib.util.spec_from_file_location(
        "rag_lessons_bridge_under_test_e2e", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bridge_mod = _load_bridge()


# ---------------- fakes and the in-process app harness -----------------------------

class FakeStore:
    """``VectorStore`` stand-in: the lessons collection never needs real
    vectors here (the fake model's dimension is irrelevant)."""

    def __init__(self):
        self.error = None

    def collection_info(self, collection):
        return {"result": {"status": "green", "points_count": 0}}

    def create_collection(self, collection, dim):
        return {"result": True}

    def upsert_points(self, collection, points):
        return {"result": {"status": "completed"}}

    def delete_ids(self, collection, ids):
        return {"result": {}}

    def dense_search(self, collection, vector, flt=None, limit=10,
                     with_payload=True):
        return {"result": []}


class FakeModel:
    """Embedding stand-in: deterministic vectors."""

    def embed(self, texts):
        return [[0.1, 0.2, 0.3, 0.4] for _ in texts]


def _scoped_acl(monkeypatch, tmp_path, entries):
    """Install an ACL store parsed from a real file (the test_lessons_api
    pattern): the env key stays the unscoped legacy full-access principal."""
    monkeypatch.delenv("RAG_ACL_FILE", raising=False)
    path = tmp_path / "acl.json"
    path.write_text(json.dumps({"version": 1, "keys": entries}),
                    encoding="utf-8")
    store = acl.build_store({KEY}, str(path))
    monkeypatch.setattr(deps, "ACL_STORE", store)
    return store


def _headers(key):
    return {"x-api-key": key}


@pytest.fixture
def reload_app(monkeypatch, tmp_path):
    """Reload settings+main under a controlled env; teardown always reloads
    with a clean env (the feature flag is read at import time)."""

    def _reload(env=None):
        for var in _LESSONS_ENV:
            monkeypatch.delenv(var, raising=False)
        for key, value in (env or {}).items():
            monkeypatch.setenv(key, value)
        importlib.reload(settings)
        importlib.reload(main_mod)
        return main_mod

    monkeypatch.delenv("RAG_ACL_FILE", raising=False)
    monkeypatch.setattr(events, "EVENTS_DIR", tmp_path / "events")
    yield _reload
    _reload()


@pytest.fixture
def app_env(reload_app, tmp_path, monkeypatch):
    """The feature-on app with the side-effect seams faked."""
    store = FakeStore()
    monkeypatch.setattr(deps, "STORE", store)
    monkeypatch.setattr(deps, "get_model", lambda *a, **k: FakeModel())
    reload_app({
        "RAG_LESSONS_ENABLED": "1",
        "RAG_LESSONS_FILE": str(tmp_path / "lessons.json"),
        "RAG_LESSONS_COLLECTION": "lessons-e2e",
    })
    return types.SimpleNamespace(
        main=main_mod, store=store, tmp_path=tmp_path,
        lessons_file=tmp_path / "lessons.json")


def _client(app_env):
    return TestClient(app_env.main.app)


def _save(client, title, context, solution, **over):
    payload = {"title": title, "context": context, "solution": solution}
    payload.update(over)
    r = client.post("/lessons", json=payload, headers=HEADERS)
    assert r.status_code == 200, r.text
    return r.json()


def _confirm(client, rid):
    r = client.post("/lessons/confirm", json={"id": rid}, headers=HEADERS)
    assert r.status_code == 200, r.text
    return r.json()


def _journal(app_env, stream="api"):
    """Every journal event of one stream (the dir is isolated per test)."""
    out = []
    d = app_env.tmp_path / "events"
    for f in sorted(d.glob(f"{stream}-*.jsonl")) if d.exists() else []:
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                out.append(json.loads(line))
    return out


# ---------------- the RagClient-shaped adapter over the live app -------------------

class LiveClient:
    """The collector's client seam, backed by the in-process app.

    ``save_lesson`` / ``search_lessons`` / ``report_lesson_feedback`` mirror
    the RagClient surface the collector uses. The failure switches simulate
    the transport faults the collector must survive: ``down`` fails before
    the request (the API outage), ``drop_after_write`` lets the server commit
    and then loses the response (the redelivery scenario).
    """

    def __init__(self, client, headers):
        self._client = client
        self._headers = headers
        self.down = False
        self.drop_after_write = False
        self.responses: list = []

    def _post(self, path, body):
        if self.down:
            raise RuntimeError("API unreachable (simulated)")
        r = self._client.post(path, json=body, headers=self._headers)
        if self.drop_after_write:
            self.drop_after_write = False
            raise RuntimeError("connection reset after write (simulated)")
        if r.status_code != 200:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
        answer = r.json()
        self.responses.append(answer)
        return answer

    def save_lesson(self, **body):
        return self._post("/lessons", body)

    def search_lessons(self, query, **opts):
        body = {"query": query}
        body.update(opts)
        return self._post("/lessons/search", body)

    def report_lesson_feedback(self, lesson_id, outcome, *,
                               note=None, agent=None):
        body = {"lesson_id": lesson_id, "outcome": outcome}
        if note is not None:
            body["note"] = note
        if agent is not None:
            body["agent"] = agent
        return self._post("/lessons/feedback", body)


# ---------------- event factory ----------------------------------------------------

def _ev(kind, task_id, event_id, **fields):
    """One contract-valid event (required fields + the given optionals)."""
    event = {"kind": kind, "task_id": task_id, "event_id": event_id}
    event.update(fields)
    return event


def _collector(app_env, live, **over):
    over.setdefault("enabled", True)
    over.setdefault("queue_path", str(app_env.tmp_path / "queue.json"))
    return collector_mod.LessonCollector(live, **over)


# =============================================================================
# 1. the full scenario against the real save contract
# =============================================================================

def test_full_scenario_draft_end_to_end(app_env):
    live = LiveClient(_client(app_env), HEADERS)
    col = _collector(app_env, live, author="agent-e2e")
    base = "2026-12-27T10:00:0"
    col.record(_ev("task_failure", "t-1", "e-1", ts=f"{base}0+00:00",
                   goal="Ship the indexer sync fix",
                   repro="the sync round crashes on an empty shard list",
                   error="IndexError: list index out of range at sync.py:88"))
    col.record(_ev("attempt", "t-1", "e-2", ts=f"{base}1+00:00",
                   action="Tried bumping the batch size",
                   error="Still failing: the shard list is empty"))
    col.record(_ev("fix", "t-1", "e-3", ts=f"{base}2+00:00",
                   fix="Guard the empty shard list and skip the sync round"))
    col.record(_ev("test_run", "t-1", "e-4", ts=f"{base}3+00:00",
                   run_id="run-1", tests_before="12 failed",
                   tests_after="12 failed", passed=False))
    col.record(_ev("test_run", "t-1", "e-5", ts=f"{base}4+00:00",
                   run_id="run-2", tests_before="12 failed",
                   tests_after="0 failed", passed=True))
    col.record(_ev("task_end", "t-1", "e-6", ts=f"{base}5+00:00",
                   outcome="success",
                   title="Indexer sync survives an empty shard list",
                   links=["https://ci.example.com/run/42"]))
    # delivery happens automatically when the task_end event arrives (the
    # collector auto-flushes after every accepted record)
    stats = col.stats()
    assert stats["delivered"] == 1 and stats["delivery_errors"] == 0

    store = lessons.load_store(str(app_env.lessons_file))
    assert len(store) == 1
    rec = next(iter(store.values()))
    # a coherent draft assembled without any manual input
    assert rec["status"] == "draft"
    assert rec["title"] == "Indexer sync survives an empty shard list"
    assert "Goal: Ship the indexer sync fix" in rec["context"]
    assert "Repro: the sync round crashes" in rec["context"]
    assert "Error: IndexError" in rec["context"]
    assert "Guard the empty shard list" in rec["solution"]
    assert "Outcome: success." in rec["result"]
    assert "before: 12 failed" in rec["result"]
    assert "after: 0 failed" in rec["result"]
    assert "[task_failure]" in rec["mistakes"]
    assert "[attempt]" in rec["mistakes"]
    assert "https://ci.example.com/run/42" in rec["evidence"]
    assert "auto-collected" in rec["tags"]
    assert "outcome:success" in rec["tags"]
    assert rec["event_id"].startswith("collector-")
    assert rec["source"] == "agent-collector/v1"
    assert rec["author"] == "agent-e2e"


def test_task_without_fix_keeps_an_honest_negative(app_env):
    live = LiveClient(_client(app_env), HEADERS)
    col = _collector(app_env, live)
    col.record(_ev("task_failure", "t-2", "e-1",
                   error="The build broke on the rebased branch"))
    col.record(_ev("task_end", "t-2", "e-2", outcome="error",
                   goal="Stabilize the flaky suite"))
    assert col.stats()["delivered"] == 1  # automatic on task_end

    store = lessons.load_store(str(app_env.lessons_file))
    rec = next(iter(store.values()))
    # the honest negative result: no invented solution anywhere
    assert rec["solution"] == (
        "No verified solution: the task ended without an applied fix.")
    assert "Outcome: error." in rec["result"]
    assert "Stabilize the flaky suite" in rec["context"]


# =============================================================================
# 2. redelivery, restart, revisions, parallel writes
# =============================================================================

def test_redelivery_after_a_dropped_response_is_idempotent(app_env):
    live = LiveClient(_client(app_env), HEADERS)
    live.drop_after_write = True  # the server commits, the response is lost
    col = _collector(app_env, live)
    col.record(_ev("task_failure", "t-3", "e-1", error="sync crashed"))
    col.record(_ev("fix", "t-3", "e-2", fix="guard the empty list"))
    # the task_end record triggers the automatic delivery: the server
    # commits the record, then the response is lost -> the collector sees
    # a delivery failure and keeps the events in the queue
    col.record(_ev("task_end", "t-3", "e-3", outcome="success"))
    stats = col.stats()
    # pending counts EVENTS (three queued), the delivery failed once
    assert stats["delivery_errors"] == 1 and stats["pending"] == 3
    store = lessons.load_store(str(app_env.lessons_file))
    assert len(store) == 1  # the record reached the server anyway

    # redelivery: the same deterministic event_id -> the server returns the
    # existing record instead of creating a duplicate
    res = col.flush(force=True)
    assert res["delivered"] == 1 and res["errors"] == 0
    assert live.responses[0]["created"] is False  # the event_id match path
    store = lessons.load_store(str(app_env.lessons_file))
    assert len(store) == 1


def test_restart_and_revision_chain_keeps_the_confirmed_version(app_env):
    client = _client(app_env)
    queue = str(app_env.tmp_path / "queue.json")
    col_a = _collector(app_env, LiveClient(client, HEADERS), queue_path=queue)
    col_a.record(_ev("task_failure", "t-4", "e-1", error="sync crashed"))
    col_a.record(_ev("fix", "t-4", "e-2", fix="guard the empty list"))
    col_a.record(_ev("task_end", "t-4", "e-3", outcome="success",
                   title="Indexer sync survives an empty shard list"))
    assert col_a.stats()["delivered"] == 1  # automatic on task_end
    first_id = next(iter(lessons.load_store(str(app_env.lessons_file))))
    _confirm(client, first_id)  # the authorized reviewer confirms it

    # the client restarts: a fresh collector instance over the same queue
    col_b = _collector(app_env, LiveClient(client, HEADERS), queue_path=queue)
    # a late event for the same task arrives after the restart
    col_b.record(_ev("fix", "t-4", "e-7", fix="Also pin the retry timeout"))
    col_b.record(_ev("task_end", "t-4", "e-8", outcome="success",
                   title="Indexer sync survives an empty shard list"))
    # the counters persist in the queue file: col_a's delivery + col_b's
    assert col_b.stats()["delivered"] == 2  # revision 1, a new event_id

    store = lessons.load_store(str(app_env.lessons_file))
    assert len(store) == 2
    first, second = store[first_id], next(
        v for k, v in store.items() if k != first_id)
    assert first["status"] == "confirmed"  # the confirmed version is intact
    assert second["status"] == "draft"     # the late event is a new revision
    assert second["event_id"] != first["event_id"]
    assert "pin the retry timeout" in second["solution"]


def test_parallel_records_are_all_kept(app_env):
    client = _client(app_env)
    queue = str(app_env.tmp_path / "queue.json")
    col = _collector(app_env, LiveClient(client, HEADERS), queue_path=queue)
    failures: list = []

    def worker(n):
        try:
            for i in range(6):
                col.record(_ev("fix", f"task-{n}", f"e-{n}-{i}",
                               fix=f"fix {n}-{i}",
                               ts=f"2026-12-27T10:00:0{i}+00:00"))
        except Exception as exc:  # pragma: no cover - defensive
            failures.append(exc)

    threads = [threading.Thread(target=worker, args=(n,))
               for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert failures == []
    stats = col.stats()
    assert stats["accepted"] == 48
    assert stats["pending"] == 48  # no task_end: nothing deliverable yet
    raw = json.loads(Path(queue).read_text(encoding="utf-8"))
    assert len(raw["events"]) == 48

    # a restart delivers every task exactly once through the real API
    col2 = _collector(app_env, LiveClient(client, HEADERS), queue_path=queue)
    assert col2.flush(force=True)["delivered"] == 8
    store = lessons.load_store(str(app_env.lessons_file))
    assert len(store) == 8


# =============================================================================
# 3. rights: the write-only key cannot confirm; the collector offers no surface
# =============================================================================

def test_write_only_key_cannot_confirm_and_collector_never_offers_it(
        app_env, monkeypatch):
    _scoped_acl(monkeypatch, app_env.tmp_path, [
        {"name": "writer", "key": WRITEONLY_KEY, "rights": ["read", "write"]},
    ])
    client = _client(app_env)
    col = _collector(app_env, LiveClient(client, _headers(WRITEONLY_KEY)))
    col.record(_ev("task_failure", "t-5", "e-1", error="sync crashed"))
    col.record(_ev("fix", "t-5", "e-2", fix="guard the empty list"))
    col.record(_ev("task_end", "t-5", "e-3", outcome="success"))
    # the write right is enough for the automatic save (delivery on task_end)
    assert col.stats()["delivered"] == 1

    store = lessons.load_store(str(app_env.lessons_file))
    rid = next(iter(store))
    r = client.post("/lessons/confirm", json={"id": rid},
                    headers=_headers(WRITEONLY_KEY))
    assert r.status_code == 403  # self-confirmation is impossible
    # the collector itself has no confirmation surface at all
    for name in ("confirm", "confirm_lesson", "invalidate",
                 "invalidate_lesson"):
        assert not hasattr(col, name)


# =============================================================================
# 4. secrets: queue, server, journal and metrics stay clean
# =============================================================================

def test_secrets_never_reach_the_queue_the_server_or_the_journal(app_env):
    queue = str(app_env.tmp_path / "queue.json")
    col = _collector(app_env, LiveClient(_client(app_env), HEADERS),
                     queue_path=queue)
    col.record(_ev("task_failure", "t-6", "e-1",
                   error=f"the log carried {SECRET_TOKEN} verbatim",
                   goal=f"contact {SECRET_EMAIL} about the leak"))
    col.record(_ev("fix", "t-6", "e-2",
                   fix=f"rotate {SECRET_TOKEN} and contact {SECRET_EMAIL}"))
    # before the task_end (the automatic delivery trigger): the events wait
    # in the queue, and the queue file holds no secret, only redaction marks
    raw = Path(queue).read_text(encoding="utf-8")
    assert SECRET_TOKEN not in raw
    assert SECRET_EMAIL not in raw
    assert "[REDACTED]" in raw

    col.record(_ev("task_end", "t-6", "e-3", outcome="error",
                   links=["https://ci.example.com/run/43"]))
    assert col.stats()["delivered"] == 1
    # the server accepted the clean payload (its own re-check had nothing to
    # reject) and the stored record carries no secret
    store = lessons.load_store(str(app_env.lessons_file))
    rec = next(iter(store.values()))
    assert SECRET_TOKEN not in json.dumps(rec)
    assert SECRET_EMAIL not in json.dumps(rec)
    # the journal and the collector metrics stay clean too
    assert SECRET_TOKEN not in json.dumps(_journal(app_env))
    assert SECRET_TOKEN not in json.dumps(col.stats())


# =============================================================================
# 5. the API outage / exhaustion / recovery cycle
# =============================================================================

def test_api_outage_exhaustion_and_recovery(app_env):
    live = LiveClient(_client(app_env), HEADERS)
    live.down = True
    col = _collector(app_env, live, max_attempts=2, retry_base_seconds=0.0)
    col.record(_ev("task_failure", "t-7", "e-1", error="sync crashed"))
    col.record(_ev("fix", "t-7", "e-2", fix="guard the empty list"))
    # the task_end record triggers the automatic delivery, which fails while
    # the API is down (attempt 1 of 2): the events stay in the queue
    col.record(_ev("task_end", "t-7", "e-3", outcome="success"))
    stats = col.stats()
    # pending counts EVENTS (three queued); the automatic delivery failed
    assert stats["delivery_errors"] == 1 and stats["pending"] == 3

    res = col.flush(force=True)  # attempt 2: the attempts run out
    assert res["errors"] == 1 and res["delivered"] == 0
    assert col.stats()["exhausted"] == 3  # the three events moved out
    assert col.stats()["pending"] == 0

    assert col.retry_exhausted() == 3  # the safe re-delivery path
    live.down = False
    res = col.flush(force=True)
    assert res["delivered"] == 1
    store = lessons.load_store(str(app_env.lessons_file))
    assert len(store) == 1


# =============================================================================
# 6. the disabled collector and the manual surface
# =============================================================================

def test_disabled_collector_leaves_manual_memory_intact(app_env):
    client = _client(app_env)
    col = _collector(app_env, LiveClient(client, HEADERS), enabled=False)
    ok, reason = col.record(_ev("task_end", "t-8", "e-1", outcome="success"))
    assert (ok, reason) == (False, "collector disabled")
    assert col.flush(force=True)["delivered"] == 0  # a no-op

    # manual writes still work with the automatic collection off
    body = _save(client, title="Manual lesson", context="manual ctx",
                 solution="manual solution")
    _confirm(client, body["id"])
    # recall is an explicit agent call: it works regardless of the flag
    out = col.recall("manual lesson context")
    assert isinstance(out, dict) and "results" in out
    assert any(hit["id"] == body["id"] for hit in out["results"])


# =============================================================================
# 7. the recall + reuse-feedback loop
# =============================================================================

def test_recall_and_feedback_end_to_end(app_env):
    client = _client(app_env)
    body = _save(client, title="Guard the empty shard list",
                 context="indexer sync fails when a shard list is empty",
                 solution="guard the empty list and skip the round",
                 result="sync completed")
    _confirm(client, body["id"])

    col = _collector(app_env, LiveClient(client, HEADERS))
    out = col.recall("indexer sync shard list empty")
    assert isinstance(out, dict) and "results" in out
    assert any(hit["id"] == body["id"] for hit in out["results"])

    rep = col.report(body["id"], "helpful",
                     note="reapplied on a similar sync failure",
                     agent="agent-e2e")
    assert rep.get("ok") is True and rep.get("recorded") is True

    reuse = [e for e in _journal(app_env)
             if e.get("type") == "lesson_reuse"]
    assert len(reuse) == 1
    assert reuse[0]["outcome"] == "helpful"
    assert reuse[0]["agent"] == "agent-e2e"
    # the lesson record is unchanged by the feedback
    rec = lessons.load_store(str(app_env.lessons_file))[body["id"]]
    assert rec["status"] == "confirmed"


# =============================================================================
# 8. the repeating reminder: the read-only status reconciliation (RAG-73)
# =============================================================================

def test_reconcile_reports_draft_then_resolved(app_env, monkeypatch, capsys):
    """The reminder stops only on server evidence (RAG-73 criterion 1).

    A pending draft is "draft" while it stays a draft; once the owner
    confirms it, the very same check reports "resolved" -- the repeating
    reminder can drop the entry without any local marker.
    """
    client = _client(app_env)
    live = LiveClient(client, HEADERS)
    saved = _save(client, title="Use reconcile to stop the reminder",
                  context="Goal: verify the reconcile states",
                  solution="the draft check reads the server status")
    rid = saved["id"]
    monkeypatch.setattr(bridge_mod, "build_client", lambda args: live)
    payload = json.dumps([{"id": rid,
                           "title": "Use reconcile to stop the reminder"}])

    assert bridge_mod.main(["--reconcile", payload]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["ok"] is True
    assert status["results"] == [{"id": rid, "state": "draft"}]

    _confirm(client, rid)
    capsys.readouterr()  # drain the previous status line
    assert bridge_mod.main(["--reconcile", payload]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["results"] == [{"id": rid, "state": "resolved"}]

    # the check never writes: the record is confirmed exactly once and the
    # queue file was never created (reconcile collects no events)
    store = lessons.load_store(str(app_env.lessons_file))
    assert store[rid]["status"] == "confirmed"
    assert not (app_env.tmp_path / "queue.json").exists()


def test_reconcile_via_the_collector_delivered_draft(app_env, monkeypatch,
                                                     capsys):
    """The full loop: collector -> save_lesson -> bridge --reconcile.

    The draft the collector delivered is found by its delivered title, so
    the plugin's pending entry (id + title from the bridge status) is
    reconcilable end to end through the real API.
    """
    client = _client(app_env)
    live = LiveClient(client, HEADERS)
    col = _collector(app_env, live)
    col.record(_ev("task_end", "t-9", "e-1", outcome="success",
                   title="Reconcile the delivered draft",
                   goal="verify the delivered title is searchable"))
    stats = col.stats()
    assert stats["delivered"] == 1
    store = lessons.load_store(str(app_env.lessons_file))
    rec = next(iter(store.values()))
    rid = rec["id"]
    assert rec["status"] == "draft"

    monkeypatch.setattr(bridge_mod, "build_client", lambda args: live)
    payload = json.dumps([{"id": rid, "title": rec["title"]}])
    assert bridge_mod.main(["--reconcile", payload]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["results"] == [{"id": rid, "state": "draft"}]
