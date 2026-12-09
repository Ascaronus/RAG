"""Outbound notifications (TB-58 items 32/40): webhook delivery, retries,
failure journaling and telegram message formatting.

Everything runs offline: the webhook channel is exercised against a real
``http.server`` on 127.0.0.1 (ephemeral port, daemon thread), the telegram
channel is observed by patching ``urllib.request.urlopen`` (the real Bot API
is never called). The event journal is redirected to ``tmp_path`` exactly
like the other indexer tests. Module-level config in ``rag.notify`` is
patched with monkeypatch (the pattern from test_schedule.py / test_dedup.py).
"""
import hashlib
import hmac
import json
import socket
import threading
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

import rag.events as ev
from rag import notify


# --- local webhook receiver ---------------------------------------------------------

class _Handler(BaseHTTPRequestHandler):
    """Records every POST; can fail the first N requests to exercise retries."""

    seen: list = []
    fail_first: int = 0

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length)
        type(self).seen.append({
            "path": self.path,
            "content_type": self.headers.get("Content-Type", ""),
            "signature": self.headers.get("X-RAG-Signature"),
            "body": body,
        })
        fail = len(type(self).seen) <= type(self).fail_first
        self.send_response(500 if fail else 200)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, fmt, *args):
        pass  # keep the test output clean


@pytest.fixture
def hook_server():
    _Handler.seen = []
    _Handler.fail_first = 0
    server = HTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        thread.join(timeout=2)


@pytest.fixture
def hook_url(hook_server):
    _, port = hook_server.server_address[:2]
    return f"http://127.0.0.1:{port}/hook"


@pytest.fixture
def journal(tmp_path, monkeypatch):
    """Isolated event journal directory (returns the path for raw reads)."""
    path = tmp_path / "events"
    monkeypatch.setattr(ev, "EVENTS_DIR", path)
    return path


@pytest.fixture
def offline(monkeypatch):
    """Default config: both channels disabled, no retries, no backoff waits."""
    monkeypatch.setattr(notify, "WEBHOOK_URLS", [])
    monkeypatch.setattr(notify, "WEBHOOK_SECRET", "")
    monkeypatch.setattr(notify, "WEBHOOK_TIMEOUT_SEC", 2.0)
    monkeypatch.setattr(notify, "WEBHOOK_RETRIES", 0)
    monkeypatch.setattr(notify, "TELEGRAM_BOT_TOKEN", "")
    monkeypatch.setattr(notify, "TELEGRAM_CHAT_ID", "")
    monkeypatch.setattr(notify, "_retry_delay", lambda attempt: 0)


def _closed_port() -> int:
    """A loopback port nothing listens on (bind, read the port, close)."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _journal_raw(journal_dir) -> str:
    """Raw content of every journal file (for secret-leak assertions)."""
    return "\n".join(p.read_text(encoding="utf-8")
                     for p in sorted(journal_dir.glob("*.jsonl")))


class _FakeResponse:
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _capture_telegram(monkeypatch, exc=None):
    """Patch urllib.request.urlopen and record what the telegram call sends."""
    captured: list = []

    def fake_urlopen(req, timeout=None):
        captured.append({"url": req.full_url, "method": req.method,
                         "data": req.data, "timeout": timeout})
        if exc is not None:
            raise exc
        return _FakeResponse()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    return captured


def _enable_telegram(monkeypatch, token="123456:TESTTOKEN", chat="-100123"):
    monkeypatch.setattr(notify, "TELEGRAM_BOT_TOKEN", token)
    monkeypatch.setattr(notify, "TELEGRAM_CHAT_ID", chat)


def _sent_text(captured) -> str:
    form = urllib.parse.parse_qs(captured[0]["data"].decode("utf-8"))
    return form["text"][0]


# --- webhook delivery ----------------------------------------------------------------

def test_webhook_delivery_body_headers_and_signature(hook_url, journal, offline, monkeypatch):
    monkeypatch.setattr(notify, "WEBHOOK_URLS", [hook_url])
    monkeypatch.setattr(notify, "WEBHOOK_SECRET", "s3cret")
    notify.notify_cycle(True, {"indexed": 2, "updated": 1, "removed": 0,
                               "duplicates": 0, "duration_sec": 3.5})
    assert len(_Handler.seen) == 1
    req = _Handler.seen[0]
    assert req["path"] == "/hook"
    assert req["content_type"] == "application/json"
    body = json.loads(req["body"].decode("utf-8"))
    assert body["event"] == "sync.completed"
    assert body["ts"].endswith("Z")
    assert body["indexed"] == 2
    assert body["updated"] == 1
    assert body["removed"] == 0
    assert body["duplicates"] == 0
    assert body["duration_sec"] == 3.5
    # the signature covers the exact bytes that were sent
    expected = "sha256=" + hmac.new(b"s3cret", req["body"], hashlib.sha256).hexdigest()
    assert req["signature"] == expected
    assert ev.read_events("indexing") == []


def test_webhook_sync_error_event_carries_error(hook_url, journal, offline, monkeypatch):
    monkeypatch.setattr(notify, "WEBHOOK_URLS", [hook_url])
    notify.notify_cycle(False, None, "disk full")
    assert len(_Handler.seen) == 1
    body = json.loads(_Handler.seen[0]["body"].decode("utf-8"))
    assert body["event"] == "sync.error"
    assert body["error"] == "disk full"
    assert body["ts"].endswith("Z")


def test_webhook_unsigned_when_no_secret(hook_url, journal, offline, monkeypatch):
    monkeypatch.setattr(notify, "WEBHOOK_URLS", [hook_url])
    notify.notify_cycle(True, {})
    assert len(_Handler.seen) == 1
    assert _Handler.seen[0]["signature"] is None


# --- webhook retries -------------------------------------------------------------------

def test_webhook_retries_transient_failure_then_succeeds(hook_url, journal, offline, monkeypatch):
    _Handler.fail_first = 1  # the first attempt gets a 500
    monkeypatch.setattr(notify, "WEBHOOK_URLS", [hook_url])
    monkeypatch.setattr(notify, "WEBHOOK_RETRIES", 2)
    notify.notify_cycle(True, {"indexed": 1})
    assert len(_Handler.seen) == 2  # failed once, succeeded on the retry
    assert ev.read_events("indexing") == []  # a recovered failure is not journaled


def test_webhook_retry_exhaustion_journals_notify_error(hook_url, journal, offline, monkeypatch):
    _Handler.fail_first = 99  # every attempt fails
    monkeypatch.setattr(notify, "WEBHOOK_URLS", [hook_url])
    monkeypatch.setattr(notify, "WEBHOOK_RETRIES", 1)  # 1 + 1 = 2 attempts total
    notify.notify_cycle(False, None, "disk full")
    assert len(_Handler.seen) == 2
    errs = [e for e in ev.read_events("indexing") if e["type"] == "notify_error"]
    assert len(errs) == 1
    assert errs[0]["channel"] == "webhook"
    assert errs[0]["url"] == hook_url
    assert "500" in errs[0]["error"]


def test_connection_refused_is_journaled_not_raised(journal, offline, monkeypatch):
    monkeypatch.setattr(notify, "WEBHOOK_URLS",
                        [f"http://127.0.0.1:{_closed_port()}/hook"])
    # must not raise even though nothing is listening
    notify.notify_cycle(True, {"indexed": 1})
    errs = [e for e in ev.read_events("indexing") if e["type"] == "notify_error"]
    assert len(errs) == 1
    assert errs[0]["channel"] == "webhook"
    assert errs[0]["error"]  # a non-empty error description


def test_journal_redacts_webhook_credentials(journal, offline, monkeypatch):
    port = _closed_port()
    monkeypatch.setattr(notify, "WEBHOOK_URLS",
                        [f"http://hookuser:hookpass@127.0.0.1:{port}/hook"])
    notify.notify_cycle(True, {})
    errs = [e for e in ev.read_events("indexing") if e["type"] == "notify_error"]
    assert len(errs) == 1
    assert errs[0]["url"] == f"http://***@127.0.0.1:{port}/hook"
    # neither the user nor the password may appear anywhere in the journal
    raw = _journal_raw(journal)
    assert "hookuser" not in raw
    assert "hookpass" not in raw


# --- telegram formatting ----------------------------------------------------------------

def test_telegram_success_message_has_counts(journal, offline, monkeypatch):
    captured = _capture_telegram(monkeypatch)
    _enable_telegram(monkeypatch)
    notify.notify_cycle(True, {"indexed": 3, "updated": 1, "removed": 0,
                               "duplicates": 2, "duration_sec": 4.2})
    assert len(captured) == 1
    assert captured[0]["url"] == "https://api.telegram.org/bot123456:TESTTOKEN/sendMessage"
    assert captured[0]["method"] == "POST"
    form = urllib.parse.parse_qs(captured[0]["data"].decode("utf-8"))
    assert form["chat_id"] == ["-100123"]
    text = form["text"][0]
    assert "indexed: 3" in text
    assert "updated: 1" in text
    assert "removed: 0" in text
    assert "duplicates: 2" in text
    assert "duration: 4.2s" in text
    assert ev.read_events("indexing") == []


def test_telegram_failure_message_has_error_summary(journal, offline, monkeypatch):
    captured = _capture_telegram(monkeypatch)
    _enable_telegram(monkeypatch)
    notify.notify_cycle(False, None, "git fetch failed: authentication required")
    assert len(captured) == 1
    text = _sent_text(captured)
    assert "FAILED" in text
    assert "git fetch failed: authentication required" in text


def test_telegram_text_truncated_to_4096(journal, offline, monkeypatch):
    captured = _capture_telegram(monkeypatch)
    _enable_telegram(monkeypatch)
    notify.notify_cycle(False, None, "x" * 5000)
    assert len(_sent_text(captured)) == notify.TELEGRAM_MAX_TEXT == 4096


def test_telegram_failure_journals_without_the_token(journal, offline, monkeypatch):
    captured = _capture_telegram(monkeypatch, exc=urllib.error.URLError("network down"))
    _enable_telegram(monkeypatch, token="123456:SEKRET")
    notify.notify_cycle(True, {})
    assert len(captured) == 1  # the call was attempted
    errs = [e for e in ev.read_events("indexing") if e["type"] == "notify_error"]
    assert len(errs) == 1
    assert errs[0]["channel"] == "telegram"
    assert errs[0]["url"] == "https://api.telegram.org/bot***/sendMessage"
    assert errs[0]["error"]  # the failure is described
    # the bot token must not appear anywhere in the journal
    assert "SEKRET" not in _journal_raw(journal)


# --- disabled by default ------------------------------------------------------------------

def test_disabled_by_default_makes_no_requests_no_events(journal, offline, monkeypatch):
    calls: list = []

    def spy_urlopen(req, timeout=None):
        calls.append(req)
        return _FakeResponse()

    monkeypatch.setattr(urllib.request, "urlopen", spy_urlopen)
    # webhook off, telegram off: both calls are no-ops
    notify.notify_cycle(True, {"indexed": 1})
    notify.notify_cycle(False, None, "boom")
    # a telegram token without a chat id does not enable the channel either
    monkeypatch.setattr(notify, "TELEGRAM_BOT_TOKEN", "123456:TESTTOKEN")
    notify.notify_cycle(True, {})
    assert calls == []
    assert ev.read_events("indexing") == []
