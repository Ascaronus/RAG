"""Outbound notifications about indexing cycles (TB-58 items 32 and 40).

Two cheap channels, both disabled by default (empty env = no-op):

- **webhooks**: ``RAG_WEBHOOK_URLS`` (comma-separated) receives one POST per
  cycle: ``{"event": "sync.completed" | "sync.error", "ts": <utc iso>, ...}``
  with the cycle stats (or the error) spread at the top level. When
  ``RAG_WEBHOOK_SECRET`` is set, the exact body is signed with HMAC-SHA256 and
  sent as ``X-RAG-Signature: sha256=<hex>``. Transient failures are retried
  ``RAG_WEBHOOK_RETRIES`` times with a ~0.5s * attempt backoff.
- **telegram**: ``RAG_TELEGRAM_BOT_TOKEN`` + ``RAG_TELEGRAM_CHAT_ID`` receive
  one plain-text ``sendMessage`` per cycle (truncated to the Bot API limit of
  4096 chars).

Hard rules (same spirit as ``rag.events``):

- a notification failure NEVER breaks the indexer: connection errors,
  non-2xx responses and timeouts are journaled as ``notify_error`` events on
  the ``indexing`` stream and swallowed;
- secrets never reach the journal: webhook URLs are logged with embedded
  credentials redacted, the telegram bot token is never logged;
- the enabled flags are checked before any formatting or IO: with both
  channels unset ``notify_cycle`` does nothing at all.

Stdlib only (``urllib.request``); settings are read once at import time.
"""
import hashlib
import hmac
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request

from rag import events

# --- settings (read once at import time; empty = channel disabled) --------------

# Comma-separated webhook endpoints; empty list = webhook channel disabled.
WEBHOOK_URLS = [u.strip() for u in os.environ.get("RAG_WEBHOOK_URLS", "").split(",") if u.strip()]
# HMAC-SHA256 key for the X-RAG-Signature header; empty = unsigned bodies.
WEBHOOK_SECRET = os.environ.get("RAG_WEBHOOK_SECRET", "").strip()
WEBHOOK_TIMEOUT_SEC = float(os.environ.get("RAG_WEBHOOK_TIMEOUT_SEC", "10"))
# Extra attempts after the first one (default: 1 + 2 = 3 tries per URL).
WEBHOOK_RETRIES = int(os.environ.get("RAG_WEBHOOK_RETRIES", "2"))

# Telegram bot credentials; the channel is enabled only when BOTH are set.
TELEGRAM_BOT_TOKEN = os.environ.get("RAG_TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.environ.get("RAG_TELEGRAM_CHAT_ID", "").strip()

# The Bot API rejects messages longer than 4096 characters.
TELEGRAM_MAX_TEXT = 4096

# Error strings in the journal are capped (the journal is not a log dump).
_JOURNAL_ERROR_CHARS = 300

# user:pass@ inside a URL: replaced before the URL reaches the journal.
_CREDENTIALS_RE = re.compile(r"://[^/@\s]*@")

# Display URL of the telegram endpoint: the token lives in the path, so the
# journal gets a fixed placeholder instead of the real URL.
_TELEGRAM_URL_DISPLAY = "https://api.telegram.org/bot***/sendMessage"


def _retry_delay(attempt: int) -> float:
    """Backoff before retry ``attempt`` (1-based): ~0.5s * attempt."""
    return 0.5 * attempt


def _redact_url(url: str) -> str:
    """Strip embedded credentials from a URL for the journal (user:pass@ -> ***@)."""
    return _CREDENTIALS_RE.sub("://***@", url)


def _journal_notify_error(channel: str, url: str, error: str):
    """Journal one failed delivery. ``url`` must already be redacted."""
    events.append_event("indexing", {
        "type": "notify_error",
        "channel": channel,
        "url": url,
        "error": str(error)[:_JOURNAL_ERROR_CHARS],
    })


# --- message formatting ----------------------------------------------------------

def _stat(stats: dict, *names):
    """First numeric value among ``names`` in ``stats`` (None when absent).

    Missing keys are tolerated everywhere: a cycle summary may carry any
    subset of the keys sync.py produces (documents, duplicates, ...) or the
    notification vocabulary (indexed, updated, removed, duration_sec).
    """
    for name in names:
        value = stats.get(name)
        if isinstance(value, bool):
            continue
        if isinstance(value, (int, float)):
            return value
    return None


def _format_success(stats: dict) -> str:
    parts = []
    for label, names in (
        ("indexed", ("indexed", "added")),
        ("updated", ("updated",)),
        ("removed", ("removed",)),
        ("duplicates", ("duplicates",)),
        ("documents", ("documents",)),
    ):
        value = _stat(stats, *names)
        if value is not None:
            parts.append(f"{label}: {value}")
    duration = _stat(stats, "duration_sec", "duration")
    if duration is not None:
        parts.append(f"duration: {duration:g}s")
    text = "RAG indexer: sync cycle completed"
    if parts:
        text += "\n" + " | ".join(parts)
    return text


def _format_failure(error: str | None) -> str:
    summary = str(error or "unknown error").strip() or "unknown error"
    return f"RAG indexer: sync cycle FAILED\nerror: {summary}"


# --- webhook channel ---------------------------------------------------------------

def _webhook_headers(body: bytes) -> dict:
    headers = {"Content-Type": "application/json"}
    if WEBHOOK_SECRET:
        digest = hmac.new(WEBHOOK_SECRET.encode("utf-8"), body, hashlib.sha256).hexdigest()
        headers["X-RAG-Signature"] = f"sha256={digest}"
    return headers


def _post_webhook(url: str, body: bytes):
    """POST one webhook body with retries. Never raises; failures are journaled."""
    attempts = max(0, WEBHOOK_RETRIES) + 1
    error = "unknown error"
    for attempt in range(1, attempts + 1):
        try:
            req = urllib.request.Request(url, data=body,
                                         headers=_webhook_headers(body), method="POST")
            with urllib.request.urlopen(req, timeout=WEBHOOK_TIMEOUT_SEC) as resp:
                if 200 <= resp.status < 300:
                    return
                error = f"HTTP {resp.status}"
        except urllib.error.HTTPError as e:
            error = f"HTTP {e.code}"
        except (urllib.error.URLError, OSError, ValueError) as e:
            error = f"{type(e).__name__}: {e}"
        if attempt < attempts:
            time.sleep(_retry_delay(attempt))
    _journal_notify_error("webhook", _redact_url(url), error)


def _dispatch_webhooks(event: str, payload: dict):
    """Deliver one event to every configured URL (same body, signed per body)."""
    if not WEBHOOK_URLS:
        return
    try:
        body = json.dumps({"event": event, "ts": events.utc_now(), **payload},
                          ensure_ascii=False).encode("utf-8")
    except (TypeError, ValueError) as e:
        _journal_notify_error("webhook", "", f"payload not serializable: {e}")
        return
    for url in WEBHOOK_URLS:
        _post_webhook(url, body)


# --- telegram channel ---------------------------------------------------------------

def _send_telegram(text: str):
    """One sendMessage call. Never raises; failures are journaled without the token."""
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    data = urllib.parse.urlencode(
        {"chat_id": TELEGRAM_CHAT_ID, "text": text[:TELEGRAM_MAX_TEXT]}
    ).encode("utf-8")
    try:
        req = urllib.request.Request(url, data=data, method="POST")
        with urllib.request.urlopen(req, timeout=WEBHOOK_TIMEOUT_SEC) as resp:
            if 200 <= resp.status < 300:
                return
            error = f"HTTP {resp.status}"
    except urllib.error.HTTPError as e:
        error = f"HTTP {e.code}"
    except (urllib.error.URLError, OSError, ValueError) as e:
        error = f"{type(e).__name__}: {e}"
    # belt and suspenders: an exception message must never carry the token
    if TELEGRAM_BOT_TOKEN:
        error = str(error).replace(TELEGRAM_BOT_TOKEN, "***")
    _journal_notify_error("telegram", _TELEGRAM_URL_DISPLAY, error)


# --- public entry point --------------------------------------------------------------

def notify_cycle(ok: bool, stats: dict | None = None, error: str | None = None) -> None:
    """Announce one sync cycle on every enabled channel.

    ``ok`` picks the event: success sends ``sync.completed`` with the stats
    payload, failure sends ``sync.error`` with ``{"error": ...}``. The telegram
    text is formatted from the same inputs (counts + duration on success, a
    short error summary on failure). Both channels are no-ops when their env is
    unset, and the enabled flags are checked BEFORE any formatting or IO.
    Never raises: delivery failures are journaled as ``notify_error``.
    """
    try:
        _notify_cycle(ok, stats if isinstance(stats, dict) else {}, error)
    except Exception:
        # defensive: the poll loop must not die over a notification
        pass


def _notify_cycle(ok: bool, stats: dict, error: str | None):
    webhook_on = bool(WEBHOOK_URLS)
    telegram_on = bool(TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID)
    if not webhook_on and not telegram_on:
        return
    if webhook_on:
        if ok:
            _dispatch_webhooks("sync.completed", stats)
        else:
            _dispatch_webhooks("sync.error", {"error": str(error or "unknown error")})
    if telegram_on:
        _send_telegram(_format_success(stats) if ok else _format_failure(error))
