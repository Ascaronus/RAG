"""Web panel settings (env read once at import time).

Users are defined in ``RAG_WEB_USERS`` as JSON:
``{"admin": {"password_hash": "pbkdf2_sha256$200000$<salt_hex>$<hash_hex>",
            "role": "manage", "sensitive": true}}``.
``role`` is ``view`` or ``manage``; ``sensitive`` (default false) unlocks the
full query texts and error details in the event journal — TB-55 makes that a
separate right, not part of the role. Generate a hash with
``python -m rag.web.tools <password>``.

``RAG_WEB_SESSION_SECRET`` signs the session cookies; the service refuses to
start without it (an unsigned panel would be an open door).
"""
import json
import os

from rag.secrets import resolve_secret_file_refs

# Credential bootstrap (Docker-secrets style): every ``<BASE>_FILE`` with a
# non-empty path fills ``<BASE>`` when the direct value is unset, before the
# panel settings are read below. Only the reference NAMES reach the log,
# never the values; a reference to an unreadable file is a warning, not a
# crash. (The API settings module runs the same bootstrap when it is
# imported below; the pass is idempotent.) RAG_LESSONS_FILE is excluded from
# the scan: it is the PATH of the lessons JSON store (ADR-0004), not a
# secret reference (same exclusion as in rag/api/settings.py).
_secret_scan = {k: v for k, v in os.environ.items()
                if k != "RAG_LESSONS_FILE"}
_resolved_refs, _ref_warnings = resolve_secret_file_refs(_secret_scan)
if _resolved_refs:
    os.environ.update(_resolved_refs)
    print(f"[secrets] resolved {len(_resolved_refs)} secret file reference(s): "
          + ", ".join(sorted(_resolved_refs)), flush=True)
for _w in _ref_warnings:
    print(f"[secrets] warning: {_w} points to an unreadable file; skipped",
          flush=True)

from rag.api.settings import API_KEYS  # noqa: E402  (reuse the API key contract (and its validation))

USERS: dict = {}
try:
    _raw = os.environ.get("RAG_WEB_USERS", "").strip()
    if _raw:
        _parsed = json.loads(_raw)
        if isinstance(_parsed, dict):
            USERS = _parsed
except ValueError:
    USERS = {}

SESSION_SECRET = os.environ.get("RAG_WEB_SESSION_SECRET", "").strip()
if not SESSION_SECRET:
    raise RuntimeError("not_configured: set RAG_WEB_SESSION_SECRET (long random string)")

SESSION_TTL_HOURS = max(1, int(os.environ.get("RAG_WEB_SESSION_TTL_HOURS", "12")))
COOKIE_NAME = "rag_web_session"
# behind a TLS reverse proxy the cookie must be Secure; enable explicitly
COOKIE_SECURE = os.environ.get("RAG_WEB_COOKIE_SECURE", "").strip().lower() in ("1", "true", "yes")

# the RAG API to proxy to; the first configured key is used server-side only
API_URL = os.environ.get("RAG_API_URL", "http://api:8080").rstrip("/")
API_KEY = sorted(API_KEYS)[0] if API_KEYS else ""

# docker container names (docker-compose container_name convention)
CONTAINER_NAMES = {
    "qdrant": "rag-qdrant",
    "indexer": "rag-indexer",
    "api": "rag-api",
    "mcp": "rag-mcp",
    "web": "rag-web",
}