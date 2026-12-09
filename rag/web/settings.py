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

from rag.api.settings import API_KEYS  # reuse the API key contract (and its validation)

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