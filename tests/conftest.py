"""Shared pytest fixtures.

The API settings module refuses to import without a configured key
(``RAG_API_KEYS``/``RAG_API_KEY``) — the test suite provides a dummy one
before any rag.* import so pure-logic tests run without any secret handling.

The web panel settings (``RAG_WEB_SESSION_SECRET``, ``RAG_WEB_USERS``) are
likewise read once at import time; dummy values are set here before any
rag.web import. The password hashes are computed inline with hashlib so the
fixture does not depend on import order (rag.web.auth imports settings).
"""
import hashlib
import json
import os
import sys

# repo root on sys.path so `import rag.*` works from a source checkout
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

os.environ["RAG_API_KEYS"] = os.environ.get("RAG_API_KEYS") or "test-key-do-not-use-123456"
# web panel: force-set the dummies so a developer's real RAG_WEB_* env never
# leaks into the test session (and login tests always find the dummy users)
os.environ["RAG_WEB_SESSION_SECRET"] = "test-session-secret-not-for-prod"


def _hash(password: str) -> str:
    salt = bytes(range(16))  # deterministic salt: test-only dummies
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt, 1000)
    return f"pbkdf2_sha256$1000${salt.hex()}${digest.hex()}"


os.environ["RAG_WEB_USERS"] = json.dumps({
    "admin": {"password_hash": _hash("admin-test-pass"),
              "role": "manage", "sensitive": True},
    "viewer": {"password_hash": _hash("viewer-test-pass"),
               "role": "view"},
})