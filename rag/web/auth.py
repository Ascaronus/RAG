"""Authentication and sessions for the web panel (TB-55).

Password storage: PBKDF2-HMAC-SHA256 (stdlib only), constant-time compare.
Sessions: a signed cookie — ``base64url(payload).base64url(hmac_sha256)``
where payload is ``{"u": user, "r": role, "s": sensitive, "e": exp_epoch}``.
No server-side session store to lose on restart; revocation happens by
rotating ``RAG_WEB_SESSION_SECRET`` (documented) or by expiry.

Roles: ``view`` (read-only panel), ``manage`` (control actions). The
``sensitive`` flag is a separate per-user right: full query texts and error
details in the event journal. Both are checked on the server for every
privileged request — the frontend is untrusted.
"""
import base64
import hashlib
import hmac
import json
import secrets
import time

from fastapi import HTTPException, Request, Response

from rag.web import settings, users

PBKDF2_ITERATIONS = 200_000


# --- password hashing -----------------------------------------------------------

def hash_password(password: str, iterations: int = PBKDF2_ITERATIONS) -> str:
    """``pbkdf2_sha256$iterations$salt_hex$hash_hex`` (for RAG_WEB_USERS)."""
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return f"pbkdf2_sha256${iterations}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    """Constant-time verification against a stored hash."""
    try:
        scheme, iters, salt_hex, hash_hex = stored.split("$")
        if scheme != "pbkdf2_sha256":
            return False
        digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"),
                                     bytes.fromhex(salt_hex), int(iters))
        return hmac.compare_digest(digest.hex(), hash_hex)
    except (ValueError, TypeError):
        return False


# --- session cookie ---------------------------------------------------------------

def _sign(payload_b64: str) -> str:
    sig = hmac.new(settings.SESSION_SECRET.encode("utf-8"),
                   payload_b64.encode("ascii"), hashlib.sha256).digest()
    return base64.urlsafe_b64encode(sig).decode("ascii").rstrip("=")


def make_token(user: str, role: str, sensitive: bool, ttl_hours: int | None = None) -> str:
    if ttl_hours is None:
        ttl_hours = settings.SESSION_TTL_HOURS
    exp = int(time.time()) + ttl_hours * 3600
    payload = {"u": user, "r": role, "s": bool(sensitive), "e": exp}
    payload_b64 = base64.urlsafe_b64encode(json.dumps(payload).encode("utf-8")).decode("ascii").rstrip("=")
    return f"{payload_b64}.{_sign(payload_b64)}"


def read_token(token: str) -> dict | None:
    """Validate signature and expiry; None when invalid (missing != forged)."""
    try:
        payload_b64, sig = token.split(".", 1)
        if not hmac.compare_digest(sig, _sign(payload_b64)):
            return None
        padded = payload_b64 + "=" * (-len(payload_b64) % 4)
        payload = json.loads(base64.urlsafe_b64decode(padded))
        if not isinstance(payload, dict) or payload.get("e", 0) < time.time():
            return None
        return payload
    except (ValueError, TypeError):
        return None


def set_session_cookie(response: Response, token: str):
    response.set_cookie(
        settings.COOKIE_NAME, token,
        max_age=settings.SESSION_TTL_HOURS * 3600,
        httponly=True, samesite="strict", secure=settings.COOKIE_SECURE,
        path="/",
    )


def clear_session_cookie(response: Response):
    response.delete_cookie(settings.COOKIE_NAME, path="/")


# --- FastAPI dependencies ----------------------------------------------------------

def current_user(request: Request) -> dict | None:
    """The authenticated user ``{"user", "role", "sensitive"}`` or None."""
    token = request.cookies.get(settings.COOKIE_NAME)
    if not token:
        return None
    payload = read_token(token)
    if payload is None:
        return None
    user = payload.get("u", "")
    record = users.lookup(user)
    if not record:  # removed or disabled (env or users.json): the session dies with it
        return None
    return {
        "user": user,
        "role": record.get("role", "view"),
        # the right is read from the current config, not from the (possibly old) cookie
        "sensitive": bool(record.get("sensitive", False)),
    }


def require_user(request: Request) -> dict:
    user = current_user(request)
    if user is None:
        raise HTTPException(status_code=401, detail="authentication required")
    return user


def require_manage(request: Request) -> dict:
    user = require_user(request)
    if user["role"] != "manage":
        raise HTTPException(status_code=403, detail="manage role required")
    return user