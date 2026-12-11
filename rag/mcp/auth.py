"""Per-client identity for the RAG MCP server (TB-59 phase 2).

The MCP client presents its own RAG API key — the same keys the REST API
accepts (legacy env keys or named scoped keys from the ACL file). The MCP
server does not validate the key: the API is the single enforcement point,
and the phase-1 scopes (rag.acl) apply unchanged. The server only forwards
the key and marks anonymous traffic (service-key fallback) in the API
journal, so "everything under the first key" stops being invisible.

Identity binding for the streamable-http transport happens at connection
time: the client sends ``Authorization: Bearer <key>`` (or ``X-API-Key``)
on the initialize request; the session task spawned for that request
inherits the key through a ContextVar, so every tool call in the session
forwards that key to the API. With RAG_MCP_REQUIRE_KEY=on a keyless request
is rejected with 401 before a session is created; with the flag off the
service-key fallback stays and is journaled as channel ``mcp-anon``.

For the stdio transport the key comes from RAG_MCP_API_KEY in the client's
own environment: the server process belongs to the client and the key never
leaves its machine. With RAG_MCP_REQUIRE_KEY=on stdio refuses to start
without that variable.
"""
from __future__ import annotations

import os
from contextvars import ContextVar
from typing import Mapping

# The client key of the current MCP session. The streamable-http session task
# is spawned during the initialize request, so it inherits whatever the
# middleware set for that request; later requests in the same session keep
# using it — identity is bound at connection time.
CLIENT_KEY: ContextVar[str] = ContextVar("rag_mcp_client_key", default="")

_TRUTHY = ("1", "true", "yes", "on")


def require_key_enabled() -> bool:
    """RAG_MCP_REQUIRE_KEY, read per request so tests can flip it live."""
    return os.environ.get("RAG_MCP_REQUIRE_KEY", "").strip().lower() in _TRUTHY


def extract_key(headers: Mapping[str, str]) -> str:
    """The client key from request headers; empty string when absent.

    Accepts both ``Authorization: Bearer <key>`` (the MCP convention) and
    ``X-API-Key: <key>`` (the REST API header). The caller lowercases the
    mapping keys; header values are used as-is (trimmed).
    """
    auth = headers.get("authorization", "")
    if auth[:7].lower() == "bearer ":
        return auth[7:].strip()
    return headers.get("x-api-key", "").strip()


def resolve_call(service_key: str, stdio_key: str = "") -> tuple[str, str]:
    """(api_key, journal_channel) for the current call.

    A client key — per-session via CLIENT_KEY, or the stdio RAG_MCP_API_KEY —
    is forwarded as-is and journaled as channel ``mcp``. Without one the
    service key is used and the call is marked ``mcp-anon``. The fallback is
    reachable only when RAG_MCP_REQUIRE_KEY is off: the middleware rejects
    keyless requests otherwise, and stdio refuses to start without a key.
    """
    client_key = CLIENT_KEY.get() or stdio_key
    if client_key:
        return client_key, "mcp"
    return service_key, "mcp-anon"


class ClientKeyMiddleware:
    """ASGI middleware binding the client key to the session, or rejecting.

    Wraps the FastMCP streamable-http app. For HTTP requests it reads the
    client key into CLIENT_KEY — the session task inherits it when it is
    spawned during initialize; with RAG_MCP_REQUIRE_KEY=on a keyless request
    gets a 401 before a session is created. Non-HTTP scopes (lifespan) pass
    through untouched. The key is never logged.
    """

    def __init__(self, app, require_key: bool | None = None):
        self.app = app
        # None = read RAG_MCP_REQUIRE_KEY per request (tests can flip it).
        self._require_key = require_key

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        headers = {
            k.decode("latin-1").lower(): v.decode("latin-1")
            for k, v in scope.get("headers", [])
        }
        key = extract_key(headers)
        if not key:
            required = (
                require_key_enabled() if self._require_key is None
                else self._require_key
            )
            if required:
                await _reject(send)
                return
            # Service-key fallback: the call is marked mcp-anon downstream.
            await self.app(scope, receive, send)
            return
        token = CLIENT_KEY.set(key)
        try:
            await self.app(scope, receive, send)
        finally:
            CLIENT_KEY.reset(token)


async def _reject(send) -> None:
    body = (
        b'{"detail":"missing API key: send Authorization: Bearer <key> '
        b'(RAG_MCP_REQUIRE_KEY is on)"}'
    )
    await send({
        "type": "http.response.start",
        "status": 401,
        "headers": [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode()),
        ],
    })
    await send({"type": "http.response.body", "body": body})