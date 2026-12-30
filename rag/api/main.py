"""RAG API: retrieval-only search over the index (no generation).

Hybrid (stage 6): a dense channel (cosine over MiniLM in the `code` collection)
plus a lexical channel (BM25-sparse in the `code_lex` collection), merged — RRF
on this side. The sparse formats and the deterministic BM25 dictionary live in
`rag.lexical` — a single copy shared with the indexer, otherwise the ids of the
query terms will not match the ids in the index and the lexical channel becomes
garbage.

The topology is additive: `code` is not touched; if `code_lex` is missing or
its config differs from the expected one, the lexical channel is simply
disabled and dense works.

Contract (live staging): GET /health without a key; POST /status, POST /search
with the `x-api-key` header. Context budget <= 2048 real BPE tokens (tiktoken
o200k_base), Top-K defaults to 3. Embeddings on CPU, the image gets 0.4 cores.

Layout: this module only assembles the FastAPI app. Endpoints are in
``rag.api.routes``, the pipeline logic in ``rag.api.services``, configuration
in ``rag.api.settings`` + ``rag.config``, process-wide singletons (Qdrant
client, embedding model, reranker) in ``rag.api.deps``. Started with
``uvicorn rag.api.main:app``.

Quotas (epic TB-64, item 4): the authenticated endpoints /search, /status and
the document surface (/documents, /documents/list, /documents/related) go
through the ASGI quota middleware below -- a per-principal request rate
limit (``RAG_RATE_LIMIT_RPM``) and a daily token quota
(``RAG_QUOTA_TOKENS_PER_DAY``), both off by default. /health carries no key
and is never limited; /metrics is deliberately left unlimited (monitoring
scrapers; the contract grants the discretion). With the Agent Memory feature
on (``RAG_LESSONS_ENABLED``, ADR-0004) the seven /lessons* paths join the
middleware scope and /lessons/search delivers tokens like /search; with the
feature off the router is not registered and the behaviour is unchanged.
"""
import json
import time

from fastapi import FastAPI

from rag import __version__, config, events, quotas
from rag.api import deps, settings
from rag.api.routes import documents, health, metrics, retrieval, search, status

app = FastAPI(title="RAG API", version=__version__)
app.include_router(health.router)
app.include_router(status.router)
app.include_router(search.router)
app.include_router(retrieval.router)
app.include_router(documents.router)
app.include_router(metrics.router)


# ---------------- quota enforcement (epic TB-64, item 4) ----------------
#
# The middleware guards the authenticated endpoints with the key ALREADY
# resolved: an unknown key passes through untouched (the route answers its
# 401), so the 401 shape is unchanged. With both settings off (the default)
# the middleware is a passthrough -- no auth lookup, no state, no storage
# query: the byte-for-byte historical behaviour. The settings are read live
# from rag.config, so a flip is honored without a restart.
#
# Scope: /search, /status, the document surface /documents +
# /documents/list + /documents/related and the retrieval registry
# /retrieval/providers (the contract's keyed endpoints). /health has no
# key (never limited); /metrics is left unlimited on purpose -- monitoring
# scrapers must not be rate-limited (the contract grants the discretion).
# The Agent Memory paths (ADR-0004) join the scope ONLY with the feature on:
# with RAG_LESSONS_ENABLED off the router is not registered and the paths
# must not consume quota state at all (byte-for-byte historical behaviour).

_QUOTA_PATHS = frozenset({"/search", "/status", "/documents", "/documents/list",
                          "/documents/related", "/retrieval/providers"})

# The endpoints whose ANSWER carries the delivered tokens: the daily quota
# records them after a successful response (the /search pattern).
_TOKEN_PATHS = frozenset({"/search"})

if settings.LESSONS_ENABLED:
    _QUOTA_PATHS = _QUOTA_PATHS | frozenset({
        "/lessons", "/lessons/search", "/lessons/update",
        "/lessons/confirm", "/lessons/invalidate",
        "/lessons/contradictions", "/lessons/feedback"})
    _TOKEN_PATHS = _TOKEN_PATHS | frozenset({"/lessons/search"})


def _seconds_to_utc_midnight() -> int:
    """Seconds until the UTC day change (the token quota resets then)."""
    return max(1, int(86400 - (time.time() % 86400)))


async def _send_429(send, retry_after: int, detail: str) -> None:
    """The 429 answer in the API's error style (``{"detail": ...}``) plus the
    ``Retry-After`` header (seconds until the limit window resets)."""
    body = json.dumps({"detail": detail}).encode("utf-8")
    await send({
        "type": "http.response.start",
        "status": 429,
        "headers": [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode("latin-1")),
            (b"retry-after", str(max(0, int(retry_after))).encode("latin-1")),
        ],
    })
    await send({"type": "http.response.body", "body": body})


def _record_delivered_tokens(principal_name: str, status_code: int,
                             body: bytes) -> None:
    """Record the response's ``tokens`` field into the day consumption.

    Best effort: a non-200 answer, an unreadable body or a missing field is
    simply not recorded -- the guard must never break a response.
    """
    if status_code != 200 or not body:
        return
    try:
        used = int(json.loads(body).get("tokens") or 0)
    except Exception:
        return
    if used > 0:
        quotas.record_tokens(principal_name, used)


class _QuotaMiddleware:
    """Per-principal rate limit + daily token quota on the keyed endpoints.

    Order per request: rate limit first (the request itself is the guarded
    resource), then the token quota pre-check (rejection BEFORE the search
    runs, so an over-quota principal does not burn embeddings), then the
    answer passes through; on a successful /search the delivered ``tokens``
    field is recorded into the principal's day consumption.
    """

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("path") not in _QUOTA_PATHS:
            await self.app(scope, receive, send)
            return
        rpm = int(getattr(config, "RATE_LIMIT_RPM", 0) or 0)
        quota = int(getattr(config, "QUOTA_TOKENS_PER_DAY", 0) or 0)
        if rpm <= 0 and quota <= 0:
            await self.app(scope, receive, send)
            return
        # the same lookup the route's key check does; an unknown key passes
        # through and the route answers its 401 unchanged
        key = ""
        for name, value in scope.get("headers") or []:
            if name == b"x-api-key":
                key = value.decode("utf-8", "replace")
                break
        principal = deps.get_acl_store().authenticate(key)
        if principal is None:
            await self.app(scope, receive, send)
            return
        if rpm > 0:
            allowed, retry_after = quotas.check_rate_limit(principal.name)
            if not allowed:
                await _send_429(
                    send, retry_after,
                    f"rate limit exceeded: {rpm} requests per minute")
                return
        if quota > 0 and quotas.token_quota_exceeded(principal.name):
            await _send_429(
                send, _seconds_to_utc_midnight(),
                f"token quota exceeded: {quota} tokens per day")
            return
        if scope.get("path") not in _TOKEN_PATHS:
            await self.app(scope, receive, send)
            return
        # /search (and /lessons/search with the feature on): buffer the
        # answer to record the delivered tokens -- the quota is measured in
        # response tokens, which only the answer carries
        captured = {"status": 0, "body": bytearray()}

        async def send_wrapped(message):
            mtype = message.get("type")
            if mtype == "http.response.start":
                captured["status"] = message.get("status", 0)
            elif mtype == "http.response.body":
                captured["body"].extend(message.get("body", b""))
                if not message.get("more_body", False):
                    _record_delivered_tokens(
                        principal.name, captured["status"], bytes(captured["body"]))
            await send(message)

        await self.app(scope, receive, send_wrapped)


app.add_middleware(_QuotaMiddleware)


@app.on_event("startup")
def _warn_unscoped_keys():
    """Journal a startup warning for unscoped (full-access) API keys.

    TB-59 phase 1 key lifecycle (confirmed by the owner 2026-12-11): legacy
    keys without scopes keep working (backward compatibility) but are marked
    -- the journal carries the warning here, /status lists the names. Only
    names (env keys resolve to irreversible fingerprints) ever reach the log;
    secrets stay in the store.
    """
    unscoped = [p.name for p in deps.ACL_STORE.unscoped_principals()]
    if not unscoped:
        return
    message = ("unscoped API keys have full access to the whole index: "
               + ", ".join(unscoped))
    print(f"[acl] warning: {message}", flush=True)
    events.append_event("api", {
        "type": "acl_warning",
        "component": "api",
        "operation": "startup",
        "source": None,
        "message": message,
        "request_id": None,
    })


@app.on_event("startup")
def _check_acl_file_permissions():
    """Journal a warning when the ACL file is group/other readable (POSIX).

    One event per service start (the hot-reload path in deps journals its own
    on every successful rebuild); the event carries the path and the mode
    only, never a secret value. On Windows the check is skipped: there is no
    POSIX mode to inspect.
    """
    deps._journal_acl_file_permissions(settings.ACL_FILE.strip())


# ---------------- agent memory / lessons learned (ADR-0004) ----------------
#
# Additive and OFF by default: with RAG_LESSONS_ENABLED unset the lessons
# router is NOT registered (the /lessons* paths do not exist -- 404), the
# lessons file is never opened and the dense collection is never created, so
# the behaviour is byte-for-byte the historical one. With the feature on the
# five paths join the quota middleware scope (above) and /lessons/search
# delivers tokens like /search.

if settings.LESSONS_ENABLED:
    from rag import lessons as lessons_core
    from rag.api.routes import lessons as lessons_routes
    from rag.api.services import lessons as lessons_svc

    app.include_router(lessons_routes.router)

    @app.on_event("startup")
    def _lessons_startup():
        """Fail-fast read of the lessons store, then best-effort accelerator.

        A broken or unreadable lessons file stops the api at startup (the
        RAG_ACL_FILE pattern: with the feature enabled a corrupt store must
        never run). The dense collection guarantee and the point reconcile
        are best effort -- a vector store outage degrades lessons search to
        the in-process BM25 channel, never the startup (JSON is the truth,
        the collection the accelerator).
        """
        try:
            lessons_core.load_store(settings.LESSONS_FILE)
        except lessons_core.LessonStoreError as e:
            raise RuntimeError(f"lessons store is broken: {e}") from None
        lessons_svc.ensure_ready()
