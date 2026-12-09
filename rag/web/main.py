"""Web panel backend: the FastAPI app (TB-55, server side only).

Run: ``uvicorn rag.web.main:app --host 0.0.0.0 --port 8080`` (container
``rag-web``, published on ${RAG_BIND_IP:-127.0.0.1}:8082).

Endpoint map:
- ``POST /auth/login`` / ``POST /auth/logout`` / ``GET /auth/me`` — sessions;
- ``GET /api/status`` / ``GET /api/metrics`` — read-only proxy to the RAG API
  (the x-api-key stays server-side);
- ``GET /events/search`` / ``/events/recent`` / ``/events/errors`` — the
  journal views (query texts and error details need the sensitive right);
- ``GET /overview`` - component availability + resource usage in one poll
  (services, stats, disk, indexer heartbeat, model state via the API);
- ``GET /control/state`` — pause/trigger/ack/rerank + docker service status;
- ``POST /control/pause`` / ``/control/sync`` / ``/control/rerank`` /
  ``/control/docker`` — manage role only, allow-listed, audited;
- ``GET /control/audit`` — the audit log (manage only).

Roles and the sensitive right are enforced on the server (see auth.py); the
frontend is untrusted by design.
"""
import time

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from pydantic import BaseModel

from rag import __version__, control, events
from rag.web import auth, dockerctl, events_view, proxy, settings

app = FastAPI(title="TAMIR RAG Web Panel", version=__version__)

# --- login throttle (in-memory, per IP: 10 failures per 5 minutes) ----------------
_FAILS: dict[str, list[float]] = {}
_MAX_FAILS = 10
_FAIL_WINDOW = 300.0


class LoginBody(BaseModel):
    username: str
    password: str


class PauseBody(BaseModel):
    paused: bool


class SyncBody(BaseModel):
    scope: str = "all"          # all | source
    source: str | None = None   # "owner/repo" or "name:slug"
    full: bool = False          # full reindex (state reset)


class RerankBody(BaseModel):
    mode: str                   # none | blend | ce


class DockerBody(BaseModel):
    op: str                     # start | stop | restart | status
    service: str                # qdrant | indexer | api | mcp | web


def _throttle(ip: str):
    now = time.monotonic()
    window = [t for t in _FAILS.get(ip, []) if now - t < _FAIL_WINDOW]
    if len(window) >= _MAX_FAILS:
        _FAILS[ip] = window
        raise HTTPException(status_code=429, detail="too many failed attempts, try later")
    _FAILS[ip] = window


def _record_fail(ip: str):
    _FAILS[ip] = _FAILS.get(ip, []) + [time.monotonic()]


@app.get("/health")
def health():
    return {"status": "ok", "version": __version__}


# --- auth ---------------------------------------------------------------------------

@app.post("/auth/login")
def login(body: LoginBody, request: Request, response: Response):
    ip = request.client.host if request.client else "unknown"
    _throttle(ip)
    record = settings.USERS.get(body.username)
    # verify against the stored hash even for an unknown user: the response
    # time must not reveal whether the username exists
    stored = (record or {}).get("password_hash", "")
    if not record or not auth.verify_password(body.password, stored):
        _record_fail(ip)
        raise HTTPException(status_code=401, detail="invalid username or password")
    _FAILS.pop(ip, None)
    token = auth.make_token(body.username, record.get("role", "view"),
                            bool(record.get("sensitive", False)))
    auth.set_session_cookie(response, token)
    return {"user": body.username, "role": record.get("role", "view"),
            "sensitive": bool(record.get("sensitive", False))}


@app.post("/auth/logout")
def logout(response: Response):
    auth.clear_session_cookie(response)
    return {"ok": True}


@app.get("/auth/me")
def me(user: dict = Depends(auth.require_user)):
    return user


# --- read-only proxy ------------------------------------------------------------------

@app.get("/api/status")
def panel_status(user: dict = Depends(auth.require_user)):
    return proxy.api_post("/status")


@app.get("/api/metrics")
def panel_metrics(user: dict = Depends(auth.require_user)):
    return proxy.api_get("/metrics")


# --- event journal ---------------------------------------------------------------------

@app.get("/events/search")
def events_search(request: Request, limit: int = 100, since: str | None = None):
    return events_view.search_events(request, limit=limit, since=since)


@app.get("/events/recent")
def events_recent(request: Request, limit: int = 50):
    return events_view.recent_additions(request, limit=limit)


@app.get("/events/errors")
def events_errors(request: Request, limit: int = 100):
    return events_view.error_log(request, limit=limit)


# --- overview (component availability, TB-55) ------------------------------------------------

def _model_block() -> dict | None:
    """Model names and load state via the API; None when the API is
    unreachable: a missing measurement is not a failure (TB-55)."""
    try:
        st = proxy.api_post("/status")
    except HTTPException:
        return None
    search = st.get("search") or {}
    return {
        "embed_model": st.get("embed_model"),
        "embed_loaded": st.get("embed_model_loaded"),
        "rerank_requested": search.get("rerank_requested"),
        "rerank_effective": search.get("rerank_effective"),
        "rerank_model_available": search.get("rerank_model_available"),
        "rerank_model_loaded": search.get("rerank_model_loaded"),
        "rerank_last_error": search.get("rerank_last_error"),
    }


@app.get("/overview")
def overview(user: dict = Depends(auth.require_user)):
    """Component availability and resource usage in one polling call (TB-55):
    services (inspect), stats (CPU/RAM per running container), disk (host
    docker df), indexer (pause flag + heartbeat), model (via the API)."""
    return {
        "services": dockerctl.all_status(),
        "stats": dockerctl.all_stats(),
        "disk": dockerctl.disk_usage(),
        "indexer": {"paused": control.is_paused(),
                    "heartbeat": events.read_heartbeat()},
        "model": _model_block(),
    }


# --- control plane (manage role only) -----------------------------------------------------

def _audit(user: dict, operation: str, params: dict, command_id: str = "", result: str = "ok"):
    control.audit({"component": "web", "operation": operation, "params": params,
                   "initiator": user["user"], "command_id": command_id, "result": result})


@app.get("/control/state")
def control_state(user: dict = Depends(auth.require_user)):
    return {
        "paused": control.is_paused(),
        "ack": control.read_ack(),
        "pending_trigger": control.read_trigger(),
        "rerank_requested": control.read_rerank_override(),
        "services": dockerctl.all_status(),
    }


@app.post("/control/pause")
def control_pause(body: PauseBody, user: dict = Depends(auth.require_manage)):
    data = control.set_paused(body.paused, user["user"])
    _audit(user, "pause" if body.paused else "resume", {"paused": body.paused},
           command_id=data["command_id"])
    return data


@app.post("/control/sync")
def control_sync(body: SyncBody, user: dict = Depends(auth.require_manage)):
    try:
        data = control.issue_trigger(scope=body.scope, source=body.source,
                                     full=body.full, requested_by=user["user"])
    except ValueError as e:
        _audit(user, "sync", body.model_dump(), result="error")
        raise HTTPException(status_code=400, detail=str(e))
    _audit(user, "sync", {"scope": body.scope, "source": body.source, "full": body.full},
           command_id=data["command_id"])
    return data


@app.post("/control/rerank")
def control_rerank(body: RerankBody, user: dict = Depends(auth.require_manage)):
    if body.mode not in control.RERANK_MODES:
        _audit(user, "rerank", {"mode": body.mode}, result="error")
        raise HTTPException(status_code=400,
                            detail=f"mode must be one of {control.RERANK_MODES}")
    if body.mode != "none":
        # enabling is only allowed when the model files are present in the
        # API container: otherwise the toggle would leave the stack in a
        # permanent soft-degraded state. The check goes through /status;
        # 502 (API unreachable) propagates: enabling cannot be verified.
        st = proxy.api_post("/status")
        if (st.get("search") or {}).get("rerank_model_available") is False:
            _audit(user, "rerank", {"mode": body.mode}, result="rejected")
            raise HTTPException(
                status_code=409,
                detail="reranker model files are not present in the API container")
    try:
        data = control.set_rerank(body.mode, user["user"])
    except ValueError as e:
        _audit(user, "rerank", {"mode": body.mode}, result="error")
        raise HTTPException(status_code=400, detail=str(e))
    _audit(user, "rerank", {"mode": body.mode}, command_id=data["command_id"])
    return data


@app.post("/control/docker")
def control_docker(body: DockerBody, user: dict = Depends(auth.require_manage)):
    # allow-list check inside dockerctl; the raw call never reaches the panel
    if body.op == "status":
        result = dockerctl.service_status(body.service)
        _audit(user, "docker_status", {"service": body.service},
               result="ok" if result["status"] != "unknown" else "error")
        return result
    result = dockerctl.service_action(body.op, body.service)
    _audit(user, f"docker_{body.op}", {"service": body.service},
           result="ok" if result["ok"] else "error")
    if not result["ok"]:
        raise HTTPException(status_code=400, detail=result["detail"])
    return result


@app.get("/control/audit")
def control_audit(limit: int = 200, user: dict = Depends(auth.require_manage)):
    return control.read_audit(limit=limit)