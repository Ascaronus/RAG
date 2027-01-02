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
- ``GET /connection`` - endpoints + copyable client config snippets (any
  authenticated user; full API keys only with the sensitive right);
- ``GET /resources`` - per-service limits/usage/recommendations;
  ``POST /resources`` - apply + persist a selection (manage role only);
- ``GET /control/state`` — pause/trigger/ack/rerank + docker service status;
- ``POST /control/pause`` / ``/control/sync`` / ``/control/rerank`` /
  ``/control/docker`` — manage role only, allow-listed, audited;
- ``GET /control/acl/keys`` / ``POST /control/acl/keys`` /
  ``PUT /control/acl/keys/{name}`` / ``DELETE /control/acl/keys/{name}`` /
  ``POST /control/acl/keys/{name}/rotate`` -
  manage role only, scoped API keys on the ACL file (audited);
- ``GET /control/users`` / ``POST /control/users`` /
  ``PUT /control/users/{name}`` / ``DELETE /control/users/{name}`` -
  manage role only, the merged panel user store (audited; password
  hashes never leave the server);
- ``GET /control/schedule`` / ``PUT /control/schedule`` - the effective
  indexing schedule, per field {value, source: control|env|default};
  the PUT is manage-only, partial, audited;
- ``GET /control/sources`` / ``PUT /control/sources`` - the registered
  sources with enabled flags and /status freshness; the PUT replaces the
  disabled list (manage-only, audited);
- ``GET /control/mcp-tools`` / ``PUT /control/mcp-tools`` - the MCP tool
  set (mcp_tools.json on the control volume, runtime-filtered by the
  server; the PUT is manage-only, audited);
- ``GET /control/models`` / ``PUT /control/models`` - the embedding-model
  plan (models.json on the control volume; the GET also reports the
  effective plan from the API and the known-models menu; the PUT is
  manage-only, audited; applying a plan needs an indexer restart plus a
  full re-index);
- ``GET /control/backups`` / ``POST /control/backups`` /
  ``POST /control/backups/{name}/restore`` - backup bundles on the
  rag-backups volume (the writes are manage-only and audited; a restore
  requires {"confirm": true});
- ``GET /control/progress`` - indexer heartbeat, pause state, pending
  command and the recent run_progress events;
- ``GET /control/processors`` - document processors, custom handlers,
  supported extensions and the OCR-configured flag;
- ``GET /control/audit`` — the audit log (manage only).

Roles and the sensitive right are enforced on the server (see auth.py); the
frontend is untrusted by design.
"""
import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request, Response
from pydantic import BaseModel

from rag import __version__, control, events, plugins
from rag.web import (acl_keys, auth, backups, clients, dockerctl, events_view,
                     mcp_tools_view, models_view, progress, processors_view,
                     proxy, resources, retrieval_view, schedule_view,
                     sources_view, users)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Startup: load third-party plugins, re-apply the persisted resource
    selections (best-effort).

    ``docker update`` does not survive container recreation, so the panel
    re-applies resources.json on every start. Any failure is logged inside
    resources.reapply_selected() and never blocks the application start.
    Plugins are loaded the same way: ``plugins.load_plugins()`` isolates
    every entry point failure, so a broken plugin never blocks the start."""
    plugins.load_plugins()
    resources.reapply_selected()
    yield


app = FastAPI(title="RAG Web Panel", version=__version__, lifespan=lifespan)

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


class ResourcesBody(BaseModel):
    service: str                # qdrant | indexer | api | mcp | web
    cpus: float | None = None   # at least one of cpus/memory_mb is required
    memory_mb: float | None = None


class KeyCreateBody(BaseModel):
    # the secret is never taken from the client: the panel generates it
    name: str
    kb: list[str] = []          # at least one scope value is required
    source: list[str] = []
    repo: list[str] = []


class KeyUpdateBody(BaseModel):
    # scopes only: the name and the secret of the key stay unchanged
    kb: list[str] = []          # at least one scope value must remain
    source: list[str] = []
    repo: list[str] = []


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
    record = users.lookup(body.username)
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
    unreachable: a missing measurement is not a failure (TB-55).

    Additive ``embed_models`` keys (plan item 34): the planned
    model->collection entries and the default entry name, mirrored from the
    API /status section; empty/None when the API reports no plan (older
    API) -- the historical block keeps its shape.
    """
    try:
        st = proxy.api_post("/status")
    except HTTPException:
        return None
    search = st.get("search") or {}
    plan = st.get("embed_models") or {}
    return {
        "embed_model": st.get("embed_model"),
        "embed_loaded": st.get("embed_model_loaded"),
        "embed_models_default": plan.get("default"),
        "embed_models": plan.get("entries") or [],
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


# --- ACL key management (TB-62 phase 3, manage role only) --------------------------------
#
# The panel edits the acl.json on the control volume (RAG_ACL_FILE); the api
# hot-reloads it by mtime, so edits take effect without a restart. The audit
# carries only non-secret fields (name + scope lists): the generated secret
# never reaches the audit log.

def _acl_key_params(name: str, body) -> dict:
    """Audit params for a key mutation: name + scope lists only, no secrets."""
    params: dict = {"name": name}
    for dim in ("kb", "source", "repo"):
        params[dim] = list(getattr(body, dim, []) or [])
    return params


@app.get("/control/acl/keys")
def control_keys_list(user: dict = Depends(auth.require_manage)):
    """List the ACL-file keys; values masked unless the user is sensitive."""
    return acl_keys.list_keys(user)


@app.post("/control/acl/keys")
def control_keys_create(body: KeyCreateBody, user: dict = Depends(auth.require_manage)):
    """Create a scoped key; the response carries the full secret exactly once."""
    try:
        data = acl_keys.create_key(body, user)
    except HTTPException:
        _audit(user, "acl_key_create", _acl_key_params(body.name, body),
               result="error")
        raise
    _audit(user, "acl_key_create", _acl_key_params(body.name, body))
    return data


@app.put("/control/acl/keys/{name}")
def control_keys_update(name: str, body: KeyUpdateBody,
                        user: dict = Depends(auth.require_manage)):
    """Replace the scopes of an existing key; the name and the secret stay."""
    try:
        data = acl_keys.update_key(name, body, user)
    except HTTPException:
        _audit(user, "acl_key_update", _acl_key_params(name, body),
               result="error")
        raise
    _audit(user, "acl_key_update", _acl_key_params(name, body))
    return data


@app.delete("/control/acl/keys/{name}")
def control_keys_delete(name: str, user: dict = Depends(auth.require_manage)):
    """Revoke a key: remove its entry from the ACL file."""
    try:
        data = acl_keys.delete_key(name, user)
    except HTTPException:
        _audit(user, "acl_key_delete", {"name": name}, result="error")
        raise
    _audit(user, "acl_key_delete", {"name": name})
    return data


@app.post("/control/acl/keys/{name}/rotate")
def control_keys_rotate(name: str, user: dict = Depends(auth.require_manage)):
    """Rotate a key's secret: name and scopes stay, the new secret once."""
    try:
        data = acl_keys.rotate_key(name)
    except HTTPException:
        _audit(user, "acl_key_rotate", {"name": name}, result="error")
        raise
    _audit(user, "acl_key_rotate", {"name": name})
    return data


# --- connection info and resource limits ----------------------------------------------------

@app.get("/connection")
def connection(user: dict = Depends(auth.require_user)):
    """Endpoints + copyable client config snippets.

    Any authenticated user may read it; the full API key values (and the real
    key inside the curl snippets) are only included with the sensitive right -
    without it the keys come back as previews and ``<KEY>`` placeholders."""
    return clients.connection_response(user)


@app.get("/resources")
def resources_view(user: dict = Depends(auth.require_user)):
    """Current limits/usage/recommendations per service + the saved selection."""
    return resources.resources_response()


@app.post("/resources")
def resources_apply(body: ResourcesBody, user: dict = Depends(auth.require_manage)):
    """Apply resource limits to a service (docker update) and persist them.

    The selection is stored in the control volume (resources.json) and
    re-applied on every panel start, so it survives container restarts."""
    problem = resources.validate_selection(body.service, body.cpus, body.memory_mb)
    if problem is not None:
        status_code, detail = problem
        _audit(user, "resources_apply", body.model_dump(), result="error")
        raise HTTPException(status_code=status_code, detail=detail)
    applied = {}
    if body.cpus is not None:
        applied["cpus"] = body.cpus
    if body.memory_mb is not None:
        applied["memory_mb"] = body.memory_mb
    ok, out = dockerctl.docker(
        resources.update_args(body.service, body.cpus, body.memory_mb))
    if not ok:
        _audit(user, "resources_apply", body.model_dump(), result="error")
        raise HTTPException(status_code=502,
                            detail=f"docker update failed: {out[:300]}")
    selected = resources.save_selection(body.service, body.cpus,
                                        body.memory_mb, user["user"])
    _audit(user, "resources_apply", body.model_dump())
    return {"ok": True, "service": body.service, "applied": applied,
            "selected": selected}


# --- panel user management (manage role only) ------------------------------------------------
#
# The panel writes users.json on the control volume; the merged store is
# RAG_WEB_USERS (env, bootstrap/legacy) + users.json (file), the env user
# winning on name collisions (see rag/web/users.py). Hashes never leave the
# server: listings carry name/roles/enabled/source/updated_at only, and the
# audit carries name + roles only. Env users are managed through .env +
# restart — the endpoints reject their mutation with 409.

class UserCreateBody(BaseModel):
    name: str
    password: str                 # hashed here (PBKDF2); >= 10 characters
    roles: list[str]              # non-empty subset of view|manage|sensitive
    enabled: bool = True


class UserUpdateBody(BaseModel):
    # partial update: absent (None) fields stay unchanged
    password: str | None = None   # re-hashed when set; >= 10 characters
    roles: list[str] | None = None
    enabled: bool | None = None


def _user_audit_params(name: str, body) -> dict:
    """Audit params for a user mutation: name + roles only, never a password."""
    params: dict = {"name": name}
    roles = getattr(body, "roles", None)
    if roles is not None:
        params["roles"] = list(roles)
    return params


@app.get("/control/users")
def control_users_list(user: dict = Depends(auth.require_manage)):
    """The merged user list (env + file); hashes never leave the server."""
    return {"users": users.list_users()}


@app.post("/control/users")
def control_users_create(body: UserCreateBody, user: dict = Depends(auth.require_manage)):
    """Create a panel user; the password is hashed, the hash stays server-side."""
    try:
        data = users.create_user(body, user["user"])
    except HTTPException:
        _audit(user, "user_create", _user_audit_params(body.name, body),
               result="error")
        raise
    _audit(user, "user_create", _user_audit_params(body.name, body))
    return data


@app.put("/control/users/{name}")
def control_users_update(name: str, body: UserUpdateBody,
                         user: dict = Depends(auth.require_manage)):
    """Partial update: password, roles and/or enabled (lockout-guarded)."""
    try:
        data = users.update_user(name, body, user["user"])
    except HTTPException:
        _audit(user, "user_update", _user_audit_params(name, body),
               result="error")
        raise
    _audit(user, "user_update", _user_audit_params(name, body))
    return data


@app.delete("/control/users/{name}")
def control_users_delete(name: str, user: dict = Depends(auth.require_manage)):
    """Remove a file user; env users and the last active manage stay (409)."""
    try:
        data = users.delete_user(name, user["user"])
    except HTTPException:
        _audit(user, "user_delete", {"name": name}, result="error")
        raise
    _audit(user, "user_delete", {"name": name})
    return data


# --- indexing schedule and sources (control plane) ------------------------------------------
#
# The panel writes schedule.json / sources.json on the control volume; the
# indexer re-reads them by stat TTL (control.get_schedule /
# control.get_disabled_sources), so edits apply without a restart. Priority
# is uniform: control file > environment > code default; a broken file is
# fail-safe (the reader logs once and the env/default applies). The source
# names are the static catalog (rag.source_catalog): the web image cannot
# import rag.indexer.sources, and a drift guard test keeps the two in sync.

class ScheduleUpdateBody(BaseModel):
    # partial update: only the fields present in the request body are touched.
    # The types stay loose (Any) so a wrong type is a precise 400 from
    # schedule_view.update_schedule, not a framework 422.
    interval_sec: Any = None      # positive int, or null to remove (env applies)
    window: Any = None            # "HH:MM-HH:MM" or "" (no window), or null
    sync_on_start: Any = None     # bool, or null to remove (env applies)


class SourcesUpdateBody(BaseModel):
    disabled: list[str]           # full replacement of the disabled list


def _schedule_audit_params(body) -> dict:
    """Audit params for a schedule update: exactly the fields the client sent
    (a null value means "removed the override" and is audited as such)."""
    return {field: getattr(body, field)
            for field in schedule_view.FIELDS
            if field in body.model_fields_set}


@app.get("/control/schedule")
def control_schedule_get(user: dict = Depends(auth.require_user)):
    """The effective schedule: per field {value, source: control|env|default}
    plus the updated_at/updated_by stamps of schedule.json (or null)."""
    return schedule_view.effective_schedule()


@app.put("/control/schedule")
def control_schedule_put(body: ScheduleUpdateBody,
                         user: dict = Depends(auth.require_manage)):
    """Partial update of schedule.json; a null value removes the field (the
    env layer applies again). At least one field is required."""
    params = _schedule_audit_params(body)
    try:
        data = schedule_view.update_schedule(body, user["user"])
    except HTTPException:
        _audit(user, "schedule_update", params, result="error")
        raise
    _audit(user, "schedule_update", params)
    return data


@app.get("/control/sources")
def control_sources_view(user: dict = Depends(auth.require_user)):
    """The registered sources with enabled flags and /status freshness
    (freshness_available false when the API is unreachable)."""
    return sources_view.sources_view()


@app.put("/control/sources")
def control_sources_update(body: SourcesUpdateBody,
                           user: dict = Depends(auth.require_manage)):
    """Replace the disabled-source list; unknown names are rejected (400)."""
    params = {"disabled": list(body.disabled)}
    try:
        data = sources_view.update_disabled(body.disabled, user["user"])
    except HTTPException:
        _audit(user, "sources_update", params, result="error")
        raise
    _audit(user, "sources_update", params)
    return data


# --- MCP tool set, model plan, backups, progress and processors -------------------------
#
# The panel edits mcp_tools.json on the control volume — the MCP server
# re-reads it by stat TTL and restricts tools/list plus the call guard at
# runtime (no restart). Backup bundles live on the rag-backups volume: the
# api container executes rag.backup through a fixed argv (the bundle name is
# a server-generated UTC stamp, the only client input is the validated name
# in the restore path); the web container mounts the same volume read-only.
# The progress and processors views are read-only aggregations over the
# control plane, the event journal and the provider registry. No route here
# returns secrets or configuration values.

class McpToolsBody(BaseModel):
    tools: list[str] | None = None   # a non-empty subset of the known names
    all: bool = False                # true removes mcp_tools.json (env applies)


class ModelsUpdateBody(BaseModel):
    models: list[dict] | None = None  # the full plan (strict-validated)
    all: bool = False                 # true removes models.json (env applies)


class RetrievalUpdateBody(BaseModel):
    providers: list[dict] | None = None  # the full plan (strict-validated)
    defaults: dict | None = None         # default selection + routing limits
    all: bool = False                    # true removes retrieval_providers.json


class BackupCreateBody(BaseModel):
    with_acl: bool = False           # include the ACL file in the bundle
    with_lessons: bool = True        # include the lessons store (RAG-75)


class BackupRestoreBody(BaseModel):
    confirm: bool = False            # must be true: a restore replaces data


@app.get("/control/mcp-tools")
def control_mcp_tools_get(user: dict = Depends(auth.require_user)):
    """The effective MCP tool set and where it comes from (control|env|all)."""
    return mcp_tools_view.mcp_tools_state()


@app.put("/control/mcp-tools")
def control_mcp_tools_put(body: McpToolsBody,
                          user: dict = Depends(auth.require_manage)):
    """Set the tool subset ({"tools": [...]}) or clear the file ({"all": true})."""
    params = {"all": True} if body.all else {"tools": body.tools}
    try:
        data = mcp_tools_view.apply_mcp_tools(body.tools, body.all, user["user"])
    except HTTPException:
        _audit(user, "mcp_tools_update", params, result="error")
        raise
    _audit(user, "mcp_tools_update", params)
    return data


@app.get("/control/models")
def control_models_get(user: dict = Depends(auth.require_user)):
    """The declared embedding-model plan, its source (control|env|default),
    the effective plan from the API and the known-models menu."""
    return models_view.models_state()


@app.put("/control/models")
def control_models_put(body: ModelsUpdateBody,
                       user: dict = Depends(auth.require_manage)):
    """Set the model plan ({"models":[...]}) or clear it ({"all":true});
    a plan change needs an indexer restart plus a full re-index to apply."""
    params = {"all": True} if body.all else {"models": body.models}
    try:
        data = models_view.apply_models(body.models, body.all, user["user"])
    except HTTPException:
        _audit(user, "models_update", params, result="error")
        raise
    _audit(user, "models_update", params)
    return data


@app.get("/control/retrieval")
def control_retrieval_get(user: dict = Depends(auth.require_user)):
    """The declared retrieval-provider plan, its source (control|env|default),
    the registered kinds and the effective plan from the API."""
    return retrieval_view.retrieval_state()


@app.put("/control/retrieval")
def control_retrieval_put(body: RetrievalUpdateBody,
                          user: dict = Depends(auth.require_manage)):
    """Set the retrieval plan ({"providers":[...], "defaults":{...}}) or clear
    it ({"all":true}); the API picks the change up without a restart."""
    params = ({"all": True} if body.all
              else {"providers": body.providers, "defaults": body.defaults})
    try:
        data = retrieval_view.apply_retrieval(
            body.providers, body.defaults, body.all, user["user"])
    except HTTPException:
        _audit(user, "retrieval_update", params, result="error")
        raise
    _audit(user, "retrieval_update", params)
    return data


@app.get("/control/backups")
def control_backups_list(user: dict = Depends(auth.require_user)):
    """The backup bundles on the rag-backups volume, newest first."""
    return {"backups": backups.list_backups()}


@app.post("/control/backups")
def control_backups_create(body: BackupCreateBody,
                           user: dict = Depends(auth.require_manage)):
    """Take a snapshot bundle; its name is a server-generated UTC stamp."""
    params = {"with_acl": body.with_acl, "with_lessons": body.with_lessons}
    try:
        data = backups.create_backup(body.with_acl, body.with_lessons)
    except HTTPException:
        _audit(user, "backup_create", params, result="error")
        raise
    _audit(user, "backup_create", params)
    return data


@app.post("/control/backups/{name}/restore")
def control_backups_restore(name: str, body: BackupRestoreBody,
                            user: dict = Depends(auth.require_manage)):
    """Restore a bundle; requires {"confirm": true} and a readable manifest."""
    try:
        data = backups.restore_backup(name, body.confirm)
    except HTTPException:
        _audit(user, "backup_restore", {"name": name}, result="error")
        raise
    _audit(user, "backup_restore", {"name": name})
    return data


@app.get("/control/progress")
def control_progress(user: dict = Depends(auth.require_user)):
    """Indexer heartbeat, pause state, pending command and recent progress."""
    return progress.progress_view()


@app.get("/control/processors")
def control_processors(user: dict = Depends(auth.require_user)):
    """Document processors, custom handlers, extensions and the OCR flag."""
    return processors_view.processors_view()