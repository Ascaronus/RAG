"""Panel-side view and writer for the retrieval-provider plan.

Backs ``GET/PUT /control/retrieval`` (the routes live in ``rag/web/main.py``).
The panel declares the universal retrieval provider plan — the panel-side
twin of the ``RAG_RETRIEVAL_PROVIDERS`` env baseline — as
``retrieval_providers.json`` on the shared control volume (version 1).
Priority: control file > env baseline > the local-only default (the
resolution itself is ``rag.retrieval.config.active_retrieval_plan``).

``GET`` returns the declared plan with its ``source``
(control|env|default), the registered provider kinds and the EFFECTIVE plan
from the API ``/status`` ``retrieval`` section — "planned vs actual", so
the panel can show what the API is routing with right now. An unreachable
API (HTTPException) yields ``effective: null`` and
``effective_available: false`` — a missing measurement never fails the page
(the same rule as the models view).

``PUT`` replaces the plan or clears the file (``{"all": true}`` — the env
baseline applies again). Writes go through the strict validator
(``parse_retrieval_plan`` — the SAME rules the API applies per search) and
are audited by the caller. A plan change applies without a restart: the API
re-reads the control file through a short TTL cache.

Import note: ``rag.retrieval.config`` is stdlib-only on purpose (it pulls
``rag.control`` and the contract dataclasses, no API/indexer packages), so
the web image can import its authoritative validator — the same property
that lets ``models_view`` import ``rag.indexer.models``. No secrets appear
in any of this: a provider's auth token is referenced by env variable NAME
in the plan, never carried by it.
"""
import json
import os

from fastapi import HTTPException

from rag import control
from rag.retrieval import local as _local_adapter  # registers the "local" kind
from rag.retrieval import http_json as _http_json_adapter  # registers "http_json"
from rag.retrieval.config import parse_retrieval_plan
from rag.retrieval.contract import RetrievalConfigError
from rag.retrieval.registry import retriever_kinds
from rag.web import proxy


def _env_plan() -> dict | None:
    """The RAG_RETRIEVAL_PROVIDERS baseline as a raw dict, or None.

    Structural read only (no semantic validation here): the panel shows the
    baseline as declared, and a malformed value degrades to "no env plan"
    instead of failing the page (the API side fail-fasts on it and falls
    back to the local-only default)."""
    text = (os.environ.get("RAG_RETRIEVAL_PROVIDERS") or "").strip()
    if not text:
        return None
    try:
        data = json.loads(text)
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def _status_effective() -> tuple[dict | None, bool]:
    """The ``/status`` ``retrieval`` section; ``(None, False)`` when
    unavailable.

    Unreachable API (HTTPException), a non-dict answer or a missing/null
    section all mean "no effective measurement right now" — never an error
    for the panel page."""
    try:
        st = proxy.api_post("/status")
    except HTTPException:
        return None, False
    section = st.get("retrieval") if isinstance(st, dict) else None
    if not isinstance(section, dict):
        return None, False
    return section, True


def retrieval_state() -> dict:
    """The declared plan, its source and the effective plan (GET response).

    ``source``: "control" when retrieval_providers.json carries a valid
    plan, otherwise "env" when RAG_RETRIEVAL_PROVIDERS carries an object,
    otherwise "default" (the local-only fallback). ``providers``/``defaults``
    are the declared/raw plan as written; ``effective`` is what the API is
    actually routing with right now (resolved plan + breaker state);
    ``kinds`` is the registered adapter-kind menu for the panel UI."""
    declared = control.get_retrieval_plan()
    if declared is not None:
        providers = declared.get("providers") or []
        defaults = declared.get("defaults") or {}
        source = "control"
    else:
        env = _env_plan()
        providers = (env or {}).get("providers") or []
        defaults = (env or {}).get("defaults") or {}
        source = "env" if env else "default"
    effective, available = _status_effective()
    return {"providers": providers, "defaults": defaults, "source": source,
            "kinds": list(retriever_kinds()), "effective": effective,
            "effective_available": available}


def apply_retrieval(providers, defaults, all_providers: bool, by: str) -> dict:
    """Write (or clear) retrieval_providers.json; return the new GET state.

    ``{"all": true}`` deletes the file — the env baseline applies again.
    ``{"providers": [...], "defaults": {...}}`` writes a plan validated by
    the SAME strict rules the API applies per search
    (``parse_retrieval_plan``: entry shape, name rules, contract revision,
    weights, default selection); anything invalid is a 400 carrying the
    validator's message. The write is atomic (``control._write_json``) and
    invalidates the reader cache so the panel's own next read reflects the
    change immediately. ``by`` is the acting user for the caller's audit
    entry (the file carries it as ``updated_by``). The API picks the plan
    up without a restart (short TTL cache on the control read)."""
    path = control.CONTROL_DIR / "retrieval_providers.json"
    if all_providers:
        try:
            path.unlink()
        except OSError:
            pass  # already absent: the env baseline is in force either way
        control.invalidate_config("retrieval_providers.json")
        return retrieval_state()
    if not isinstance(providers, list) or not providers:
        raise HTTPException(
            status_code=400,
            detail="body must carry providers (non-empty list) or all: true")
    if defaults is not None and not isinstance(defaults, dict):
        raise HTTPException(status_code=400, detail="defaults must be an object")
    try:
        parse_retrieval_plan({"version": 1, "providers": providers,
                              **({"defaults": defaults} if defaults is not None else {})})
    except RetrievalConfigError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    payload: dict = {"version": 1, "providers": providers}
    if defaults is not None:
        payload["defaults"] = defaults
    control._write_json("retrieval_providers.json", {
        **payload,
        "updated_at": control.utc_now(), "updated_by": by})
    control.invalidate_config("retrieval_providers.json")
    return retrieval_state()
