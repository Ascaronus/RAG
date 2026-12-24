"""Panel-side view and writer for the embedding-model plan (models.json).

Backs ``GET/PUT /control/models`` (the routes live in ``rag/web/main.py``).
The panel declares the multi-model plan — the panel-side twin of the
``RAG_EMBED_MODELS`` env baseline — as ``models.json`` on the shared control
volume (version 1). Priority: control file > env baseline > the single-model
default (the resolution itself is ``rag.indexer.models.active_models``).

``GET`` returns the declared plan with its ``source`` (control|env|default),
the known-models menu (``rag.model_catalog``) and the EFFECTIVE plan from the
API ``/status`` ``embed_models.entries`` section — "planned vs actual", so
the panel can show that a declared plan is not applied until the indexer
restarts. An unreachable API (HTTPException) yields ``effective: null`` and
``effective_available: false`` — a missing measurement never fails the page
(the same rule as the sources view).

``PUT`` replaces the plan or clears the file (``{"all": true}`` — the env
baseline applies again). Writes go through the strict validator
(``parse_embed_models``) and are audited by the caller.

Applying a plan change needs an indexer restart PLUS a full re-index: the
indexer builds one provider per entry ONCE at startup, and the per-entry
collections are only consistent after a complete rebuild.

Import note: ``rag.indexer.models`` is stdlib-only (json/os/re plus
``rag.config``, which itself only pulls ``rag.kb``), so the web image can
import its authoritative validator — unlike ``rag.indexer.sources`` (the
reason the static ``rag.source_catalog`` exists). The env read here is the
LENIENT structural mirror (the panel must never crash on a broken baseline:
unparsable ``RAG_EMBED_MODELS`` simply shows source "default"; the indexer
side fail-fasts on it at startup). No secrets appear in any of this.
"""
import json
import os

from fastapi import HTTPException

from rag import control
from rag.indexer.models import EmbedModelsError, parse_embed_models
from rag.model_catalog import known_models
from rag.web import proxy


def _env_models() -> list | None:
    """The RAG_EMBED_MODELS baseline as a raw list, or None (unset/broken).

    Structural read only (no semantic validation here): the panel shows the
    baseline as declared, and a malformed value degrades to "no env plan"
    instead of failing the page."""
    text = (os.environ.get("RAG_EMBED_MODELS") or "").strip()
    if not text:
        return None
    try:
        data = json.loads(text)
    except ValueError:
        return None
    return data if isinstance(data, list) else None


def _status_effective() -> tuple[list | None, bool]:
    """The ``/status`` ``embed_models.entries`` section; ``(None, False)``
    when unavailable.

    Unreachable API (HTTPException), a non-dict answer or a missing/null
    section all mean "no effective measurement right now" — never an error
    for the panel page."""
    try:
        st = proxy.api_post("/status")
    except HTTPException:
        return None, False
    section = st.get("embed_models") if isinstance(st, dict) else None
    entries = section.get("entries") if isinstance(section, dict) else None
    if not isinstance(entries, list):
        return None, False
    return entries, True


def models_state() -> dict:
    """The declared plan, its source and the effective plan (GET response).

    ``source``: "control" when models.json carries a valid plan, otherwise
    "env" when RAG_EMBED_MODELS carries a list, otherwise "default" (the
    single-model fallback). ``models`` is the declared/raw plan (the file
    content or the env list as written); ``effective`` is what the API is
    actually running right now (normalized entries with point counts) —
    the two differ until the indexer restarts on a new plan. ``known`` is
    the curated quick-pick menu for the panel UI."""
    declared = control.get_model_plan()
    if declared is not None:
        models, source = declared, "control"
    else:
        models = _env_models()
        source = "env" if models else "default"
    effective, available = _status_effective()
    return {"models": models or [], "source": source,
            "known": known_models(), "effective": effective,
            "effective_available": available}


def apply_models(models, all_models: bool, by: str) -> dict:
    """Write (or clear) models.json; return the new GET state.

    ``{"all": true}`` deletes the file — the env baseline applies again.
    ``{"models": [...]}`` writes a non-empty plan validated by the SAME
    strict rules the indexer applies at startup (``parse_embed_models``:
    entry shape, name/dim/collection rules, unique names and collections,
    at most one default); anything invalid is a 400 carrying the validator's
    message. The write is atomic (``control._write_json``) and invalidates
    the reader cache so the panel's own next read reflects the change
    immediately. ``by`` is the acting user for the caller's audit entry (the
    file carries it as ``updated_by``). Applying the plan still needs an
    indexer restart plus a full re-index (see the module docstring)."""
    path = control.CONTROL_DIR / "models.json"
    if all_models:
        try:
            path.unlink()
        except OSError:
            pass  # already absent: the env base is in force either way
        control.invalidate_config("models.json")
        return models_state()
    if not isinstance(models, list) or not models:
        raise HTTPException(
            status_code=400,
            detail="body must carry models (non-empty list) or all: true")
    try:
        parse_embed_models(json.dumps(models))
    except EmbedModelsError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    control._write_json("models.json", {
        "version": 1, "models": models,
        "updated_at": control.utc_now(), "updated_by": by})
    control.invalidate_config("models.json")
    return models_state()
