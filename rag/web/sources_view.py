"""Panel sources view: the source list with enable flags + freshness.

Backs ``GET/PUT /control/sources`` (the routes live in ``rag/web/main.py``).
The panel manages the ENABLED/DISABLED state of the registered connectors —
adding a new connector TYPE is code (``@register_source``) plus a deploy,
never a panel action. The name list comes from ``rag.source_catalog``: the
web image cannot import ``rag.indexer.sources`` (the package registers every
connector at import and the gdrive connector pulls ``tiktoken``), and a drift
guard test keeps the static catalog and the real registry in sync.

``GET`` merges:

- the catalog names (``SOURCE_NAMES``) with their enabled flag (the name is
  absent from the ``sources.json`` disabled list);
- the freshness entries from the API ``/status`` ``sources`` section (state
  keys ``"<name>:<slug>"`` grouped by their name part). An unreachable API
  (HTTPException) or a null ``sources`` section yields
  ``freshness_available: false`` and null freshness for every source — a
  missing measurement never fails the page.

``PUT`` replaces the disabled list: unknown names are rejected (400), values
are trimmed and duplicates collapsed; the file is written atomically with
``version: 1`` and the ``updated_at``/``updated_by`` stamps, and the reader's
TTL cache entry is dropped right after the write so the indexer and the next
GET see it at once.
"""
from fastapi import HTTPException

from rag import control
from rag.source_catalog import SOURCE_NAMES
from rag.web import proxy


def _invalidate_config_cache(name: str):
    """Drop the control reader's cache entry after a panel write (the same
    pattern as ``rag.web.schedule_view``): the reader re-stats by TTL, and
    without the drop a read right after the write could serve the pre-write
    state for up to one TTL window."""
    with control._config_cache_lock:
        control._config_cache.pop(str(control.CONTROL_DIR / name), None)


def _status_sources() -> tuple[dict | None, bool]:
    """The ``/status`` ``sources`` section; ``(None, False)`` when unavailable.

    Unreachable API (HTTPException) or a null/missing section means "no
    freshness measurement right now" — never an error for the panel page."""
    try:
        st = proxy.api_post("/status")
    except HTTPException:
        return None, False
    section = st.get("sources") if isinstance(st, dict) else None
    if not isinstance(section, dict):
        return None, False
    return section, True


def sources_view() -> dict:
    """The source list for the panel: name, enabled flag, freshness.

    ``freshness`` is the mapping of the state keys ``"<name>:..."`` to their
    ``/status`` entries, or None when there is no measurement for the source
    (or the API is unavailable). ``disabled`` mirrors ``sources.json``
    (already trimmed by the reader); an empty list is the normal "all on"
    state."""
    disabled = control.get_disabled_sources() or []
    disabled_set = set(disabled)
    status_sources, available = _status_sources()
    sources = []
    for name in SOURCE_NAMES:
        freshness = None
        if available:
            matched = {key: entry for key, entry in status_sources.items()
                       if key.startswith(f"{name}:")}
            freshness = matched or None
        sources.append({"name": name,
                        "enabled": name not in disabled_set,
                        "freshness": freshness})
    return {"sources": sources, "disabled": list(disabled),
            "freshness_available": available}


def update_disabled(names: list[str], by: str) -> dict:
    """Replace the disabled list in ``sources.json``; returns the new list.

    Unknown names are rejected (400 — the catalog is the contract); values
    are trimmed, empties dropped and duplicates collapsed (order kept).
    ``by`` stamps ``updated_by``; the caller writes the audit entry."""
    known = set(SOURCE_NAMES)
    cleaned: list[str] = []
    unknown: list[str] = []
    for raw in names:
        name = raw.strip()
        if not name:
            continue
        if name not in known:
            unknown.append(name)
            continue
        if name not in cleaned:
            cleaned.append(name)
    if unknown:
        raise HTTPException(
            status_code=400,
            detail=f"unknown source name(s): {', '.join(unknown)}")
    control._write_json("sources.json", {
        "version": 1,
        "disabled": cleaned,
        "updated_at": control.utc_now(),
        "updated_by": by,
    })
    _invalidate_config_cache("sources.json")
    return {"disabled": cleaned}
