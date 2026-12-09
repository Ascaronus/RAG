"""Multiple embedding models (plan item 34): the ``RAG_EMBED_MODELS`` config.

``RAG_EMBED_MODELS`` is a JSON list of entries
``{"name": "<id>", "model": "<fastembed model>", "dim": <int>, "default": bool}``
plus an optional explicit ``"collection"`` name. Each entry plans one Qdrant
collection: ``code_<name>`` unless the entry carries an explicit ``collection``
key. When the variable is empty or absent the behaviour is exactly the
historical one: a single default entry built from ``EMBED_MODEL``/``EMBED_DIM``
on the ``RAG_COLLECTION`` collection.

Scope of this batch (the data layer only — see the report): the sync loop keeps
indexing with the default model into the default collection; ``main`` ensures
every planned collection at startup and prints the model->collection map, and
the entry list is the data the API ``/status`` section and the per-collection
search parameter will read in the follow-up batch. Multi-collection fusion is
explicitly NOT implemented here.

Validation is strict and fails fast (``EmbedModelsError``, a ``ValueError``):
a broken model config must stop the indexer at startup, not silently index
with the wrong dimension.
"""
import json
import os
import re

from rag import config

# Qdrant collection names allow [0-9a-zA-Z_-] (and dots/underscores in newer
# versions); the id is also embedded into "code_<name>", so keep it strict.
_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")


class EmbedModelsError(ValueError):
    """Invalid RAG_EMBED_MODELS configuration (fail fast at startup)."""


def parse_embed_models(raw: str) -> list[dict]:
    """Parse the RAG_EMBED_MODELS JSON list; empty/whitespace -> ``[]``.

    Returns normalized entries ``{name, model, dim, default, collection}`` in
    list order. ``default`` is resolved: when no entry is marked, the first one
    becomes the default; more than one marked default is an error. Raises
    ``EmbedModelsError`` on malformed JSON, a non-list payload, non-object
    entries, bad names/models/dims/collections, or duplicate names/collections.
    """
    raw = (raw or "").strip()
    if not raw:
        return []
    try:
        data = json.loads(raw)
    except ValueError as e:
        raise EmbedModelsError(f"RAG_EMBED_MODELS is not valid JSON: {e}") from e
    if not isinstance(data, list):
        raise EmbedModelsError("RAG_EMBED_MODELS must be a JSON list")
    entries: list[dict] = []
    seen_names: set[str] = set()
    seen_collections: set[str] = set()
    for i, item in enumerate(data):
        if not isinstance(item, dict):
            raise EmbedModelsError(f"entry #{i} must be an object")
        name = item.get("name")
        model = item.get("model")
        dim = item.get("dim")
        if not isinstance(name, str) or not _NAME_RE.match(name):
            raise EmbedModelsError(
                f"entry #{i}: name must be a non-empty [A-Za-z0-9_-] id")
        if not isinstance(model, str) or not model.strip():
            raise EmbedModelsError(f"entry {name!r}: model must be a non-empty string")
        # bool is a subclass of int — reject it explicitly
        if not isinstance(dim, int) or isinstance(dim, bool) or dim <= 0:
            raise EmbedModelsError(f"entry {name!r}: dim must be a positive integer")
        default = bool(item.get("default", False))
        collection = item.get("collection")
        if collection is not None and (
                not isinstance(collection, str) or not _NAME_RE.match(collection)):
            raise EmbedModelsError(
                f"entry {name!r}: collection must be a non-empty [A-Za-z0-9_-] name")
        if name in seen_names:
            raise EmbedModelsError(f"duplicate model name {name!r}")
        seen_names.add(name)
        col = collection or f"code_{name}"
        if col in seen_collections:
            raise EmbedModelsError(f"duplicate collection {col!r} (model {name!r})")
        seen_collections.add(col)
        entries.append({
            "name": name,
            "model": model.strip(),
            "dim": dim,
            "default": default,
            "collection": col,
        })
    defaults = [e for e in entries if e["default"]]
    if len(defaults) > 1:
        raise EmbedModelsError("more than one entry marked default")
    if entries and not defaults:
        entries[0]["default"] = True  # no explicit default: the first entry is it
    return entries


def default_entry() -> dict:
    """The single-model fallback: EMBED_MODEL/EMBED_DIM on the RAG_COLLECTION collection."""
    return {
        "name": "default",
        "model": config.EMBED_MODEL,
        "dim": config.EMBED_DIM,
        "default": True,
        "collection": config.COLLECTION,
    }


def active_models() -> list[dict]:
    """The planned model/collection entries.

    ``RAG_EMBED_MODELS`` when set and valid, otherwise the single-model
    fallback (the historical behaviour, byte-for-byte). Raises
    ``EmbedModelsError`` on an invalid config — the indexer must not start with
    a broken model plan.
    """
    return parse_embed_models(os.environ.get("RAG_EMBED_MODELS", "")) or [default_entry()]
