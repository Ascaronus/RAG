"""Multiple embedding models (plan item 34): the ``RAG_EMBED_MODELS`` config.

``RAG_EMBED_MODELS`` is a JSON list of entries
``{"name": "<id>", "model": "<fastembed model>", "dim": <int>, "default": bool}``
plus an optional explicit ``"collection"`` name. Each entry plans one Qdrant
collection: ``code_<name>`` unless the entry carries an explicit ``collection``
key. When the variable is empty or absent the behaviour is exactly the
historical one: a single default entry built from ``EMBED_MODEL``/``EMBED_DIM``
on the ``RAG_COLLECTION`` collection.

Scope: the config layer plus the write-side plan object (:class:`ModelPlan`)
that binds every entry to its embedding provider. The write path
(``rag.indexer.indexing``) chunks a document once and writes it into EVERY
planned collection; multi-collection fusion is a search-side concern and is
deliberately NOT implemented here. The entry list is also the data the API
``/status`` section reads.

Changing the plan (an entry added or removed) requires a full re-index (the
``full: true`` control trigger): state.json carries no model dimension, so
the per-entry collections are only consistent after a complete rebuild.

Validation is strict and fails fast (``EmbedModelsError``, a ``ValueError``):
a broken model config must stop the indexer at startup, not silently index
with the wrong dimension.

The same entries can be declared from the panel instead of the environment:
``models.json`` on the control volume (``control.get_model_plan``) wins over
``RAG_EMBED_MODELS``, which wins over the single-model default (the priority
is applied in :func:`active_models`; a broken declared plan falls back to env
fail-safe). Applying a panel-declared plan needs an indexer restart plus a
full re-index, exactly like an env change.
"""
import json
import os
import re

from rag import config, control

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

    Priority: the panel-declared plan (``models.json`` on the control volume,
    via ``control.get_model_plan``) > the ``RAG_EMBED_MODELS`` env baseline >
    the single-model default fallback (the historical behaviour, byte-for-byte).
    A declared plan that fails semantic validation falls back to env (fail-safe:
    a broken control file must never stop the indexer). Raises EmbedModelsError
    only when the env baseline itself is invalid.

    NOTE: the indexer builds providers from this plan ONCE at startup; applying
    a plan change therefore needs an indexer restart plus a full re-index (the
    per-entry collections are only consistent after a complete rebuild).
    """
    controlled = control.get_model_plan()
    if controlled is not None:
        try:
            return parse_embed_models(json.dumps(controlled))
        except EmbedModelsError:
            pass  # broken declared plan -> fail safe back to env
    return parse_embed_models(os.environ.get("RAG_EMBED_MODELS", "")) or [default_entry()]


class ModelPlan:
    """The resolved write-side plan: entries bound to their providers.

    ``parse_embed_models``/``active_models`` resolve the configuration into
    normalized entries; the indexer startup (``rag.indexer.main``) builds one
    embedding provider per entry and hands both to this class, so the sync and
    write paths never touch the environment again and tests can inject fakes.
    Construction is fail-fast: every entry must have a provider.

    The single-default-entry configuration (empty ``RAG_EMBED_MODELS``) makes
    this a one-element plan on the configured collection — the historical
    single-model path expressed in the same shape.
    """

    def __init__(self, entries: list[dict], providers: dict):
        if not entries:
            raise ValueError("model plan must have at least one entry")
        missing = [e["name"] for e in entries if e["name"] not in providers]
        if missing:
            raise ValueError(
                "model plan has no provider for entries: " + ", ".join(missing))
        self.entries = entries
        self.providers = providers

    @property
    def default(self) -> dict:
        """The entry marked ``default`` (parsing guarantees exactly one).

        History indexing (TB-63) and every "the plan's own collection"
        decision read through this entry; its collection may differ from the
        configured ``RAG_COLLECTION`` when the entry carries an explicit one.
        """
        for entry in self.entries:
            if entry["default"]:
                return entry
        raise ValueError("model plan has no default entry")  # parsing guarantees one

    @property
    def default_provider(self):
        """The provider of the default entry (the history job's only backend)."""
        return self.provider(self.default["name"])

    def provider(self, name: str):
        """The provider registered for the entry named ``name``."""
        try:
            return self.providers[name]
        except KeyError:
            raise ValueError(f"no embedding provider for model {name!r}") from None
