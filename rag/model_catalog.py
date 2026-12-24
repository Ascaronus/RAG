"""Curated catalog of the embedding models known to the project (panel-side).

A quick-pick menu for the panel (the analogue of ``SOURCE_NAMES`` in
``rag.source_catalog`` and ``TOOL_NAMES`` in ``rag.mcp.toolnames``): the
models this project has actually tested as embedding backends, with their
canonical dimensions. Stdlib-only on purpose — every service image can
import it.

This is a CONVENIENCE reference, not an exhaustive allow-list: a plan entry
may name ANY fastembed model (the authoritative validation — names, dims,
collections, the single-default rule — is ``rag.indexer.models.parse_embed_models``
on the indexer side, and ``rag/web/models_view.py`` reuses exactly that
validator for the panel writes). The names below are valid plan ids
(``[A-Za-z0-9_-]``, unique) so a quick-pick entry can be submitted as-is.

Dimensions are the canonical ones for the listed models (confirmed against
the model cards and the running stack); a different ``dim`` for the same
model is a configuration error the indexer rejects at startup.
"""

# The tested models, in the order the panel offers them. ``dim`` must match
# the model's output dimension (EMBED_DIM semantics per entry).
KNOWN_MODELS: tuple[dict, ...] = (
    {"name": "minilm",
     "model": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
     "dim": 384},
    {"name": "mpnet",
     "model": "sentence-transformers/paraphrase-multilingual-mpnet-base-v2",
     "dim": 768},
    {"name": "e5",
     "model": "intfloat/multilingual-e5-large",
     "dim": 1024},
)


def known_models() -> list[dict]:
    """The catalog as fresh copies (the panel-facing menu).

    Each call returns new dicts, so a caller mutating the result (the panel
    editing an entry before submitting it) never touches the catalog."""
    return [dict(entry) for entry in KNOWN_MODELS]
