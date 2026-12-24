"""The Plugin SDK: the stable contract for third-party rag packages.

A plugin is an installed Python package that declares entry points in the
``rag.plugins`` group; every entry point is a zero-argument callable that
registers components into the public registries as a side effect. This
module is the single import point for plugin authors: the registration
decorators, the component contracts (``Source``/``Doc``/``DocumentProcessor``)
and the versioning helpers, re-exported from the modules that own them.

Importing it stays lightweight in EVERY image where plugins load: the
provider chain (registry, processors, extractors) is stdlib-only, while the
source-registry names (``Source``, ``Doc``, ``register_source``) resolve
lazily on first access (PEP 562). Importing anything under
``rag.indexer.sources`` runs the package init, which registers every
built-in connector and reaches ``rag.chunking`` (tiktoken) — tiktoken ships
with the indexer image but NOT with the web panel image, and the SDK must
import cleanly wherever plugins load. Source plugins only ever run in the
indexer (the sources registry lives there), so the lazy resolution costs
them nothing; a processor plugin in the panel never pays for it.

Versioning: decorate the register callable with
``@plugin_api(PLUGIN_API_VERSION)`` so the loader can skip a plugin that
targets a different contract version (warning, the stack keeps running).
``PLUGIN_API_VERSION`` is bumped ONLY on breaking changes to the
registration contract; additive changes keep the same number. A callable
WITHOUT the attribute keeps the historical behaviour — the SDK is additive,
existing entry points are unaffected.

Guide and runnable examples: docs/PLUGIN-SDK.md and examples/plugins/.
"""
from rag.plugins import PLUGIN_API_VERSION, plugin_api
from rag.providers.processors import DocumentProcessor, register_processor
from rag.providers.registry import register_provider

__all__ = [
    "Doc",
    "DocumentProcessor",
    "PLUGIN_API_VERSION",
    "Source",
    "plugin_api",
    "register_processor",
    "register_provider",
    "register_source",
]

# name -> (module, attribute), resolved on first access (see the docstring:
# the sources package init drags the connector chain, which the web image
# cannot import — tiktoken is an indexer-image dependency).
_LAZY_SOURCE_NAMES = {
    "Doc": ("rag.indexer.sources.base", "Doc"),
    "Source": ("rag.indexer.sources.base", "Source"),
    "register_source": ("rag.indexer.sources.registry", "register_source"),
}


def __getattr__(name: str):
    """Lazily resolve a source-registry name (PEP 562 module __getattr__)."""
    target = _LAZY_SOURCE_NAMES.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib
    value = getattr(importlib.import_module(target[0]), target[1])
    globals()[name] = value  # cache: later accesses skip __getattr__
    return value
