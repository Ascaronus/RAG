"""The Plugin SDK: the stable contract for third-party rag packages.

A plugin is an installed Python package that declares entry points in the
``rag.plugins`` group; every entry point is a zero-argument callable that
registers components into the public registries as a side effect. This
module is the single import point for plugin authors: the registration
decorators, the component contracts (``Source``/``Doc``/``DocumentProcessor``)
and the versioning helpers, re-exported from the modules that own them.
Importing it stays lightweight — the heavy backends of the stack (OCR,
extractor libraries, api/mcp services) are never dragged in at module level.

Versioning: decorate the register callable with
``@plugin_api(PLUGIN_API_VERSION)`` so the loader can skip a plugin that
targets a different contract version (warning, the stack keeps running).
``PLUGIN_API_VERSION`` is bumped ONLY on breaking changes to the
registration contract; additive changes keep the same number. A callable
WITHOUT the attribute keeps the historical behaviour — the SDK is additive,
existing entry points are unaffected.

Guide and runnable examples: docs/PLUGIN-SDK.md and examples/plugins/.
"""
from rag.indexer.sources.base import Doc, Source
from rag.indexer.sources.registry import register_source
from rag.providers.processors import DocumentProcessor, register_processor
from rag.providers.registry import register_provider
from rag.plugins import PLUGIN_API_VERSION, plugin_api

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
