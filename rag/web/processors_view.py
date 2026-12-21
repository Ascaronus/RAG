"""Panel-side document-processor view: providers, custom handlers, extractors, OCR.

A read-only slice over the provider registry and the indexer's extraction
surface. The web image imports the registry and the extractors package —
their top-level imports are stdlib-only (the extraction libraries load lazily
inside them) — but it never asks the indexer's library availability:
``extractors.available_exts()`` reflects the INDEXER container's libraries,
so calling it here would report a misleading "available" from the web
container. Per-processor availability comes from the processor instance's own
``available()`` instead.

The response carries names, extension lists and booleans only — no key
values, no file contents, no configuration secrets (the OCR block reports
whether ``RAG_OCR_URL`` is configured, never its value).
"""
import os

from rag.indexer import extractors
from rag.providers import processors, registry

_BUILTIN_PROCESSOR = processors.ExtractorsProcessor.name


def _processor_entry(name: str) -> dict:
    """One registry processor as a view entry; a broken factory degrades to
    an unavailable entry with an empty extension list (the view never 500s
    because of a misconfigured provider)."""
    try:
        instance = registry.create_provider("processor", name)
        return {"name": name, "builtin": name == _BUILTIN_PROCESSOR,
                "extensions": sorted(instance.extensions()),
                "available": instance.available()}
    except registry.ProviderConfigError as e:
        print(f"[processors] provider {name!r} unavailable: {e}", flush=True)
        return {"name": name, "builtin": name == _BUILTIN_PROCESSOR,
                "extensions": [], "available": False}


def processors_view() -> dict:
    """The whole processors payload (the GET /control/processors response).

    ``processors``: registry providers plus the custom handlers registered
    through ``register_processor`` (grouped by processor name — the registry
    holds factories, the custom map holds instances); ``custom_extensions``:
    the extensions the custom handlers cover; ``extractors.supported``: the
    built-in extension surface; ``ocr.configured``: whether an external OCR
    endpoint is set."""
    items = [_processor_entry(name)
             for name in registry.provider_names("processor")]
    custom_by_name: dict[str, object] = {}
    for ext, proc in sorted(processors._custom.items()):  # noqa: SLF001 - the
        custom_by_name.setdefault(proc.name, proc)        # registry has no
    for name, proc in sorted(custom_by_name.items()):     # custom-instance API
        items.append({"name": name, "builtin": False,
                      "extensions": sorted(proc.extensions()),
                      "available": bool(proc.available())})
    items.sort(key=lambda item: item["name"])
    return {
        "processors": items,
        "custom_extensions": sorted(processors.custom_processor_exts()),
        "extractors": {"supported": sorted(extractors.SUPPORTED_EXTS)},
        "ocr": {"configured": bool(os.environ.get("RAG_OCR_URL", "").strip())},
    }
