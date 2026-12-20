"""Universal provider registry (search-component independence).

Pattern: modeled after ``rag.indexer.sources.registry`` — a ``kind -> name ->
factory`` mapping held in plain dicts, so the registration order is preserved.
Every swappable search component (embedding backend, reranker, document
processor) registers its factory under a kind/name pair; consumers create
instances through ``create_provider`` instead of importing the concrete
backend.

Difference from the source registry (which is gated by env: an unknown or
unconfigured source simply returns None): here an unknown kind/name also
returns None, but a factory reached through a KNOWN name may raise
``ProviderConfigError`` at construction time — a known backend with a broken
configuration must fail fast, not silently disappear.
"""
from typing import Callable

# kind -> name -> factory(**kwargs) -> provider
_REGISTRY: dict[str, dict[str, Callable]] = {}


class ProviderError(RuntimeError):
    """A registered provider failed at run time (backend request, response)."""


class ProviderConfigError(ValueError):
    """A provider is misconfigured — fail fast at construction/startup."""


def register_provider(kind: str, name: str):
    """Provider factory decorator: @register_provider("embedding", "openai").

    Re-registering the same kind/name replaces the factory; the kind keeps
    its position in ``provider_kinds()``.
    """
    def deco(factory: Callable):
        _REGISTRY.setdefault(kind, {})[name] = factory
        return factory
    return deco


def create_provider(kind: str, name: str, **kwargs):
    """Create a provider by kind/name; None — if the name or kind is unknown.

    The factory may raise ``ProviderConfigError`` (invalid kwargs or
    environment-derived configuration) — that is the fail-fast contract, not
    a silent fallback.
    """
    factory = _REGISTRY.get(kind, {}).get(name)
    if factory is None:
        return None
    return factory(**kwargs)


def provider_names(kind: str) -> list[str]:
    """Names registered under a kind (registration order); [] for unknown kinds."""
    return list(_REGISTRY.get(kind, {}))


def provider_kinds() -> list[str]:
    """All known kinds (order of the first registration per kind)."""
    return list(_REGISTRY)
