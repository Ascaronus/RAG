"""The retrieval-provider registry: kind -> adapter factory.

A small sibling of ``rag.providers.registry`` (the search-COMPONENT registry
for embedding/reranker/processor providers): same fail-fast shape, different
domain — here the registered things are SEARCH BACKENDS behind the retrieval
contract. Keeping the two registries apart keeps "provider of a search
component" and "retrieval provider" from blurring.

Factories are registered by kind (``local``, ``http_json``, ...); a config
entry names one kind and carries the kind-specific config. An unknown kind
is a ``RetrievalConfigError`` listing the known kinds — a config can never
silently run no adapter.
"""
from rag.retrieval.contract import RetrievalConfigError

# kind -> factory(name=..., config=..., context=...) -> RetrievalProvider
_FACTORIES: dict[str, object] = {}


def register_retriever(kind: str):
    """Decorator registering the adapter factory for a provider kind."""
    def decorator(factory):
        if not kind or not isinstance(kind, str):
            raise RetrievalConfigError("retrieval provider kind must be a non-empty string")
        if kind in _FACTORIES:
            raise RetrievalConfigError(f"duplicate retrieval provider kind {kind!r}")
        _FACTORIES[kind] = factory
        return factory
    return decorator


def create_retriever(name: str, kind: str, config: dict,
                     context: dict | None = None):
    """Build the adapter for one config entry.

    ``context`` is the orchestrator's live routing context (the local search
    function); adapters read what they need from it at call time.
    """
    factory = _FACTORIES.get(kind)
    if factory is None:
        known = ", ".join(sorted(_FACTORIES)) or "(none)"
        raise RetrievalConfigError(
            f"unknown retrieval provider kind {kind!r} for {name!r} "
            f"(known kinds: {known})")
    return factory(name=name, config=config, context=context or {})


def retriever_kinds() -> tuple[str, ...]:
    """The registered kinds, sorted (diagnostics)."""
    return tuple(sorted(_FACTORIES))
