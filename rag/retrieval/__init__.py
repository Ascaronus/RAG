"""Universal retrieval providers: one search contract, many engines.

The package lets a client search the built-in pipeline, a third-party RAG
engine, or several at once through ONE contract (``POST /search``); swapping
an engine is a configuration change, not a client or pipeline change.

Layout:

- :mod:`rag.retrieval.contract` — the versioned provider contract (request,
  hits, capabilities, outcomes, failure kinds);
- :mod:`rag.retrieval.registry` — the kind -> adapter factory registry;
- :mod:`rag.retrieval.config` — the strict ``RAG_RETRIEVAL_PROVIDERS`` /
  ``retrieval_providers.json`` plan (control > env > default);
- :mod:`rag.retrieval.local` — the built-in pipeline as a provider (in
  process, no HTTP to our own API);
- :mod:`rag.retrieval.http_json` — the generic JSON-over-HTTP adapter for
  third-party engines (every outbound call through rag.http_client);
- :mod:`rag.retrieval.orchestrator` — routing, the shared deadline, the
  circuit breaker, the ACL gate, the merge and the diagnostics;
- :mod:`rag.retrieval.merge` — cross-provider dedup + N-channel RRF;
- :mod:`rag.retrieval.stats` — the process-local routing statistics.

The API layer (``rag.api.services.search``) binds the built-in pipeline into
the orchestrator and merges the candidates into the response; the routing,
deadline and breaker rules live here, away from the pipeline.

Importing this package registers the built-in adapter kinds (``local``,
``http_json``) in the registry, so every consumer (API, panel, tests) sees
the same kind menu without importing the adapters by hand.
"""
from rag.retrieval.contract import (
    SUPPORTED_CONTRACT_VERSIONS,
    RETRIEVAL_CONTRACT_VERSION,
    ProviderCapabilities,
    ProviderFailure,
    ProviderHit,
    ProviderOutcome,
    ProviderSearchError,
    ProviderSearchResult,
    RetrievalConfigError,
    RetrievalError,
    RetrievalProvider,
    RetrievalRequest,
)
from rag.retrieval.registry import (
    create_retriever,
    register_retriever,
    retriever_kinds,
)

# Side-effect imports: registering the built-in kinds (see the module
# docstring). Imported for their registration, not for their names.
from rag.retrieval import http_json as _http_json  # noqa: E402,F401
from rag.retrieval import local as _local  # noqa: E402,F401

__all__ = [
    "SUPPORTED_CONTRACT_VERSIONS",
    "RETRIEVAL_CONTRACT_VERSION",
    "ProviderCapabilities",
    "ProviderFailure",
    "ProviderHit",
    "ProviderOutcome",
    "ProviderSearchError",
    "ProviderSearchResult",
    "RetrievalConfigError",
    "RetrievalError",
    "RetrievalProvider",
    "RetrievalRequest",
    "create_retriever",
    "register_retriever",
    "retriever_kinds",
]
