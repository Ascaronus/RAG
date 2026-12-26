"""The versioned retrieval-provider contract (universal retrieval interface).

One contract for every search backend behind ``POST /search``: the built-in
pipeline, an external RAG engine or several at once. A provider adapts the
unified request into the provider's own protocol and maps the answer back
into the unified hit schema; routing, merging, the shared deadline and the
failover live in :mod:`rag.retrieval.orchestrator`, not in the adapters.

Versioning: ``RETRIEVAL_CONTRACT_VERSION`` is the contract revision a
provider is written against. A configuration entry may declare the revision
it implements (``contract``); an entry whose revision is not in
``SUPPORTED_CONTRACT_VERSIONS`` is rejected at parse time (fail fast), so a
config written for a future contract never runs against an old service.

Rules the contract enforces (see docs/RETRIEVAL.md):

- a hit must carry a text fragment: a response with only generated text and
  no source fragments is not evidence and never becomes a result;
- provider scores are engine-local and incomparable across engines; merging
  uses ranks (RRF), and every merged hit keeps the per-source rank/score;
- ``ProviderSearchError.kind`` classifies failures with the shared HTTP
  client's kinds (``blocked``, ``timeout``, ``status``, ...) plus the
  retrieval-layer ones (``parse``, ``acl``, ``breaker``, ``internal``).
"""
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

# The contract revision this implementation speaks. Bump (and extend
# SUPPORTED_CONTRACT_VERSIONS) on a breaking change to the shapes below.
RETRIEVAL_CONTRACT_VERSION = 1
SUPPORTED_CONTRACT_VERSIONS = frozenset({1})

# Failure classification. The HTTP kinds come from rag.http_client (the
# shared outbound client); the rest are retrieval-layer specific.
FAILURE_KINDS = frozenset({
    # transport / security (rag.http_client)
    "config", "blocked", "dns", "network", "timeout", "status", "size",
    "protocol", "deadline",
    # retrieval layer
    "parse", "acl", "breaker", "internal",
})


class RetrievalError(RuntimeError):
    """Base class of the retrieval-layer errors."""


class RetrievalConfigError(ValueError):
    """Invalid provider configuration or registry usage (fail fast)."""


class ProviderSearchError(RetrievalError):
    """A provider failed a search.

    ``kind`` is one of :data:`FAILURE_KINDS`; ``message`` must be safe to
    show (the HTTP client sanitizes its own messages against the known
    secrets before they reach here); ``status`` carries the HTTP status for
    ``kind == "status"``.
    """

    def __init__(self, kind: str, message: str, status: int | None = None):
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.status = status


@dataclass(frozen=True)
class ProviderCapabilities:
    """What a provider can honour, declared up front (diagnostics + routing).

    Unsupported options are handled explicitly, never silently: a request
    with filters excludes a provider without ``supports_filters`` BEFORE the
    call; an option no selected provider supports is reported back as
    dropped (``providers.options_dropped`` in the response).
    """

    supports_filters: bool = True
    supports_language: bool = False
    supports_budget: bool = False
    supports_availability: bool = True
    supports_versions: bool = False
    supports_url: bool = True
    notes: tuple[str, ...] = ()

    def as_dict(self) -> dict:
        return {
            "supports_filters": self.supports_filters,
            "supports_language": self.supports_language,
            "supports_budget": self.supports_budget,
            "supports_availability": self.supports_availability,
            "supports_versions": self.supports_versions,
            "supports_url": self.supports_url,
            "notes": list(self.notes),
        }


@dataclass
class RetrievalRequest:
    """The unified search request every provider receives.

    ``deadline`` is an absolute :func:`time.monotonic` value shared by every
    provider of one search (the orchestrator sets it; each adapter spends the
    remainder, never a fresh budget). ``context`` is the internal routing
    context (the original request, the channel, the principal) — it never
    leaves the process and is never serialized.
    """

    query: str
    top_k: int = 3
    max_tokens: int | None = None
    filters: dict | None = None
    language: str | None = None
    deadline: float | None = None
    request_id: str = ""
    context: dict | None = None


@dataclass(frozen=True)
class ProviderHit:
    """One result fragment in the unified schema.

    ``score`` is the provider's OWN score (cosine, BM25, engine rank score):
    engines use incompatible scales, so scores are never compared across
    providers — only ranks are merged (RRF). ``rank`` is the 1-based place in
    the provider's answer. ``meta`` carries the provenance the output schema
    needs (repo/path/source/kind/commit/...); ``plain_id`` marks a doc_id
    that is already globally unique (the built-in content-addressed ids).
    """

    provider: str
    doc_id: str
    text: str
    url: str = ""
    version: str = ""
    rank: int = 0
    score: float | None = None
    title: str = ""
    meta: dict = field(default_factory=dict)


@dataclass
class ProviderSearchResult:
    """A provider's answer: the hits plus provider-specific extras.

    ``detail`` is free-form and provider-private; the orchestrator only
    reads the built-in channel's detail (the local pipeline stats) to fill
    the response envelope.
    """

    hits: list[ProviderHit] = field(default_factory=list)
    detail: dict = field(default_factory=dict)


@dataclass(frozen=True)
class ProviderFailure:
    """Why a provider did not answer (safe to show: no secrets, no query)."""

    provider: str
    kind: str
    message: str
    status: int | None = None

    def as_dict(self) -> dict:
        return {
            "provider": self.provider,
            "kind": self.kind,
            "message": self.message,
            "status": self.status,
        }


@dataclass
class ProviderOutcome:
    """One provider's result of one search: ok / empty / error / skipped.

    ``empty`` (a successful answer with zero hits) is deliberately distinct
    from ``error`` (the provider failed) — the response tells the client
    apart. ``skipped`` never reached the provider (``reason``: acl, breaker,
    disabled, filter_unsupported).
    """

    provider: str
    status: str
    hits: list[ProviderHit] = field(default_factory=list)
    failure: ProviderFailure | None = None
    elapsed_ms: float = 0.0
    reason: str = ""
    detail: dict = field(default_factory=dict)


@runtime_checkable
class RetrievalProvider(Protocol):
    """The adapter interface: capabilities, search, availability."""

    name: str
    kind: str
    contract_version: int

    def capabilities(self) -> ProviderCapabilities:
        """What the provider honours (routing + diagnostics)."""

    def search(self, req: RetrievalRequest) -> ProviderSearchResult:
        """One search; raises :class:`ProviderSearchError` on failure."""

    def health(self) -> dict:
        """An availability check (``{"healthy": bool, ...}``)."""
