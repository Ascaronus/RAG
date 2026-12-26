"""The local retrieval provider: the built-in pipeline behind the contract.

The built-in search is a provider like any other — it just runs IN PROCESS:
no HTTP to our own API, the current rights check, budget and ranking are
reused as they are (the orchestrator calls the pipeline through the search
function the API layer binds at startup). That keeps the historical local
behaviour byte-for-byte while making it selectable/mergeable like an
external engine.
"""
from rag.retrieval.contract import (
    RETRIEVAL_CONTRACT_VERSION,
    ProviderCapabilities,
    ProviderHit,
    ProviderSearchError,
    ProviderSearchResult,
    RetrievalConfigError,
    RetrievalRequest,
)
from rag.retrieval.registry import register_retriever

# The local pipeline stats the multi-provider response envelope mirrors.
_DETAIL_KEYS = ("hybrid", "dense_hits", "lexical_hits", "hydrated", "rerank",
                "model", "models", "expanded")


@register_retriever("local")
class LocalRetriever:
    """The built-in search pipeline expressed as a retrieval provider."""

    kind = "local"
    contract_version = RETRIEVAL_CONTRACT_VERSION

    def __init__(self, name: str, config: dict | None = None,
                 context: dict | None = None):
        if config:
            raise RetrievalConfigError("the local provider takes no config")
        self.name = name
        # the LIVE context dict: the search function is bound by the API
        # layer at startup and may appear after this instance was built
        self._context = context if context is not None else {}

    def capabilities(self) -> ProviderCapabilities:
        return ProviderCapabilities(
            supports_filters=True,
            supports_language=False,
            supports_budget=True,
            supports_availability=True,
            supports_versions=True,
            supports_url=True,
            notes=("language: the embedding model is natively multilingual, "
                   "the option is not applied",),
        )

    def search(self, req: RetrievalRequest) -> ProviderSearchResult:
        search_fn = self._context.get("local_search_fn")
        if search_fn is None:
            raise ProviderSearchError(
                "config", "the local provider has no search function bound")
        try:
            envelope = search_fn(req) or {}
        except Exception as e:
            # the pipeline signals failures as HTTPException; carry the
            # detail (already redacted by the pipeline) as the failure text
            detail = getattr(e, "detail", None)
            raise ProviderSearchError(
                "internal", str(detail or e)[:300]) from None
        hits: list[ProviderHit] = []
        for row in envelope.get("results") or []:
            if not isinstance(row, dict):
                continue
            score = row.get("score")
            hits.append(ProviderHit(
                provider=self.name,
                doc_id=str(row.get("id", "")),
                text=row.get("text") or "",
                url=row.get("url") or "",
                version=row.get("commit") or "",
                rank=int(row.get("rank", 0) or 0),
                score=float(score) if isinstance(score, (int, float))
                and not isinstance(score, bool) else None,
                title=row.get("title") or "",
                meta={
                    "plain_id": True,
                    "repo": row.get("repo") or "",
                    "path": row.get("path") or "",
                    "source": row.get("source") or "",
                    "kind": row.get("kind") or "",
                    "commit": row.get("commit") or "",
                    "branch": row.get("branch") or "",
                    "chunk": row.get("chunk") or 0,
                    "is_history": bool(row.get("is_history", False)),
                },
            ))
        detail = {key: envelope[key] for key in _DETAIL_KEYS if key in envelope}
        return ProviderSearchResult(hits=hits, detail=detail)

    def health(self) -> dict:
        return {"healthy": True, "detail": "the built-in pipeline runs in process"}
