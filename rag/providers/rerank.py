"""Reranker provider interface (search-component independence).

Layering note: ``VectorStore`` (``rag.store``) already IS the search provider
interface — the backend-neutral operation set both services rely on (Qdrant
and sqlite backends behind one protocol). It is intentionally NOT duplicated
here; this module covers only the OPTIONAL stage-2 reranker, which is a
separate pluggable component of the retrieval pipeline.

The real scorer (``rag.api.services.rerank.CrossEncoder``, ONNX) is imported
lazily INSIDE the factory: the indexer process must not pull the api package
at import time, and ``CrossEncoder`` creates its ONNX session on first use —
constructing a provider never loads the model, so this module is safe to
import without onnxruntime.
"""
from typing import Protocol

from .registry import register_provider


class RerankerProvider(Protocol):
    """Backend-neutral reranker contract: score (query, text) pairs.

    ``scores`` returns one float per text (higher = more relevant);
    ``loaded()`` reports whether the underlying model is in memory.
    """

    name: str

    def loaded(self) -> bool: ...

    def scores(self, query: str, texts: list[str]) -> list[float]: ...


class CrossEncoderProvider:
    """Adapter over any object with ``.scores(query, texts)`` / ``.loaded()``.

    The scorer is injected: tests pass a fake, the registry factory passes
    the real ``rag.api.services.rerank.CrossEncoder``.
    """

    name = "cross_encoder"

    def __init__(self, scorer):
        self._scorer = scorer

    def loaded(self) -> bool:
        return self._scorer.loaded()

    def scores(self, query: str, texts: list[str]) -> list[float]:
        return self._scorer.scores(query, texts)


@register_provider("reranker", "cross_encoder")
def create_cross_encoder_provider(max_length: int = 256) -> CrossEncoderProvider:
    """Build the real cross-encoder adapter (the api import stays lazy).

    ``CrossEncoder`` construction is cheap: the ONNX session loads on the
    first ``scores()`` call, so this factory never fails for a missing model
    or a missing onnxruntime — it only fails if the api module itself is
    broken.
    """
    from rag.api.services.rerank import CrossEncoder  # lazy: api package

    return CrossEncoderProvider(CrossEncoder(max_length=max_length))
