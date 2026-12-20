"""Tests for the reranker provider (rag.providers.rerank).

The real CrossEncoder is never driven against a live model: its ONNX session
is lazy, so constructing one proves the factory does not load the model and
that the module imports safely without onnxruntime (which is absent from the
test image).
"""
import pathlib
import re

from rag.providers import rerank as rerank_module
from rag.providers.registry import create_provider, provider_names
from rag.providers.rerank import (CrossEncoderProvider,
                                  create_cross_encoder_provider)


class FakeScorer:
    """Stand-in with the CrossEncoder surface: .scores / .loaded."""

    def __init__(self):
        self.is_loaded = False
        self.calls: list[tuple[str, list[str]]] = []

    def loaded(self) -> bool:
        return self.is_loaded

    def scores(self, query: str, texts: list[str]) -> list[float]:
        self.calls.append((query, texts))
        return [0.25] * len(texts)


def test_cross_encoder_provider_delegates():
    scorer = FakeScorer()
    provider = CrossEncoderProvider(scorer)
    assert provider.name == "cross_encoder"
    assert provider.loaded() is False
    scorer.is_loaded = True
    assert provider.loaded() is True
    assert provider.scores("q", ["a", "b"]) == [0.25, 0.25]
    assert scorer.calls == [("q", ["a", "b"])]


def test_factory_builds_without_model_load():
    # CrossEncoder() construction is lazy (no ONNX session until scores()),
    # so this works in an image without onnxruntime — and proves the factory
    # does not trigger a model load.
    provider = create_cross_encoder_provider()
    assert isinstance(provider, CrossEncoderProvider)
    assert provider.name == "cross_encoder"
    assert provider.loaded() is False


def test_factory_registered():
    assert "cross_encoder" in provider_names("reranker")
    provider = create_provider("reranker", "cross_encoder")
    assert isinstance(provider, CrossEncoderProvider)
    assert provider.loaded() is False


def test_no_module_level_api_import():
    # Layering: the indexer must not pull the api package — rag.api may only
    # appear as a lazy (indented) import inside the factory, never at the
    # module top level.
    source = pathlib.Path(rerank_module.__file__).read_text(encoding="utf-8")
    assert re.search(r"^from rag\.api|^import rag\.api", source, re.M) is None
