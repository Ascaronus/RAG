"""Pluggable search-component providers (search-component independence).

One seam per swappable component of the retrieval pipeline: embedding
backends, rerankers and document processors — each registered in a universal
kind/name registry and created through factories instead of hard imports.

The package stays light to import: fastembed, onnxruntime and the api package
are all imported lazily inside the constructors/factories, never at module
level (the indexer process must not drag the api stack in).

Note: the vector-store layer already has its provider interface —
``VectorStore`` in ``rag.store`` — and is intentionally not duplicated here.
"""
from .embeddings import (EmbedProviderError, EmbeddingProvider,
                         FastEmbedProvider, OpenAICompatProvider,
                         get_embedding_provider, reset_embedding_provider)
from .processors import (DocumentProcessor, ExtractorsProcessor,
                         custom_processor_exts, processor_for,
                         register_processor, reset_processors)
from .registry import (ProviderConfigError, ProviderError, create_provider,
                       provider_kinds, provider_names, register_provider)
from .rerank import (CrossEncoderProvider, RerankerProvider,
                     create_cross_encoder_provider)

__all__ = [
    # registry
    "ProviderError",
    "ProviderConfigError",
    "register_provider",
    "create_provider",
    "provider_names",
    "provider_kinds",
    # embeddings
    "EmbeddingProvider",
    "FastEmbedProvider",
    "OpenAICompatProvider",
    "EmbedProviderError",
    "get_embedding_provider",
    "reset_embedding_provider",
    # rerank
    "RerankerProvider",
    "CrossEncoderProvider",
    "create_cross_encoder_provider",
    # processors
    "DocumentProcessor",
    "ExtractorsProcessor",
    "register_processor",
    "processor_for",
    "custom_processor_exts",
    "reset_processors",
]
