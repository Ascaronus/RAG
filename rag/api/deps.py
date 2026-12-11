"""Process-wide singletons: the Qdrant client, the embedding model, the reranker.

Also the API-facing error helpers: Qdrant error texts may reach a response and
may contain URLs, so they are redacted against the known secret values
(``rag.settings.SECRET_ENV``) before leaving the process.

The API-key ACL store (TB-59 phase 1) lives here too: it is an api-service
singleton, deliberately NOT in settings.py, which the web panel imports for
the key contract alone (the web container does not mount the repos volume
where the ACL file lives).
"""
import os

from rag import acl, config
from rag.api import settings
from rag.api.services import rerank as rerank_mod
from rag.qdrant import Qdrant, QdrantError
from rag.secrets import redact as _secret_redact
from rag.store import get_store

CLIENT = Qdrant(config.QDRANT_URL, config.QDRANT_API_KEY)
# Vector-store facade: the services go through STORE (step D2a), and since
# step D2b the backend is selected by RAG_VECTOR_BACKEND (qdrant default,
# sqlite optional - plan item 47); CLIENT stays as the raw client seam.
STORE = get_store()

# Named API keys with kb/source/repo scopes (TB-59 phase 1): env keys become
# legacy unscoped principals; RAG_ACL_FILE (optional) adds the file principals.
# Unset RAG_ACL_FILE = the feature is off, behaviour identical to before TB-59.
# A set but missing or invalid file raises at import: fail fast at startup
# instead of running with a silently wrong ACL (the RAG_KB_MAP pattern).
ACL_STORE = acl.build_store(settings.API_KEYS, os.environ.get("RAG_ACL_FILE", "").strip())

_model = None


def get_model():
    """Lazy FastEmbed session (the model download/load happens on first search)."""
    global _model
    if _model is None:
        from fastembed import TextEmbedding

        _model = TextEmbedding(model_name=config.EMBED_MODEL)
    return _model


_rerank_model: rerank_mod.CrossEncoder | None = None


def get_reranker() -> rerank_mod.CrossEncoder:
    """Lazily created cross-encoder session (one per process)."""
    global _rerank_model
    if _rerank_model is None:
        _rerank_model = rerank_mod.CrossEncoder(max_length=settings.RERANK_MAXLEN)
    return _rerank_model


def model_loaded() -> bool:
    """Whether the embedding session is created (lazy: first search)."""
    return _model is not None


def rerank_loaded() -> bool:
    """Whether the reranker ONNX session is created (lazy: first rerank)."""
    return _rerank_model is not None and _rerank_model.loaded()


def redact(text) -> str:
    return _secret_redact(text, settings.SECRET_ENV)


def qdrant_error(e: QdrantError) -> str:
    return redact(f"qdrant {e.code}: {e.detail[:400]}")