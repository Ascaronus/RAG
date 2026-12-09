"""Settings shared by every service.

A single place that reads the environment variables common to all services
(Qdrant location and key, collection names, embedding model, tokenizer,
context budget). Service-specific settings live in ``rag.api.settings`` and
``rag.indexer.settings`` — only the genuinely shared values are here.

Values are read once at import time — the same semantics the services had
before the package split. Tests patch module attributes, not ``os.environ``.
"""
import os

QDRANT_URL = os.environ.get("QDRANT_URL", "http://qdrant:6333")
QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY", "")

COLLECTION = os.environ.get("RAG_COLLECTION", "code")
LEX_COLLECTION = os.environ.get("RAG_LEX_COLLECTION", "code_lex")

# Contract: embeddings on CPU, MiniLM-L12 multilingual (384 dims, ru/en/sr).
EMBED_MODEL = os.environ.get(
    "EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
EMBED_DIM = int(os.environ.get("EMBED_DIM", "384"))

# Exact token counter for the context budget (contract: <= 2048 tokens per
# response). o200k_base is a multilingual BPE (ru/en/sr); the BPE cache is
# baked into the images (TIKTOKEN_CACHE_DIR).
TOKENIZER_NAME = os.environ.get("RAG_TOKENIZER", "o200k_base")
MAX_CONTEXT_TOKENS = int(os.environ.get("RAG_MAX_CONTEXT_TOKENS", "2048"))