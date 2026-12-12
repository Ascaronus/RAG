"""Settings shared by every service.

A single place that reads the environment variables common to all services
(Qdrant location and key, collection names, embedding model, tokenizer,
context budget). Service-specific settings live in ``rag.api.settings`` and
``rag.indexer.settings`` — only the genuinely shared values are here.

Values are read once at import time — the same semantics the services had
before the package split. Tests patch module attributes, not ``os.environ``.
"""
import os

from rag.kb import parse_kb_map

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

# Knowledge bases (plan item 23): RAG_KB_MAP routes points to named knowledge
# bases; the indexer stamps the `kb` payload field and the search API filters
# by it. Empty RAG_KB_MAP = the feature is off: every point gets KB_DEFAULT.
# Parsed here as well so the API-side tools (backfill report) can read it.
KB_MAP_RAW = os.environ.get("RAG_KB_MAP", "")
KB_DEFAULT = os.environ.get("RAG_KB_DEFAULT", "default")
KB_MAP = parse_kb_map(KB_MAP_RAW)

# Per-tenant index isolation (epic TB-64, ADR-0001): a tenant is a knowledge
# base (kb), and each tenant gets its own pair of Qdrant collections (dense
# plus the lexical sparse mirror). Off by default: with the flag unset the
# system keeps the historical single-collection behaviour byte-for-byte.
# Enable with RAG_TENANT_ISOLATION=1/true/yes; the startup gate
# (rag.tenant.check_tenant_gate) then requires every API key to carry a kb
# scope, so an unscoped legacy key cannot start the service in this mode.
TENANT_ISOLATION = os.environ.get("RAG_TENANT_ISOLATION", "").strip().lower() in ("1", "true", "yes")