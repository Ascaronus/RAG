"""Indexer-specific settings (env read once at import time).

Values shared by every service (Qdrant location, collection names, embedding
model, dimensions) live in ``rag.config``. Note: ``RAG_LEX_ENABLED`` has a
DIFFERENT default rule here than in the API (``("0", "false", "no", "")`` vs
``("0", "off", "false")``) — kept byte-for-byte from the original service.
"""
import os
from pathlib import Path

# Contract: the whole RAG <= 2 CPU in total; indexer gets 0.3 and one BLAS thread
os.environ.setdefault("OMP_NUM_THREADS", "1")

from rag import config  # noqa: E402  (set OMP before any BLAS-loaded import)

GITHUB_TOKEN = os.environ.get("GITHUB_TOKEN", "")
RAG_REPOS = [r.strip() for r in os.environ.get("RAG_REPOS", "").split(",") if r.strip()]
POLL_SECONDS = int(os.environ.get("RAG_POLL_SECONDS", "300"))
MAX_FILE_KB = int(os.environ.get("RAG_MAX_FILE_KB", "128"))
REPOS_DIR = Path(os.environ.get("RAG_REPOS_DIR", "/repos"))
# Recreating the collection on a dimension mismatch — only with explicit consent.
ALLOW_RECREATE = os.environ.get("RAG_ALLOW_RECREATE", "").strip().lower() in ("1", "true", "yes")

# The hybrid's lexical channel (stage 6): indexer-side enable rule (see above).
LEX_ENABLED = os.environ.get("RAG_LEX_ENABLED", "1").strip().lower() not in ("0", "false", "no", "")

# Convenience aliases so the rest of the package reads like the original code.
QDRANT_URL = config.QDRANT_URL
QDRANT_API_KEY = config.QDRANT_API_KEY
COLLECTION = config.COLLECTION
LEX_COLLECTION = config.LEX_COLLECTION
MODEL = config.EMBED_MODEL
DIM = config.EMBED_DIM
