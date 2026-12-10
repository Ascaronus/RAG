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

# Indexing schedule (plan item 20): explicit cycle interval, activity window
# ("HH:MM-HH:MM" local time, empty = always) and on-start control. The window
# arithmetic lives in ``rag.indexer.schedule`` (pure, tested); a control-plane
# pause always wins over the window (the pause is checked inside sync_all).
from rag.indexer.schedule import resolve_interval_sec  # noqa: E402

SYNC_INTERVAL_SEC = resolve_interval_sec(os.environ.get("RAG_SYNC_INTERVAL_SEC", ""), POLL_SECONDS)
SYNC_WINDOW = os.environ.get("RAG_SYNC_WINDOW", "").strip()
# unset/empty = default (run on start); only 0/false/no defer the first cycle
SYNC_ON_START = os.environ.get("RAG_SYNC_ON_START", "").strip().lower() not in ("0", "false", "no")

MAX_FILE_KB = int(os.environ.get("RAG_MAX_FILE_KB", "128"))
REPOS_DIR = Path(os.environ.get("RAG_REPOS_DIR", "/repos"))
# Content deduplication (plan item 35): identical normalized text is indexed
# once per (key, path); duplicates are flagged in state.json, never embedded.
# Kill switch for the rare corpus that legitimately carries copies.
DEDUP_ENABLED = os.environ.get("RAG_DEDUP", "1").strip().lower() not in ("0", "false", "no", "")

# Recreating the collection on a dimension mismatch — only with explicit consent.
ALLOW_RECREATE = os.environ.get("RAG_ALLOW_RECREATE", "").strip().lower() in ("1", "true", "yes")

# The hybrid's lexical channel (stage 6): indexer-side enable rule (see above).
LEX_ENABLED = os.environ.get("RAG_LEX_ENABLED", "1").strip().lower() not in ("0", "false", "no", "")

# Knowledge bases (plan item 23): RAG_KB_MAP routes (source, repo) pairs to
# named knowledge bases; every indexed point gets the `kb` payload field
# resolved by rag.kb.kb_for(). Empty RAG_KB_MAP = the feature is off: all
# points get KB_DEFAULT ("default" unless RAG_KB_DEFAULT is set). Read here as
# well as in rag.config so the indexer never depends on the API's settings.
from rag.kb import parse_kb_map  # noqa: E402

KB_MAP_RAW = os.environ.get("RAG_KB_MAP", "")
KB_DEFAULT = os.environ.get("RAG_KB_DEFAULT", "default")
KB_MAP = parse_kb_map(KB_MAP_RAW)

# Convenience aliases so the rest of the package reads like the original code.
QDRANT_URL = config.QDRANT_URL
QDRANT_API_KEY = config.QDRANT_API_KEY
COLLECTION = config.COLLECTION
LEX_COLLECTION = config.LEX_COLLECTION
MODEL = config.EMBED_MODEL
DIM = config.EMBED_DIM
