"""Indexer-specific settings (env read once at import time).

Values shared by every service (Qdrant location, collection names, embedding
model, dimensions) live in ``rag.config``. Note: ``RAG_LEX_ENABLED`` has a
DIFFERENT default rule here than in the API (``("0", "false", "no", "")`` vs
``("0", "off", "false")``) — kept byte-for-byte from the original service.
"""
import os
import socket
from pathlib import Path

# Contract: the whole RAG <= 2 CPU in total; indexer gets 0.3 and one BLAS thread
os.environ.setdefault("OMP_NUM_THREADS", "1")

from rag.secrets import resolve_secret_file_refs  # noqa: E402

# Credential bootstrap (Docker-secrets style): every ``<BASE>_FILE`` with a
# non-empty path fills ``<BASE>`` when the direct value is unset, before any
# secret is read below. Only the reference NAMES reach the log, never the
# values; a reference to an unreadable file is a warning, not a crash.
# RAG_LESSONS_FILE is excluded from the scan: it is the PATH of the lessons
# JSON store (ADR-0004), not a secret reference (same exclusion as in
# rag/api/settings.py).
_secret_scan = {k: v for k, v in os.environ.items()
                if k != "RAG_LESSONS_FILE"}
_resolved_refs, _ref_warnings = resolve_secret_file_refs(_secret_scan)
if _resolved_refs:
    os.environ.update(_resolved_refs)
    print(f"[secrets] resolved {len(_resolved_refs)} secret file reference(s): "
          + ", ".join(sorted(_resolved_refs)), flush=True)
for _w in _ref_warnings:
    print(f"[secrets] warning: {_w} points to an unreadable file; skipped",
          flush=True)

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

# Optional external OCR endpoint (plan item 33, TB-58): a scanned PDF whose
# extracted text is too short is posted to OCR_URL as multipart/form-data.
# Off by default: an empty URL keeps the historical extractor behaviour
# byte-for-byte (see rag.indexer.extractors.pdf / .ocr).
OCR_URL = os.environ.get("RAG_OCR_URL", "")
# Optional Bearer token for the endpoint; sent only as a request header and
# never written into log or error texts.
OCR_API_KEY = os.environ.get("RAG_OCR_API_KEY", "")
# Per-request timeout in seconds for the OCR call.
OCR_TIMEOUT_SEC = int(os.environ.get("RAG_OCR_TIMEOUT", "30"))

# Recreating the collection on a dimension mismatch — only with explicit consent.
ALLOW_RECREATE = os.environ.get("RAG_ALLOW_RECREATE", "").strip().lower() in ("1", "true", "yes")

# Distributed indexing (plan item 46, TB-58): several indexer replicas share
# one /repos volume and process disjoint source subsets via file claims.
# Off by default ("0"/empty): the single-worker behaviour stays byte-for-byte
# the old one (shared state.json, no claim files).
DISTRIBUTED_ENABLED = os.environ.get("RAG_DISTRIBUTED", "").strip().lower() not in ("", "0", "false", "no")
# Worker identity for claims and the per-worker state/heartbeat files. The
# hostname is the default because replicas usually have distinct hostnames.
WORKER_ID = os.environ.get("RAG_WORKER_ID", "").strip() or socket.gethostname()
# Claim lifetime in seconds: a claim older than this is stale and may be
# taken over by another replica. Default 900 (15 min) survives two missed
# default cycles (SYNC_INTERVAL_SEC = 300) before the work is re-picked.
CLAIM_TTL_SEC = int(os.environ.get("RAG_CLAIM_TTL_SEC", "900"))

# History indexing (TB-63): opt-in backfill of old commits and branches into
# the same collection. Off by default: the default search keeps returning the
# current state only and the index stays byte-for-byte like 0.6.0. Enabling is
# an operator decision paired with the retention policy below (owner decision
# 2026-12-10, CHANGE-PLAN.md).
HISTORY_ENABLED = os.environ.get("RAG_HISTORY_ENABLED", "").strip().lower() not in ("", "0", "false", "no")
# How deep the history goes per branch: the fetch depth and the backfill window
# for the first pass over a branch. Default 50.
HISTORY_DEPTH = int(os.environ.get("RAG_HISTORY_DEPTH", "50"))
# Branch selection: empty = the default branch only; "*" = every remote branch;
# or an explicit comma-separated list of branch names.
HISTORY_BRANCHES = os.environ.get("RAG_HISTORY_BRANCHES", "").strip()
# Retention (a retention policy is mandatory when history is on): keep at most
# this many versions per (branch, path); older versions are pruned by the
# retention pass in rag.indexer.history. Default 20.
HISTORY_KEEP = int(os.environ.get("RAG_HISTORY_KEEP", "20"))
# Optional age cap in days: history points whose commit is older than this are
# pruned too. 0 (default) = no age pruning.
HISTORY_MAX_AGE_DAYS = int(os.environ.get("RAG_HISTORY_MAX_AGE_DAYS", "0"))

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
