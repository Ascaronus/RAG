"""API-specific settings: search tuning, reranker config, API keys.

Values shared by every service (Qdrant location, collection names, embedding
model, tokenizer, context budget) live in ``rag.config``. Everything here is
read once at import time — the same semantics the single-file app had before
the package split. Tests patch module attributes, not ``os.environ``.
"""
import os

from rag.secrets import resolve_secret_file_refs

# Credential bootstrap (Docker-secrets style): every ``<BASE>_FILE`` with a
# non-empty path fills ``<BASE>`` when the direct value is unset, before ANY
# secret is read below. Only the reference NAMES reach the log, never the
# values; a reference to an unreadable file is a warning, not a crash
# (fail-safe: the service keeps running without that secret).
# RAG_LESSONS_FILE is excluded from the scan: it is the PATH of the lessons
# JSON store (ADR-0004), not a secret reference -- a missing file is the
# normal first-start state (the store is created on the first save), so
# scanning it would warn on every fresh start and, once the store exists,
# load the whole store content into the environment. The variable itself is
# read as a plain path setting below.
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

from rag.config import QDRANT_API_KEY  # noqa: E402  (resolve *_FILE refs first)

# Contract: embeddings on CPU, the whole RAG <= 2.2 CPU; api gets 0.4 cores.
os.environ.setdefault("OMP_NUM_THREADS", "1")

# ---------------- lexical channel ----------------

LEX_LIMIT = int(os.environ.get("RAG_LEX_LIMIT", "30"))
RRF_K = int(os.environ.get("RAG_RRF_K", "60"))
# The rank constant is computed per channel (lexical.rrf_scores takes a pair).
# The point: the dense channel's neighbouring places differ in meaning less than
# BM25's, so a single constant is not enough. Golden set at wlex=2.0:
# k_dense=20/k_lex=60 -> mrr@5 0.382, shared k=60 -> 0.360.
RRF_K_DENSE = int(os.environ.get("RAG_RRF_K_DENSE", str(RRF_K)))
RRF_K_LEX = int(os.environ.get("RAG_RRF_K_LEX", str(RRF_K)))
LEX_ENABLED = os.environ.get("RAG_LEX_ENABLED", "1").strip().lower() not in ("0", "off", "false")
# Weight of the lexical channel in RRF. Without a weight (1.0) lex floods dense: its rank 1
# (1/61 = 0.0164) beats dense rank 4 (1/64 = 0.0156) — the golden set showed
# an mrr drop 0.272 -> 0.223. 0.6 keeps lex as a booster, not the master.
LEX_WEIGHT = float(os.environ.get("RAG_LEX_WEIGHT", "0.6"))
# By default hybrid is NOT enabled: on the golden set the lexical channel is worse than dense
# at any weight (mrr 0.216..0.226 vs 0.269), so dense is the base mode,
# and lexical is enabled pointwise (`hybrid: true` in the request) for exact identifiers.
LEX_DEFAULT = os.environ.get("RAG_LEX_DEFAULT", "0").strip().lower() not in ("0", "off", "false")

# Bonus for the file path/title matching the query (lexical.path_bonus).
# The path is not indexed in BM25, and dense does not distinguish "the same module" from a
# foreign file with a similar phrase: 17 of 21 golden-set misses — the expected file is in the
# selection, but at place 9..68. The multiplier is capped, otherwise it would override
# a fair dense hit at rank 1..5 (pb=2.0 without a cap: +12 cases and −5
# regressions; pb=1.0 cap=1.0 threshold 2: +13 cases, no regressions).
# 0 = mode disabled, behavior unchanged.
PATH_BONUS = float(os.environ.get("RAG_PATH_BONUS", "0"))
PATH_BONUS_CAP = float(os.environ.get("RAG_PATH_BONUS_CAP", "1.0"))
PATH_BONUS_MIN_TERMS = max(1, int(os.environ.get("RAG_PATH_BONUS_MIN_TERMS", "2")))
PATH_BONUS_TITLE = os.environ.get("RAG_PATH_BONUS_TITLE", "1").strip().lower() not in ("0", "off", "false")

# Exact identifier boost (TB-68): when the query names an identifier-shaped
# token ("TB-61", "RAG-123"), hits whose path/title carry that identifier get
# a multiplier of (1 + weight) per distinct match -- RRF alone cannot lift the
# exact match: it lives only in the lexical channel (rank 1 -> 2.0/61 = 0.033)
# while a dense rank-1 hit starts at 1/(20+1) = 0.048 (measured: query "TB-61"
# returned the epic siblings instead of TB-61). The default 2.0 triples an
# exact hit -- decisive on the RRF scale yet untouched by queries that name no
# identifier; 0 disables the stage. See lexical.exact_id_boost.
EXACT_ID_BONUS = float(os.environ.get("RAG_EXACT_ID_BONUS", "2.0"))

# Public-repository privacy: the repository allow-list applies to git points only.
RAG_REPOS = [r.strip() for r in os.environ.get("RAG_REPOS", "").split(",") if r.strip()]

# ---------------- search selection ----------------

# Width of the dense selection from Qdrant before the "one chunk per document" dedup.
# 3 (the historical top_k*3) gave fewer documents in Top-K than requested: after
# dedup there were only 2-3 records at top_k=5. The default 8 was tuned on the golden set.
SEARCH_FETCH_MULT = max(1, int(os.environ.get("RAG_SEARCH_FETCH_MULT", "8")))
SEARCH_FETCH_MIN = max(8, int(os.environ.get("RAG_SEARCH_FETCH_MIN", "64")))

# ---------------- untrusted context marking ----------------
# Prompt-injection marking (RAG_UNTRUSTED_MARK, off by default): indexed
# document text is untrusted input from an LLM client's point of view. With
# the flag on, POST /search answers carry an additive top-level
# "untrusted_context": true field (hits stay untouched: this is a machine
# API) and the MCP server wraps document results with a warning preamble and
# per-document delimiters (rag/mcp/server.py reads the same variable).
# Marking is a signal to clients, not a protection guarantee. Off = the
# response shape is byte-for-byte the historical one.
UNTRUSTED_MARK = os.environ.get("RAG_UNTRUSTED_MARK", "").strip().lower() in ("1", "on", "true", "yes")

# ---------------- query cache ----------------
# In-memory TTL cache of identical searches (seconds). 0 = disabled (default):
# the index is refreshed every few minutes, so serving slightly stale results
# is an opt-in trade-off. Per-process cache: not shared between replicas, not
# persisted across restarts. The cache key covers query, top_k, max_tokens,
# filters and the hybrid flag; errors are never cached.
SEARCH_CACHE_TTL = float(os.environ.get("RAG_SEARCH_CACHE_TTL", "0"))
SEARCH_CACHE_MAX = max(1, int(os.environ.get("RAG_SEARCH_CACHE_MAX", "128")))

# ---------------- query expansion (TB-58 item 42) ----------------
# Deterministic glossary-driven query expansion (rag/query_expansion.py): when
# a dictionary term (key or variant, word-boundary, case-insensitive) occurs in
# the query, the entry's other variants are appended before embedding and BM25.
# OFF by default; the dictionary is optional (enabled without a dictionary is a
# no-op passthrough). RAG_SYNONYMS_FILE wins over RAG_SYNONYMS when both are
# set; the dictionary is cached at first use, so edits need an API restart.
QUERY_EXPANSION = os.environ.get("RAG_QUERY_EXPANSION", "").strip().lower() in ("1", "true", "yes")
SYNONYMS_FILE = os.environ.get("RAG_SYNONYMS_FILE", "")
SYNONYMS = os.environ.get("RAG_SYNONYMS", "")

# ---------------- link graph (plan item 41, TB-58) ----------------
# File-to-file link graph between code files, built by the indexer during
# indexing (python imports and path-like strings in git repos) and stored as
# graph.json on the repos volume (rag/indexer/graph_store.py). A hit whose
# file is linked (directly or through one intermediate file) by another hit of
# the same repo gets GRAPH_BONUS added to its score (rag/graph.py::graph_bonus,
# applied after the RRF merge and before the reranker). ON by default: a
# missing graph.json means a zero bonus, so the behaviour is unchanged until
# the indexer produces the file. Only source=git hits participate; static
# syntax only (no LLM, no semantics), and graph errors never break the search.
GRAPH_ENABLED = os.environ.get("RAG_GRAPH_ENABLED", "1").strip().lower() not in ("0", "off", "false")
GRAPH_BONUS = float(os.environ.get("RAG_GRAPH_BONUS", "0.05"))

# ---------------- document surface (phase 3) ----------------
# Full-document extraction (POST /documents), the document inventory
# (POST /documents/list) and its related-documents companion
# (POST /documents/related). DOCUMENT_MAX_CHARS is the hard cap of
# one document answer: a request max_chars is clamped into [1, cap], and
# without a request value the cap itself is the effective limit (the same
# max(1, int(...)) pattern as the fetch widths above). The related limit is
# clamped into [1, DOCUMENT_RELATED_LIMIT_MAX]; the same constant caps the
# graph-edges section of the related answer. The list page size is clamped
# into [1, DOCUMENT_LIST_LIMIT_MAX] (the default page is 100; the cap bounds
# one answer, the inventory itself is paginated, not truncated).
DOCUMENT_MAX_CHARS = max(1, int(os.environ.get("RAG_DOCUMENT_MAX_CHARS", "200000")))
DOCUMENT_RELATED_LIMIT_MAX = 50
DOCUMENT_LIST_LIMIT_MAX = 1000

# Suspicious paths (substrings, case-insensitive) that are dropped from the results before
# Top-K. Corpus audit (eval/): 312 chunks (2.6%) are agent artifacts (.opencode/,
# */skills/*), not product knowledge; yet they regularly take the top places for
# unrelated queries. Cut on the request side, not by removing points: the collection
# stays untouched (only additive operations), the mode is enabled with one variable.
# Empty string = mode disabled.
JUNK_PATHS = [s.strip().lower() for s in os.environ.get("RAG_JUNK_PATHS", "").split(",") if s.strip()]

# ---------------- history indexing (TB-63) ----------------
# Opt-in indexing of git history (commits and branches) by the indexer:
# history points carry payload.is_history=true, branch and commit_ts. Off by
# default: with the flag unset the collection keeps the 0.6.0 shape and the
# search behaves exactly as before. The API only reports the flag in /status;
# the indexer owns the actual indexing.
HISTORY_ENABLED = os.environ.get("RAG_HISTORY_ENABLED", "").strip().lower() not in ("", "0", "false", "no")

# ---------------- agent memory / lessons learned (ADR-0004) ----------------
# Opt-in lessons store (POST /lessons* endpoints, rag/lessons.py core + the
# api service/router). OFF by default: with the flag unset the endpoints are
# not registered and nothing about the lessons surface exists. LESSONS_FILE is
# the versioned JSON store (a dedicated writable volume); LESSONS_COLLECTION
# is the dense collection mirroring the searchable lessons; LESSONS_SIM_THRESHOLD
# is the Jaccard term-overlap floor for the ``possible_duplicates`` hint. The
# CONTRADICTION pair thresholds drive the review links of the automatic-
# collection contract: a draft with a problem similar to a confirmed lesson
# (>= PROBLEM_SIM) but a differently-worded fix (< SOL_SIM) is linked for
# review; LIMIT caps the links per record.
LESSONS_ENABLED = os.environ.get("RAG_LESSONS_ENABLED", "").strip().lower() not in ("", "0", "false", "no")
LESSONS_FILE = os.environ.get("RAG_LESSONS_FILE", "/lessons/lessons.json")
LESSONS_COLLECTION = os.environ.get("RAG_LESSONS_COLLECTION", "lessons")
LESSONS_SIM_THRESHOLD = float(os.environ.get("RAG_LESSONS_SIM_THRESHOLD", "0.5"))
LESSONS_CONTRADICTION_PROBLEM_SIM = float(os.environ.get("RAG_LESSONS_CONTRADICTION_PROBLEM_SIM", "0.6"))
LESSONS_CONTRADICTION_SOL_SIM = float(os.environ.get("RAG_LESSONS_CONTRADICTION_SOL_SIM", "0.3"))
LESSONS_CONTRADICTION_LIMIT = int(os.environ.get("RAG_LESSONS_CONTRADICTION_LIMIT", "5"))

# ---------------- stage-2 reranker (TB-50) ----------------
# Optional cross-encoder pass over the top-N stage-1 candidates. OFF by default:
# the offline sweep on the 48-case golden set showed the best blend config
# (mmarco-int8, N=30, weight=3) at MRR 0.565 vs 0.522 baseline — inside the noise
# band — at +2.2 s per request. The stage is enabled by env and measured live
# before it stays on. Model: mmarco-mMiniLMv2-L12-H384-v1 ONNX int8 (Apache-2.0),
# weights are not in git (built into the image or mounted, see rag/api/services/rerank.py).
RERANK_MODE = os.environ.get("RAG_RERANK", "none").strip().lower()  # none|blend|ce
RERANK_N = max(0, int(os.environ.get("RAG_RERANK_N", "30")))
RERANK_WEIGHT = float(os.environ.get("RAG_RERANK_WEIGHT", "3.0"))
RERANK_MAXLEN = max(32, int(os.environ.get("RAG_RERANK_MAXLEN", "256")))

# ---------------- API keys ----------------


def r_ok(candidate: str) -> bool:
    """Key candidate: non-empty and not the example placeholder."""
    c = candidate.strip().lower()
    return bool(c) and "change-me" not in c and "changeme" not in c


API_KEYS = {k.strip() for k in os.environ.get("RAG_API_KEYS", "").split(",") if r_ok(k)}
RAG_API_KEY = os.environ.get("RAG_API_KEY", "").strip()
if r_ok(RAG_API_KEY):
    API_KEYS.add(RAG_API_KEY)
# A configured ACL file is a key source in its own right (TB-59/TB-64): with
# RAG_ACL_FILE set the service may start without any env key -- the store is
# built and validated fail-fast in rag.api.deps. The tenant-isolation gate
# (RAG_TENANT_ISOLATION) rejects env keys outright, so requiring one here
# would make isolation impossible to run.
ACL_FILE = os.environ.get("RAG_ACL_FILE", "")
if not API_KEYS and not ACL_FILE:
    raise RuntimeError(
        "not_configured: set RAG_API_KEYS, RAG_API_KEY, or RAG_ACL_FILE")

# Public-repository privacy: keys are not printed anywhere — not in responses,
# not in logs (Qdrant error texts are passed through to the response, they may contain URLs).
SECRET_ENV = tuple(
    s
    for s in (
        QDRANT_API_KEY,
        RAG_API_KEY,
        os.environ.get("RAG_API_KEYS", ""),
    )
    if s
)

# The API-key ACL store (named keys with kb/source/repo scopes, TB-59 phase 1)
# is built in rag.api.deps (ACL_STORE), not here: settings.py is the shared
# key contract imported by the web panel too, and the ACL file belongs to the
# api service alone (the web container does not mount the repos volume).