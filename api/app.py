"""TAMIR RAG API: retrieval-only search over the index (no generation).

Hybrid (stage 6): a dense channel (cosine over MiniLM in the `code` collection) plus
a lexical channel (BM25-sparse in the `code_lex` collection), merged — RRF on
this side. The sparse formats and the deterministic BM25 dictionary live in the
`hybrid.py` module — the same copy as in the indexer (md5 matches), otherwise the
ids of the query terms will not match the ids in the index and the lexical
channel becomes garbage.

The topology is additive: `code` is not touched; if `code_lex` is missing or its
config differs from the expected one, the lexical channel is simply disabled and
dense works.

Contract (live staging): GET /health without a key; POST /status, POST /search with
the `x-api-key` header. Context budget <= 2048 real BPE tokens
(tiktoken o200k_base), Top-K defaults to 3. Embeddings on CPU, the image gets
0.4 cores.
"""
import json
import math
import os
import urllib.error
import urllib.request

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel

import hybrid
import rerank as rerank_mod

QDRANT_URL = os.environ.get("QDRANT_URL", "http://qdrant:6333")
QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY", "")
COLLECTION = os.environ.get("RAG_COLLECTION", "code")
LEX_COLLECTION = os.environ.get("RAG_LEX_COLLECTION", "code_lex")
LEX_LIMIT = int(os.environ.get("RAG_LEX_LIMIT", "30"))
RRF_K = int(os.environ.get("RAG_RRF_K", "60"))
# The rank constant is computed per channel (hybrid.rrf_scores takes a pair).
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

# Bonus for the file path/title matching the query (hybrid.path_bonus).
# The path is not indexed in BM25, and dense does not distinguish "the same module" from a
# foreign file with a similar phrase: 17 of 21 golden-set misses — the expected file is in
# the selection, but at place 9..68. The multiplier is capped, otherwise it would override
# a fair dense hit at rank 1..5 (pb=2.0 without a cap: +12 cases and −5
# regressions; pb=1.0 cap=1.0 threshold 2: +13 cases, no regressions).
# 0 = mode disabled, behavior unchanged.
PATH_BONUS = float(os.environ.get("RAG_PATH_BONUS", "0"))
PATH_BONUS_CAP = float(os.environ.get("RAG_PATH_BONUS_CAP", "1.0"))
PATH_BONUS_MIN_TERMS = max(1, int(os.environ.get("RAG_PATH_BONUS_MIN_TERMS", "2")))
PATH_BONUS_TITLE = os.environ.get("RAG_PATH_BONUS_TITLE", "1").strip().lower() not in ("0", "off", "false")
RAG_REPOS = [r.strip() for r in os.environ.get("RAG_REPOS", "").split(",") if r.strip()]

# Contract: embeddings on CPU, the whole RAG <= 2.2 CPU; api gets 0.4 cores.
os.environ.setdefault("OMP_NUM_THREADS", "1")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

# The context budget is computed by a real BPE tokenizer (the same o200k_base as
# token_count in the chunk payloads). The tokenizer only cuts text — there is no generation.
TOKENIZER_NAME = os.environ.get("RAG_TOKENIZER", "o200k_base")
MAX_CONTEXT_TOKENS = int(os.environ.get("RAG_MAX_CONTEXT_TOKENS", "2048"))

# Width of the dense selection from Qdrant before the "one chunk per document" dedup.
# 3 (the historical top_k*3) gave fewer documents in Top-K than requested: after
# dedup there were only 2-3 records at top_k=5. The default 8 was tuned on the golden set.
SEARCH_FETCH_MULT = max(1, int(os.environ.get("RAG_SEARCH_FETCH_MULT", "8")))
SEARCH_FETCH_MIN = max(8, int(os.environ.get("RAG_SEARCH_FETCH_MIN", "64")))

# Suspicious paths (substrings, case-insensitive) that are dropped from the results before
# Top-K. Corpus audit (eval/): 312 chunks (2.6%) are agent artifacts (.opencode/,
# */skills/*), not product knowledge; yet they regularly take the top places for
# unrelated queries. Cut on the request side, not by removing points: the collection
# stays untouched (only additive operations), the mode is enabled with one variable.
# Empty string = mode disabled.
JUNK_PATHS = [s.strip().lower() for s in os.environ.get("RAG_JUNK_PATHS", "").split(",") if s.strip()]

# --- Stage-2 reranker (TB-50) -------------------------------------------------
# Optional cross-encoder pass over the top-N stage-1 candidates. OFF by default:
# the offline sweep on the 48-case golden set showed the best blend config
# (mmarco-int8, N=30, weight=3) at MRR 0.565 vs 0.522 baseline — inside the noise
# band — at +2.2 s per request. The stage is enabled by env and measured live
# before it stays on. Model: mmarco-mMiniLMv2-L12-H384-v1 ONNX int8 (Apache-2.0),
# weights are not in git (built into the image or mounted, see api/rerank.py).
RERANK_MODE = os.environ.get("RAG_RERANK", "none").strip().lower()  # none|blend|ce
RERANK_N = max(0, int(os.environ.get("RAG_RERANK_N", "30")))
RERANK_WEIGHT = float(os.environ.get("RAG_RERANK_WEIGHT", "3.0"))
RERANK_MAXLEN = max(32, int(os.environ.get("RAG_RERANK_MAXLEN", "256")))
_rerank_model: rerank_mod.CrossEncoder | None = None


def get_reranker() -> rerank_mod.CrossEncoder:
    """Lazily created cross-encoder session (one per process)."""
    global _rerank_model
    if _rerank_model is None:
        _rerank_model = rerank_mod.CrossEncoder(max_length=RERANK_MAXLEN)
    return _rerank_model


def r_ok(candidate: str) -> bool:
    """Key candidate: non-empty and not the example placeholder."""
    c = candidate.strip().lower()
    return bool(c) and "change-me" not in c and "changeme" not in c


API_KEYS = {k.strip() for k in os.environ.get("RAG_API_KEYS", "").split(",") if r_ok(k)}
RAG_API_KEY = os.environ.get("RAG_API_KEY", "").strip()
if r_ok(RAG_API_KEY):
    API_KEYS.add(RAG_API_KEY)
if not API_KEYS:
    raise RuntimeError("not_configured: set RAG_API_KEYS or RAG_API_KEY")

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


def redact(text) -> str:
    out = str(text)
    for secret in SECRET_ENV:
        if len(secret) >= 4:
            out = out.replace(secret, "***")
    return out


app = FastAPI(title="TAMIR RAG API", version="0.3.2")

_model = None
_enc = None


def get_model():
    global _model
    if _model is None:
        from fastembed import TextEmbedding

        _model = TextEmbedding(model_name=EMBED_MODEL)
    return _model


def get_encoding():
    global _enc
    if _enc is None:
        import tiktoken

        _enc = tiktoken.get_encoding(TOKENIZER_NAME)
    return _enc


def qdrant(path: str, method: str = "GET", body: dict | None = None) -> dict:
    req = urllib.request.Request(
        f"{QDRANT_URL}{path}",
        data=json.dumps(body).encode() if body is not None else None,
        method=method,
        headers={"Content-Type": "application/json", "api-key": QDRANT_API_KEY},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read())


def qdrant_error(e: urllib.error.HTTPError) -> str:
    return redact(f"qdrant {e.code}: {e.read().decode(errors='replace')[:400]}")


# ---------------- lexical channel ----------------
#
# The BM25 dictionary (unigrams+bigrams, term_id = sha256 % 2^31) — in hybrid.py.
# The point values are the tf component of BM25 with a fixed REF_LEN, the query
# values are ones, idf is applied by Qdrant itself via modifier:"idf". Verified
# on build 1.16.0 (probes/lex-probe.sh): a rare term 1.204 vs 0.105 for a
# frequent one at equal tf; document length works through the point values.
#
# The query goes strictly to /points/search with a named vector: /points/query on
# this build does not apply the modifier (idf disappears), and `{"vector":..., "using":
# ...}` is rejected (NamedVectorStruct) — see the hybrid.py docstring.

_lex_ok: bool | None = None


def lex_available() -> bool:
    """The collection exists AND its sparse-vector config matches ours.

    A config match is mandatory: without modifier:"idf" the BM25 scores are silently
    distorted, and they cannot be compared with dense ranks. The cache is reset on
    a request error, so the channel can come back after the collection is recreated.
    """
    global _lex_ok
    if not LEX_ENABLED:
        return False
    if _lex_ok is None:
        try:
            info = qdrant(f"/collections/{LEX_COLLECTION}")
            cfg = hybrid.lex_sparse_params(info)
            want = hybrid.lex_collection_body()["sparse_vectors"][hybrid.LEX_VECTOR]
            got = cfg.get(hybrid.LEX_VECTOR) or {}
            _lex_ok = got.get("modifier", "none") == want["modifier"]
        except Exception:
            _lex_ok = False
    return _lex_ok


def lex_points_count() -> int | None:
    try:
        return qdrant(f"/collections/{LEX_COLLECTION}/points/count", "POST",
                      {"exact": True}).get("result", {}).get("count")
    except Exception:
        return None


def lexical_hits(query: str, flt: dict | None, limit: int) -> list[dict]:
    """`code_lex` points, ranked by BM25 (idf is applied by Qdrant)."""
    vec = hybrid.query_vector(query)
    if not vec.get("indices"):
        return []
    body = hybrid.lex_search_body(hybrid.LEX_VECTOR, vec, max(limit, 1), flt)
    try:
        res = qdrant(f"/collections/{LEX_COLLECTION}/points/search", "POST", body)
    except urllib.error.HTTPError:
        _lex_ok = False  # format/config diverged — switch to dense
        return []
    out = []
    for h in res.get("result", []):
        p = h.get("payload") or {}
        out.append({"id": str(h.get("id")), "lex_score": h.get("score", 0.0), "payload": p})
    return out


class SearchRequest(BaseModel):
    query: str
    top_k: int = 3
    max_tokens: int | None = None
    filters: dict | None = None
    hybrid: bool | None = None  # None = default mode (RAG_LEX_DEFAULT)


def _qdrant_filter(req: SearchRequest) -> dict | None:
    """Index constraint: only allowed repositories + user filters."""
    must: list[dict] = []
    flt = req.filters or {}
    if RAG_REPOS and not flt.get("repo"):
        # The repository allow-list applies only to git points: for external
        # connectors payload.repo = host (youtrack.example.com), and a bare
        # `repo any RAG_REPOS` would silently drop all YouTrack/Kiwi points
        # from the results (measurement: filter source=youtrack -> 0 hits).
        must.append({"should": [
            {"key": "repo", "match": {"any": RAG_REPOS}},
            {"must_not": {"key": "source", "match": {"value": "git"}}},
        ]})
    if flt.get("repo"):
        must.append({"key": "repo", "match": {"any": [flt["repo"]] if isinstance(flt["repo"], str) else flt["repo"]}})
    if flt.get("path_prefix"):
        # the path in the payload is a plain keyword, so a prefix = match(text), not a not-keyword substring
        must.append({"key": "path", "match": {"text": flt["path_prefix"]}})
    if flt.get("source"):
        must.append({"key": "source", "match": {"any": [flt["source"]] if isinstance(flt["source"], str) else flt["source"]}})
    if flt.get("kind"):
        must.append({"key": "kind", "match": {"any": [flt["kind"]] if isinstance(flt["kind"], str) else flt["kind"]}})
    if flt.get("max_tokens") is not None:
        # the `token_count` payload index (integer) — chunks within the model window
        must.append({"key": "token_count", "range": {"lte": int(flt["max_tokens"])}})
    return {"must": must} if must else None


@app.get("/health")
def health():
    try:
        qdrant("/collections/" + COLLECTION)
        return {"status": "ok", "qdrant": "ok", "lexical": lex_available()}
    except Exception as e:
        raise HTTPException(status_code=503, detail=redact(f"qdrant: {e}"))


@app.post("/status")
def status(request: Request):
    check_key(request)
    try:
        info = qdrant(f"/collections/{COLLECTION}")["result"]
        out = {
            "collection": COLLECTION,
            "points": info.get("points_count"),
            "indexed": info.get("indexed"),
            "embed_model": EMBED_MODEL,
            "embed_dim": int(os.environ.get("EMBED_DIM", "384")),
            "max_context_tokens": MAX_CONTEXT_TOKENS,
        }
    except urllib.error.HTTPError as e:
        raise HTTPException(status_code=502, detail=qdrant_error(e))
    try:
        # Qdrant >= 1.12: POST /collections/{name}/facet with the "key" field
        # (the /facets + facet_name variants in 1.16.0 give 404).
        facets = qdrant(f"/collections/{COLLECTION}/facet", "POST",
                        {"key": "repo", "exact": True, "limit": 20})
        out["by_repo"] = {f["value"]: f["count"]
                          for f in facets.get("result", {}).get("hits", [])}
        facets = qdrant(f"/collections/{COLLECTION}/facet", "POST",
                        {"key": "source", "exact": True, "limit": 20})
        out["by_source"] = {f["value"]: f["count"]
                            for f in facets.get("result", {}).get("hits", [])}
    except Exception:
        out["by_repo"] = None  # facets are not critical: status must not fail because of them
    lex = {"collection": LEX_COLLECTION, "enabled": lex_available(),
           "points": lex_points_count(), "rrf_k": RRF_K, "lex_weight": LEX_WEIGHT,
           "lex_limit": LEX_LIMIT, "lex_default": LEX_DEFAULT,
           "modifier": hybrid.LEX_MODIFIER}
    out["lexical"] = lex
    out["search"] = {
        "fetch_mult": SEARCH_FETCH_MULT,
        "fetch_min": SEARCH_FETCH_MIN,
        "dedupe": "document",  # one chunk per (repo, path) in Top-K
        "junk_paths": JUNK_PATHS,  # empty = the junk-path filter is disabled
        "rrf_k_dense": RRF_K_DENSE,
        "rrf_k_lex": RRF_K_LEX,
        "path_bonus": PATH_BONUS,
        "path_bonus_cap": PATH_BONUS_CAP,
        "path_bonus_min_terms": PATH_BONUS_MIN_TERMS,
        "path_bonus_title": PATH_BONUS_TITLE,
        # path term parsing: 1 = snake_case/camelCase are split, 0 = whole
        "path_tokens": hybrid.PATH_TOKEN_MODE,
        "path_ext_stop": int(hybrid.PATH_EXT_STOP_ON),
        # stage-2 reranker (TB-50): mode none|blend|ce, top-N width, blend weight
        "rerank_mode": RERANK_MODE,
        "rerank_n": RERANK_N,
        "rerank_weight": RERANK_WEIGHT,
    }
    return out


def check_key(request: Request):
    key = request.headers.get("x-api-key", "")
    if key not in API_KEYS:
        raise HTTPException(status_code=401, detail="invalid or missing x-api-key")


def _hit(pid: str, payload: dict) -> dict:
    p = payload or {}
    return {
        "id": pid,
        "score": 0.0,
        "text": p.get("text", ""),
        "path": p.get("path", ""),
        "repo": p.get("repo", ""),
        "source": p.get("source", ""),
        "kind": p.get("kind", ""),
        "commit": p.get("commit", ""),
        "url": p.get("url", ""),
        "title": p.get("title", ""),
        "chunk": p.get("chunk", 0),
        "token_count": p.get("token_count", 0),
        "dense_rank": None,
        "lex_rank": None,
        "lex_score": None,
        "rrf": 0.0,
        "boost": 1.0,
    }


def _doc_key(item: dict) -> str:
    """One chunk per document in Top-K: document = (repo, path) or the chunk id."""
    if item["repo"] and item["path"]:
        return f"{item['repo']}|{item['path']}"
    return item["id"]


def _dedupe(items: list[dict], limit: int) -> list[dict]:
    out: list[dict] = []
    seen: set[str] = set()
    for it in items:
        key = _doc_key(it)
        if key in seen:
            continue
        seen.add(key)
        out.append(it)
        if len(out) >= limit:
            break
    return out


def hydrate_texts(items: dict[str, dict]) -> int:
    """Backfills text for points that came only from the lexical channel.

    There is no text in `code_lex` (only sparse vectors), so lexical finds got
    into Top-K with empty fragments: on the golden set 14 of 29 results came
    without text, and the token budget did not count them. One batched
    `points/get` is cheaper than duplicating texts in the lex collection, and it
    keeps the invariant that `code_lex` is a subset of `code` by id.

    Returns the number of filled points.
    """
    need = [pid for pid, it in items.items() if not it["text"]]
    if not need:
        return 0
    body = {"ids": need[:256],
            "with_payload": ["text", "path", "repo", "source", "kind", "commit",
                             "url", "title", "chunk", "token_count"]}
    try:
        res = qdrant(f"/collections/{COLLECTION}/points", "POST", body)
    except urllib.error.HTTPError:
        return 0  # texts are not critical: an empty fragment is better than a search error
    filled = 0
    for p in res.get("result", []):
        it = items.get(str(p.get("id")))
        payload = p.get("payload") or {}
        text = payload.get("text") or ""
        if it is None or not text:
            continue
        it["text"] = text
        for f in ("path", "repo", "source", "kind", "commit", "url", "title"):
            if not it.get(f):
                it[f] = payload.get(f) or ""
        it["chunk"] = payload.get("chunk", it["chunk"])
        it["token_count"] = payload.get("token_count", it["token_count"])
        it["hydrated"] = True
        filled += 1
    return filled


@app.post("/search")
def search(request: Request, req: SearchRequest):
    check_key(request)
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="query is empty")
    top_k = max(1, min(req.top_k, 20))
    budget = min(req.max_tokens or MAX_CONTEXT_TOKENS, MAX_CONTEXT_TOKENS)
    flt = _qdrant_filter(req)

    # 1) dense channel: cosine over MiniLM (model window 128 tokens, see probes/)
    vector = list(get_model().embed([req.query]))[0]
    # The selection is taken with a margin: below Top-K it collapses into "one chunk
    # per document" (dedup by repo+path), and a narrow selection after dedup gives
    # fewer documents than Top-K. Golden-set measurement: 3x -> 8x raises
    # MRR, details in eval/. The width is tunable without rebuilding the image.
    fetch = min(max(top_k * SEARCH_FETCH_MULT, SEARCH_FETCH_MIN), 256)
    body: dict = {"vector": [float(x) for x in vector], "limit": fetch, "with_payload": True}
    if flt:
        body["filter"] = flt
    try:
        res = qdrant(f"/collections/{COLLECTION}/points/search", "POST", body)
    except urllib.error.HTTPError as e:
        raise HTTPException(status_code=502, detail=qdrant_error(e))
    dense_ids: list[str] = []
    by_id: dict[str, dict] = {}
    for rank, h in enumerate(res.get("result", []), start=1):
        pid = str(h.get("id"))
        item = _hit(pid, h.get("payload"))
        item["score"] = h.get("score", 0.0)
        item["dense_rank"] = rank
        dense_ids.append(pid)
        by_id[pid] = item

    # 2) lexical channel: BM25 over `code_lex`, same filters, same chunk ids
    want_hybrid = req.hybrid if req.hybrid is not None else LEX_DEFAULT
    hybrid_on = want_hybrid and lex_available()
    lex_ids: list[str] = []
    if hybrid_on:
        for rank, h in enumerate(lexical_hits(req.query, flt, LEX_LIMIT), start=1):
            pid = h["id"]
            item = by_id.setdefault(pid, _hit(pid, h["payload"]))
            item["lex_rank"] = rank
            item["lex_score"] = round(h["lex_score"], 6)
            lex_ids.append(pid)

    # 3) RRF merge: the channels' score scales are incomparable (cosine 0..1 vs
    # BM25), so we sum the ranks: rrf = sum w/(k_channel + rank).
    rrf = hybrid.rrf_scores(dense_ids, lex_ids, (RRF_K_DENSE, RRF_K_LEX),
                            (1.0, LEX_WEIGHT))
    for pid, item in by_id.items():
        item["rrf"] = rrf.get(pid, 0.0)

    # 3b) module-membership bonus: the intersection of the query terms with the file
    # path (and title) as a cap-limited multiplier of the RRF score. The path is
    # not indexed in BM25, dense does not tell "own file" from a foreign one. Disabled
    # at RAG_PATH_BONUS=0 (default). Works in dense-only mode too.
    if PATH_BONUS > 0:
        qterms = set(hybrid.tokenize(req.query))
        for item in by_id.values():
            item["rrf"], item["boost"] = hybrid.path_bonus(
                item["rrf"], qterms, item["path"], item["title"],
                weight=PATH_BONUS, cap=PATH_BONUS_CAP,
                min_terms=PATH_BONUS_MIN_TERMS, use_title=PATH_BONUS_TITLE)
    merged = sorted(by_id.values(), key=lambda x: -x["rrf"])
    hybrid_used = bool(lex_ids)

    # 3c) texts of the lexical finds: there is no text in `code_lex`, so before the
    # token budget we pull them with one batched points/get from `code`. Otherwise
    # empty fragments sit in Top-K, which the budget does not even count.
    hydrated = hydrate_texts(by_id)

    # 3d) stage-2 reranker (TB-50): re-order the top-N candidates by a multilingual
    # cross-encoder. OFF by default (RAG_RERANK=none); blend mode multiplies the RRF
    # score by the CE probability. Soft degradation: a model failure keeps the
    # stage-1 order and is reported in the response, never breaks the search.
    rerank_stats = {"mode": RERANK_MODE, "n": 0, "scored": 0, "error": None}
    if RERANK_MODE != "none" and RERANK_N > 0:
        merged, rerank_stats = rerank_mod.rerank(
            req.query, merged, RERANK_N, RERANK_MODE, RERANK_WEIGHT,
            model=get_reranker())

    # 4) context budget in real BPE tokens (not characters)
    if JUNK_PATHS:
        before = len(merged)
        merged = [x for x in merged
                  if not any(j in (x["path"] or "").lower() for j in JUNK_PATHS)]
        junk_dropped = before - len(merged)
    else:
        junk_dropped = 0
    enc = get_encoding()
    used = 0
    out: list[dict] = []
    for h in _dedupe(merged, top_k * 3):
        tokens = len(enc.encode_ordinary(h["text"]))
        if out and used + tokens > budget:
            continue
        if not out and tokens > budget:
            # the most relevant chunk does not fit whole — we take the prefix up to the budget
            ids = enc.encode_ordinary(h["text"])[:budget]
            h = {**h, "text": enc.decode(ids), "truncated": True}
            tokens = len(ids)
        used += tokens
        h["token_count"] = tokens
        out.append(h)
        if len(out) >= top_k:
            break

    return {
        "query": req.query,
        "results": [
            {
                "rank": i + 1,
                "id": h["id"],
                "score": round(h["score"], 6),
                "rrf": round(h["rrf"], 6),
                **({"boost": round(h["boost"], 3)} if h["boost"] != 1.0 else {}),
                "dense_rank": h["dense_rank"],
                "lex_rank": h["lex_rank"],
                "lex_score": h["lex_score"],
                "path": h["path"],
                "repo": h["repo"],
                "chunk": h["chunk"],
                "source": h["source"],
                "kind": h["kind"],
                "title": h["title"],
                "text": h["text"],
                "commit": h["commit"],
                "url": h["url"],
                "tokens": h["token_count"],
                **({"truncated": True} if h.get("truncated") else {}),
                **({"rerank": h["rerank_score"]} if h.get("rerank_score") is not None else {}),
            }
            for i, h in enumerate(out)
        ],
        "tokens": used,
        "budget": budget,
        "hybrid": hybrid_used,
        "dense_hits": len(dense_ids),
        "lexical_hits": len(lex_ids),
        "merged": len(merged),
        "junk_dropped": junk_dropped,
        "hydrated": hydrated,
        "rerank": rerank_stats,
    }
