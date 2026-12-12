"""Lexical channel of hybrid search: deterministic BM25-sparse without ML code.

Why a separate collection (`code_lex`) instead of a sparse vector inside `code`:
Qdrant 1.16.0 does not allow adding a sparse vector to an already created collection.
Verified on staging (probes/fmt*-probe.sh, probe collections `probe_fmt`,
`probe_lex`):

- `PUT /collections/code/indexes` with `type: sparse` -> 400;
- `vectors.create` on an existing collection -> 400 `Wrong input: VectorsConfig`;
- `sparse_vectors` on an existing collection -> 409 `Collection already exists`;
- upsert of a point with an unknown vector name -> `Not existing vector name error`.

So the hybrid is additive: `code` (dense) is left untouched, the lexical channel lives
in its own collection with the same chunk ids. Rank fusion (RRF) is computed by the API:
native `fusion`/`prefetch` does not work on this build (prefetch without a top-level
query -> `Bad request: A query is needed to merge the prefetches`, and with a top-level
query scores do not change - verified with probes/fmt3-probe.sh).

Request format for a collection with a named sparse vector (verified on staging
probes/lex-probe.sh, Qdrant responses were printed in full):

    POST /collections/code_lex/points/search
      {"vector": {"name": "sparse", "vector": {"indices": [...], "values": [...]}},
       "limit": N, "filter": {...}, "with_payload": [...]}

Variants `{"vector": {...}, "using": "sparse"}` -> 400 `data did not match any
variant of untagged enum NamedVectorStruct`; `{"sparse": ...}`, `{"query": ...}`
in `/points/search` -> 400 `missing field vector`. In `/points/query` most forms
are accepted, BUT the modifier is not applied there: score = pure scalar product,
idf is lost. So the lexical channel goes to exactly `/points/search`.

Empirically confirmed on this build (probe_lex):
- `modifier: "idf"` really does multiply the term contribution: a rare term (1 point
  out of 4) gives 1.204 vs 0.105 for a frequent one at the same tf; term contributions
  add up (0.105 + 1.204 = 1.309);
- document length passes through the point values: a short point with value 1.571
  beats a long one with 1.080 (1.618 vs 1.112), i.e. doc-side BM25 works;
- payload filters (incl. `range` on `token_count`) work on sparse search;
- config is read as `config.params.sparse_vectors.<name>.modifier` (a sparse
  collection has the `sparse_vectors` key, not `vectors`).

The algorithm must match bit for bit between the indexer and the API: the BM25
vocabulary is built by term hash, so any divergence makes the lexical channel
garbage. There is a single copy of this module in the shared `rag` package and
both services import `rag.lexical` — divergence is impossible by construction
(before the package split the module was duplicated in `api/` and `indexer/`
and consistency was controlled by an md5 check).
"""
import hashlib
import os
import re

# Term ID = top 8 bytes of sha256(term) mod 2^31: stable across processes
# and runs (unlike Python's built-in hash(), which is salted).
TERM_ID_MOD = 2 ** 31

# 2+ chars: single letters and digits only dilute the vocabulary.
TOKEN_RE = re.compile(r"\w{2,}", re.UNICODE)

# BM25 parameters. k1/b are classic; REF_LEN is fixed, not computed over the corpus:
# chunks are bounded by the model window (<=139 tokens), median ~98, so a constant
# reference length removes the weights' dependence on the indexing moment.
K1 = 1.2
B = 0.75
REF_LEN = 96.0

# Name of the sparse vector in the code_lex collection.
LEX_VECTOR = "sparse"
# modifier=idf: Qdrant itself multiplies the term contribution by its idf from the
# collection statistics. Point values are the pure tf component of BM25, query values
# are ones. So idf does not need to be computed on the API (which means no scroll over
# the whole corpus on 0.4 CPU). On this build only `none` and `idf` are allowed
# (`ScoreF` -> 400 unknown variant, probes/lex-probe.sh).
LEX_MODIFIER = "idf"


def tokenize(text: str) -> list[str]:
    r"""Lowercased words (Cyrillic/Latin/digits via \w UNICODE)."""
    return [t.lower() for t in TOKEN_RE.findall(text)]


def terms(text: str) -> list[str]:
    """Unigrams plus bigrams of adjacent words.

    Bigrams keep collocations like `test_login` or "place an order": without them
    a two-word query falls apart into two frequent noise tokens and drags junk in.
    """
    toks = tokenize(text)
    out = list(toks)
    out += [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
    return out


def term_id(term: str) -> int:
    h = hashlib.sha256(term.encode("utf-8", errors="ignore")).digest()
    return int.from_bytes(h[:8], "big") % TERM_ID_MOD


def tf_map(text: str) -> dict[int, int]:
    """Text -> {term id: frequency}. Order does not matter, values >= 1."""
    counts: dict[int, int] = {}
    for t in terms(text):
        tid = term_id(t)
        counts[tid] = counts.get(tid, 0) + 1
    return counts


def doc_vector(text: str) -> dict:
    """BM25 tf component of the document in Qdrant sparse vector format.

    Value = tf*(k1+1)/(tf + k1*(1-b+b*dl/REF_LEN)). Document length enters through
    the point values, so lengthened chunks do not win the lexical channel just by
    volume (verified with probes/lex-probe.sh).
    """
    tf = tf_map(text)
    if not tf:
        return {}
    dl = sum(tf.values())
    norm = 1.0 - B + B * (dl / REF_LEN)
    pairs = sorted(tf.items())
    return {
        "indices": [tid for tid, _ in pairs],
        "values": [round(c * (K1 + 1.0) / (c + K1 * norm), 6) for _, c in pairs],
    }


def query_vector(text: str) -> dict:
    """Query -> sparse vector with unit weights.

    Unit weights, not the query tf: idf (the collection idf modifier) and document
    tf are already accounted for, and a repeated word in the query should not double
    its contribution to the score.
    """
    tf = tf_map(text)
    if not tf:
        return {}
    return {"indices": sorted(tf.keys()), "values": [1.0] * len(tf)}


def lex_collection_body() -> dict:
    """PUT /collections body for the lexical collection (sparse, modifier=idf)."""
    return {"sparse_vectors": {LEX_VECTOR: {"modifier": LEX_MODIFIER}}}


def lex_sparse(name: str, vec: dict) -> dict:
    """Named sparse vector in the form /points/search accepts.

    `{"vector": vec, "using": name}` is rejected by this build (NamedVectorStruct),
    and /points/query ignores modifier=idf - so only the named structure works.
    """
    return {"name": name, "vector": vec}


def lex_search_body(name: str, vec: dict, limit: int, flt: dict | None = None,
                    with_payload=True) -> dict:
    """Ready body for POST /collections/<lex>/points/search."""
    body = {"vector": lex_sparse(name, vec), "limit": limit}
    if flt:
        body["filter"] = flt
    if with_payload:
        body["with_payload"] = True
    return body


def lex_sparse_params(info: dict) -> dict:
    """From GET /collections/<name> -> sparse vectors config ({} if there are none).

    Qdrant puts the config of a sparse collection in `config.params.sparse_vectors`,
    not in `vectors` (verified with probes/lex-probe.sh).
    """
    params = ((info.get("result") or info).get("config", {})
              .get("params", {})) or {}
    return params.get("sparse_vectors") or {}


def rrf_scores(dense_ids: list[str], lex_ids: list[str], k: int | tuple[int, int] = 60,
               weights: tuple[float, float] = (1.0, 1.0)) -> dict:
    """Reciprocal Rank Fusion: {id: sum w/(k+rank) over the channels}.

    Rank (place in the results), not score: dense cosine and BM25 use different
    scales and cannot be summed, but ranks are comparable. k damps the top-rank gap.

    weights = (dense, lex). Without a weight the lexical channel floods dense: its
    rank-1 hit (1/61 = 0.0164) beats a dense rank-4 (1/64 = 0.0156), and the pure
    dense top is pushed out of the results - measured on the golden set (regress
    G-01, G-06, G-24 at mrr 0.272 -> 0.223). A weight <1 makes lex a complement:
    it boosts documents dense also saw and stays below the dense tail for purely
    lexical finds.

    k also accepts a pair (k_dense, k_lex): the channels look different near the top
    rank, and a small constant for dense (20 instead of 60) lifts the dense top above
    the lexical vote. Golden set measurement at wlex=2.0: mrr@5 0.382 -> 0.408
    purely due to k_dense=20 at k_lex=60.
    """
    ks = (k, k) if isinstance(k, int) else (k[0], k[1])
    out: dict[str, float] = {}
    for ids, w, kk in zip((dense_ids, lex_ids), weights, ks):
        if not w:
            continue
        for rank, pid in enumerate(ids, start=1):
            out[pid] = out.get(pid, 0.0) + w / (kk + rank)
    return out


# ---------------------------------------------------------------------------
# Bonus for a match between the document path/title and the query (step after RRF).
#
# Why a separate step: BM25 is built over the chunk text, the file path is not
# indexed in code_lex. When the query names a module ("password", "order",
# "login"), files of that module are more relevant than foreign text with a similar
# phrase, and dense does not see it: 17 of 21 golden set misses have the expected
# file in the sample, but at dense rank 9..68, while a foreign file sits in top-5.
#
# The formula is a multiplier on score, not an addition: an addition is compared
# with the RRF score, which itself falls as 1/rank, and in the sample tails any
# constant becomes all-powerful. The multiplier is capped: pb=2.0 without a cap
# gave +12 cases, but also -5 regressions - a path match overrode honest dense
# hits at rank 1..5. With cap=1.0 and a threshold of 2 matches the gain is kept,
# no regressions (mrr@5 0.246 -> 0.408, hit@5 0.417 -> 0.583).
# ---------------------------------------------------------------------------

# A term shorter than 3 chars is noise: api, db, ru are in almost every path.
PATH_TERM_MIN_LEN = 3

# Take no more than N terms from the title: youtrack/kiwi title is a long text,
# its tail inflates the intersection with the query.
PATH_TITLE_TERMS = 12

# `\w` does not split on underscore: the path `qa/rate_limit.py` gives one term
# `rate_limit`, and the query "rate limit login attempts" does not hit it (case
# G-03). Mode 1 (default) additionally splits snake_case and camelCase;
# mode 0 keeps the previous behavior.
PATH_TOKEN_MODE = int(os.environ.get("RAG_PATH_TOKENS", "1"))

# File extensions are not a module signal: py/ts/md are in every second file,
# and matching on them only hurts the ranking.
PATH_EXT_STOP = {
    "py", "pyc", "pyo", "pyw", "tsx", "jsx", "mjs", "cjs", "json", "md",
    "yml", "yaml", "toml", "sql", "sh", "ps1", "html", "css", "scss",
    "txt", "lock", "lockb", "cfg", "ini", "xml", "csv", "png", "jpg",
    "jpeg", "svg",
}
PATH_EXT_STOP_ON = os.environ.get("RAG_PATH_EXT_STOP", "1") != "0"

PATH_SEP_RE = re.compile(r"[^0-9A-Za-z\u0400-\u04FF]+")
# camelCase boundaries: loginRateLimit -> login, Rate, Limit (HTTPResponse -> HTTP, Response).
CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def tokenize_path(text: str) -> list[str]:
    """Path terms: whole fragments plus `_` and camelCase splitting."""
    if not PATH_TOKEN_MODE:
        return tokenize(text or "")
    out: list[str] = []
    for raw in PATH_SEP_RE.split(text or ""):
        if not raw:
            continue
        out.append(raw)
        out.extend(p for p in CAMEL_RE.split(raw) if p)
        out.extend(p for p in raw.split("_") if p)
    return [t.lower() for t in out]


def path_terms(path: str, title: str = "", use_title: bool = True) -> set:
    """Path terms (plus title) used to judge membership in a module.

    Title participates because for youtrack/kiwi the path is only an identifier
    (TB-11), and the task meaning lives in the title. Measured: with title the
    average mrr@5 over the configuration grid is 0.283 -> 0.352.
    """
    toks = tokenize_path(path or "")
    if use_title:
        toks += tokenize(title or "")[:PATH_TITLE_TERMS]
    return {t for t in toks
            if len(t) >= PATH_TERM_MIN_LEN
            and not (PATH_EXT_STOP_ON and t in PATH_EXT_STOP)}


def path_bonus(score: float, query_terms: set, path: str, title: str = "",
               weight: float = 1.0, cap: float = 1.0, min_terms: int = 2,
               use_title: bool = True) -> tuple[float, float]:
    """Relevance multiplier for path matches with the query -> (score, boost).

    The min_terms threshold cuts single matches: one short word like "test" is
    in dozens of files and only hurts the ranking (measured: min_terms=2 vs 1
    lifts the average mrr@5 from 0.303 to 0.330).
    """
    if weight <= 0 or not query_terms:
        return score, 1.0
    inter = len(query_terms & path_terms(path, title, use_title))
    if inter < max(1, min_terms):
        return score, 1.0
    inc = weight * inter
    if cap:
        inc = min(inc, cap)
    boost = 1.0 + inc
    return score * boost, boost


# ---------------------------------------------------------------------------
# Exact identifier boost (TB-68): a query naming an exact identifier ("TB-61",
# "RAG-123") must rank the hit that carries that identifier above the dense
# neighbours.
#
# Why RRF alone cannot do it: the exact match lives only in the lexical
# channel (rank 1 -> w/(k+1) = 2.0/61 = 0.033), while a single dense rank-1
# hit already collects 1/(20+1) = 0.048 -- and a dense top hit that also has
# a weak lexical vote outranks the document the query literally names.
# Measured on the youtrack source: query "TB-61" returned the epic siblings
# (TB-64, TB-65, ...) instead of TB-61, which was at lexical rank 1.
#
# The path bonus cannot help either: the identifier fragments ("tb", "61")
# are below PATH_TERM_MIN_LEN and the hyphenated form is not a term of either
# tokenizer. So the identifier match is its own stage: a multiplier on the
# RRF score for hits whose path/title carry a query identifier as a whole
# token (same shape as path_bonus: weight 0 = off, the response ``boost``
# field reports the multiplier).
# ---------------------------------------------------------------------------

# Identifier-shaped tokens: a letters/digits prefix, a hyphen, digits
# ("TB-61", "x86-64", "RAG-1234"). The `\b` anchors keep the match inside one
# token: "TB-612" yields "TB-612", not "TB-61".
ID_TOKEN_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9]{0,9}-\d{1,8}\b")


def query_identifiers(query: str) -> list[str]:
    """The identifier tokens of the query, lowercased, unique, order kept."""
    return list(dict.fromkeys(m.group(0).lower() for m in ID_TOKEN_RE.finditer(query)))


def _id_in_text(identifier: str, text: str) -> bool:
    """True when the identifier occurs in the text as a whole token.

    Alphanumerics and hyphens on both sides block partial matches: "tb-61" is
    not found in "RTB-61", "TB-612" or "TB-61-2"; case-insensitive.
    """
    if not text:
        return False
    pattern = (r"(?<![A-Za-z0-9-])" + re.escape(identifier)
               + r"(?![A-Za-z0-9-])")
    return re.search(pattern, text, re.IGNORECASE) is not None


def exact_id_boost(score: float, identifiers: list[str], path: str,
                   title: str = "", weight: float = 0.0,
                   cap: float = 0.0) -> tuple[float, float]:
    """Multiplier for hits whose path/title carries a query identifier.

    Returns ``(score, boost)``. Weight 0 (or no identifiers) = the stage is a
    no-op. Each DISTINCT identifier found in the hit (path or title) adds
    ``weight`` to the increment; ``cap`` limits it (0 = no cap). Identifier
    matches are rare by construction -- a hit carries at most the few
    identifiers the query names -- so a default weight of 2.0 triples an exact
    hit: enough to out-rank any dense-only top hit, while queries that name no
    identifier keep the historical order untouched.
    """
    if weight <= 0 or not identifiers:
        return score, 1.0
    found = sum(1 for ident in identifiers
                if _id_in_text(ident, path) or _id_in_text(ident, title))
    if not found:
        return score, 1.0
    inc = weight * found
    if cap:
        inc = min(inc, cap)
    boost = 1.0 + inc
    return score * boost, boost

