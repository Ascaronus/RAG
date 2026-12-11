"""gs_diag.py - miss diagnostics with an exact reproduction of the /search pipeline.

Why: the "hit/miss" metric from the black-box harness does not explain the CAUSE of a miss.
This harness builds the dense and lex pools once, then reproduces the ranking
in memory and breaks down each case into classes: the document is needed in the results / below
`top_k`, but within the dedup window / pushed out of the dedup window / not in the pool at all. Separately,
the metric ceiling at the current window and the share of chunks discarded by the budget are computed.

Three bugs that were underestimating the metrics in an earlier version of the offline model:
  1. The pool key = "<collection>/<id>". The chunk id in `code` and `code_lex` is the same,
     so one document was not merged into one record and RRF saw only one
     channel instead of two.
  2. The API's final step was not reproduced: the live /search cuts the results NOT by budget, but by
     `_dedupe(merged, top_k*3)` (one chunk per document = repo|path). Candidates
     after dedup are no more than 3k, and if a document did not make it into those 3k - it is lost.
  3. Ranks in rrf_scores are computed by position in the id list, not by the stored
     rank; here ordered dense/lex lists are kept.

Separately: the divergence of offline metrics from live metrics was explained not by the model, but by
a stale copy of the golden set in the working directory. The set is defined by the
`GS_SET` variable; there is no reference hash in the repository (the set is rebuilt
per staging), so its md5 is printed in the report header for provenance - a fresh
hash makes a stale copy of the set easy to spot.

The steps mirror rag/api/services/search.py: dense pool -> lex pool -> by_id (dense order, then
lex-only) -> rrf_scores(id lists, (k_dense,k_lex), (1.0, w_lex)) -> path_bonus
(multiplier) -> sort(-rrf) -> backfilling texts of lex-only hits -> dedupe(top_k*3)
-> token budget (payload.token_count, computed by the same o200k_base).

Environment variables: GS_SET (path to the set), HYBRID=0 (pure dense), PT/ES
(path token modes), DIAG_TOPK, DIAG_BUDGET, TUNE_CACHE (pool cache), DIAG_OUT.
"""
import hashlib
import json
import os
import sys

sys.path.insert(0, "/app")
from rag import lexical as hybrid  # noqa: E402  (single shared copy; alias keeps the harness below unchanged)

CACHE = os.environ.get("TUNE_CACHE", "/tmp/gs_pool4.json")
SET_PATH = os.environ.get("GS_SET", "/tmp/golden-set.json")
OUT = os.environ.get("DIAG_OUT", "/tmp/gsdiag4.txt")
TOPK = int(os.environ.get("DIAG_TOPK", "5"))
BUDGET = int(os.environ.get("DIAG_BUDGET", "6000"))
MULT = int(os.environ.get("FETCH_MULT", os.environ.get("RAG_SEARCH_FETCH_MULT", "8")))
FMIN = int(os.environ.get("FETCH_MIN", os.environ.get("RAG_SEARCH_FETCH_MIN", "64")))
DEPTH = int(os.environ.get("TUNE_DEPTH", "0")) or min(max(TOPK * MULT, FMIN), 256)
# Ranking defaults below mirror rag/api/settings.py (the API contract); a run
# with no env set reproduces the API default configuration, not the staging
# one (.env.example uses RAG_LEX_WEIGHT=2.0, RAG_LEX_LIMIT=128, RAG_PATH_BONUS=3.0,
# RAG_PATH_BONUS_CAP=0, RAG_PATH_BONUS_MIN_TERMS=1 - pass those to match it).
LEX_LIMIT = int(os.environ.get("LEX_LIMIT", os.environ.get("RAG_LEX_LIMIT", "30")))
KD = int(os.environ.get("KD", os.environ.get("RAG_RRF_K_DENSE", "20")))
KL = int(os.environ.get("KL", os.environ.get("RAG_RRF_K_LEX", "60")))
WLEX = float(os.environ.get("WLEX", os.environ.get("RAG_LEX_WEIGHT", "0.6")))
PB = float(os.environ.get("PB", os.environ.get("RAG_PATH_BONUS", "0")))
PBCAP = float(os.environ.get("PBCAP", os.environ.get("RAG_PATH_BONUS_CAP", "1.0")))
PBMIN = int(os.environ.get("PBMIN", os.environ.get("RAG_PATH_BONUS_MIN_TERMS", "2")))
PBT = os.environ.get("PBT", os.environ.get("RAG_PATH_BONUS_TITLE", "1")) != "0"
# The live API after fixing backfills text of lex-only finds with one points/get
# from `code` (rag/api/services/results.py:hydrate_texts). HYDRATE=0 reproduces the old behavior
# with empty fragments, to compare the effect on metrics.
HYDRATE = os.environ.get("HYDRATE", os.environ.get("RAG_LEX_HYDRATE", "1")) != "0"
HYBRID = os.environ.get("HYBRID", "1") != "0"
VERBOSE = os.environ.get("DIAG_VERBOSE", "1") != "0"

QDRANT_URL = os.environ.get("QDRANT_URL", "http://qdrant:6333")
QDRANT_KEY = os.environ.get("QDRANT_API_KEY", "")
COLLECTION = os.environ.get("QDRANT_COLLECTION", "code")
LEXCOL = os.environ.get("RAG_LEX_COLLECTION", "code_lex")


def qdrant(path, body=None):
    import urllib.request

    req = urllib.request.Request(
        QDRANT_URL.rstrip("/") + path,
        data=json.dumps(body).encode("utf-8") if body is not None else None,
        method="POST" if body is not None else "GET")
    req.add_header("content-type", "application/json")
    if QDRANT_KEY:
        req.add_header("api-key", QDRANT_KEY)
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.loads(resp.read().decode("utf-8", "replace"))


def embed(text):
    from fastembed import TextEmbedding

    model = TextEmbedding(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    return list(model.embed([text]))[0]


def brief(payload):
    return {
        "p": payload.get("path", ""),
        "t": (payload.get("title") or "")[:200],
        "s": payload.get("source", ""),
        "r": payload.get("repo", ""),
        "tc": payload.get("token_count", 0),
        "txt": 1 if payload.get("text") else 0,
        "u": (payload.get("url") or "")[:300],
    }


def doc_key(it):
    """Copy of rag/api/services/results.py:doc_key (in the cache fields are brief: r=repo, p=path)."""
    if it["r"] and it["p"]:
        return f"{it['r']}|{it['p']}"
    return it["id"]


def dedupe(items, limit):
    """Copy of rag/api/services/results.py:dedupe (duplicates are marked for the report)."""
    out, seen = [], set()
    for it in items:
        k = doc_key(it)
        if k in seen:
            it["dup"] = k
            continue
        seen.add(k)
        out.append(it)
        if len(out) >= limit:
            break
    return out


def qdrant_filter(flt):
    """Copy of _qdrant_filter without the repositories allow-list (it does not affect the pool)."""
    must = []
    if flt.get("source"):
        must.append({"key": "source", "match": {"any": [flt["source"]]}})
    if flt.get("repo"):
        must.append({"key": "repo", "match": {"any": [flt["repo"]]}})
    if flt.get("kind"):
        must.append({"key": "kind", "match": {"any": [flt["kind"]]}})
    return {"must": must} if must else None


REAL_SOURCES = ("git", "youtrack", "kiwi")
DOC_EXT = (".py", ".ts", ".tsx", ".js", ".jsx", ".md", ".yml", ".yaml", ".json",
           ".html", ".css", ".scss", ".sql", ".sh", ".env", ".txt", ".toml")
STRICT = os.environ.get("GS_STRICT", "0") == "1"


def expect_key(p, want):
    """Copy of eval/gs_eval.py:match (by the brief payload from the cache)."""
    path = p.get("p") or ""
    url = p.get("u") or ""
    if not want:
        return False
    if path == want:
        return True
    if STRICT:
        return False
    if want in REAL_SOURCES and (p.get("s") or "") == want:
        return True
    if want.endswith(DOC_EXT):
        return path.endswith("/" + want) or want.endswith("/" + path)
    return url.endswith("/" + want) or url.endswith("-" + want)


class Harness:
    def __init__(self):
        self._enc = None
        self._cache = None

    @property
    def enc(self):
        if self._enc is None:
            self._enc = embed
        return self._enc

    @property
    def cache(self):
        if self._cache is None:
            if os.path.exists(CACHE):
                with open(CACHE, encoding="utf-8") as fh:
                    self._cache = json.load(fh)
            else:
                self._cache = {}
        return self._cache

    def save(self):
        with open(CACHE, "w", encoding="utf-8") as fh:
            json.dump(self._cache, fh)

    def pool(self, query, flt):
        """{"dense": [ids in dense order], "lex": [ids in lex order], "pl": {id: payload}}."""
        ckey = "\x1f".join([query, json.dumps(flt, sort_keys=True), str(DEPTH),
                            str(LEX_LIMIT), "h" if (HYBRID and HYDRATE) else "-"])
        if ckey in self.cache:
            return self.cache[ckey]
        fl = qdrant_filter(flt)
        res = qdrant(f"/collections/{COLLECTION}/points/search", {
            "vector": [float(x) for x in self.enc(query)],
            "limit": DEPTH, "with_payload": True, "filter": fl})
        dense_ids, pl = [], {}
        for h in res.get("result", []):
            pid = str(h["id"])
            dense_ids.append(pid)
            pl[pid] = brief(h.get("payload") or {})
        lex_ids = []
        lq = hybrid.query_vector(query)
        if lq:
            body = hybrid.lex_search_body(hybrid.LEX_VECTOR, lq, LEX_LIMIT, fl)
            for h in qdrant(f"/collections/{LEXCOL}/points/search", body).get("result", []):
                pid = str(h["id"])
                lex_ids.append(pid)
                pl.setdefault(pid, brief(h.get("payload") or {}))
        # Copy of rag/api/services/results.py:hydrate_texts - texts are not in `code_lex`, the live API
        # pulls them for lex-only finds with one batch points/get from `code`.
        # Without this step the harness would count them as empty and spend 0 tokens on them.
        if HYBRID and HYDRATE:
            need = [pid for pid in lex_ids if pid not in dense_ids]
            if need:
                got = qdrant(f"/collections/{COLLECTION}/points",
                             {"ids": need[:256], "with_payload": True})
                for p in got.get("result", []):
                    pl[str(p.get("id"))] = brief(p.get("payload") or {})
        entry = {"dense": dense_ids, "lex": lex_ids, "pl": pl}
        self.cache[ckey] = entry
        self.save()
        return entry


def rank_items(entry, query, hybrid_on):
    """Exact copy of /search steps 1-3: by_id -> rrf -> path_bonus -> sort."""
    dense_ids = entry["dense"]
    lex_ids = entry["lex"] if hybrid_on else []
    drank = {pid: i for i, pid in enumerate(dense_ids, 1)}
    lrank = {pid: i for i, pid in enumerate(lex_ids, 1)}
    by_id = {}
    for pid in dense_ids:
        by_id[pid] = {"id": pid, "rrf": 0.0, "boost": 1.0, **entry["pl"][pid]}
    for pid in lex_ids:
        by_id.setdefault(pid, {"id": pid, "rrf": 0.0, "boost": 1.0, **entry["pl"][pid]})
    rrf = hybrid.rrf_scores(dense_ids, lex_ids, (KD, KL), (1.0, WLEX))
    for pid, it in by_id.items():
        it["rrf"] = rrf.get(pid, 0.0)
        it["d"] = drank.get(pid)
        it["l"] = lrank.get(pid)
    if PB > 0:
        qterms = set(hybrid.tokenize(query))
        for it in by_id.values():
            it["rrf"], it["boost"] = hybrid.path_bonus(
                it["rrf"], qterms, it["p"], it["t"],
                weight=PB, cap=PBCAP, min_terms=PBMIN, use_title=PBT)
    return sorted(by_id.values(), key=lambda x: -x["rrf"])


def finalize(window, topk, budget):
    """Copy of /search step 4: budget by o200k_base tokens over the dedupe window."""
    used, out, dropped = 0, [], []
    for h in window:
        # In the live API tokens are counted by payload.text; lex-only hits have
        # empty text (code_lex has no text field), so they spend 0 tokens.
        tokens = h["tc"] if h["txt"] else 0
        if out and used + tokens > budget:
            h["drop"] = "budget"
            dropped.append(h)
            continue
        if not out and tokens > budget:
            tokens = budget
            h["trunc"] = True
        used += tokens
        out.append(h)
        if len(out) >= topk:
            break
    return out


def main():
    gs = json.load(open(SET_PATH, encoding="utf-8"))
    cases = gs["cases"] if isinstance(gs, dict) else gs
    gs_md5 = hashlib.md5(open(SET_PATH, "rb").read()).hexdigest()
    h = Harness()
    lines = [
        f"{'HYBRID' if HYBRID else 'DENSE'} kd={KD} kl={KL} wlex={WLEX} pb={PB} cap={PBCAP} "
        f"pbmin={PBMIN} pbt={int(PBT)} fetch={DEPTH} lex_limit={LEX_LIMIT} "
        f"top_k={TOPK} budget={BUDGET}",
    ]
    rk = {1: 0, 3: 0, 5: 0, TOPK: 0}
    mrr = 0.0
    mrr_win = 0.0
    per = {}
    stats = {"hit": 0, "in_dedupe_below": 0, "out_of_dedupe": 0, "nopool": 0,
             "empty_text_slots": 0, "lex_only_slots": 0, "budget_drops": 0}
    for c in cases:
        cid, q = c["id"], c["query"]
        src = c.get("source")
        flt = {"source": src} if isinstance(src, str) and src not in ("", "any") else {}
        entry = h.pool(q, flt)
        merged = rank_items(entry, q, HYBRID)
        window = dedupe(list(merged), TOPK * 3)
        out = finalize(window, TOPK, BUDGET)

        def rank_of(seq):
            for i, it in enumerate(seq, 1):
                if any(expect_key(it, e) for e in c["expect"]):
                    return i
            return None

        rank_all = rank_of(merged)          # place among all pool candidates
        rank_win = rank_of(window)          # place among the 3k documents after dedup
        got = rank_of(out)                  # place in the actual API response (<= top_k)
        inpool = bool(entry["dense"] or entry["lex"]) and rank_all is not None
        per[cid] = {"got": got, "rank_win": rank_win, "rank_all": rank_all,
                    "d": next((x["d"] for x in merged
                               if any(expect_key(x, e) for e in c["expect"]) and x.get("d")), None),
                    "l": next((x["l"] for x in merged
                               if any(expect_key(x, e) for e in c["expect"]) and x.get("l")), None)}
        if got:
            stats["hit"] += 1
        elif rank_win:
            stats["in_dedupe_below"] += 1
        elif inpool:
            stats["out_of_dedupe"] += 1
        else:
            stats["nopool"] += 1
        if got:
            for k in rk:
                if got <= k:
                    rk[k] += 1
            mrr += 1.0 / got
        if rank_win:
            mrr_win += 1.0 / rank_win
        for it in out:
            if not it.get("txt"):
                stats["empty_text_slots"] += 1
            if it.get("l") and not it.get("d"):
                stats["lex_only_slots"] += 1
        stats["budget_drops"] += sum(1 for it in window if it.get("drop"))

        if VERBOSE:
            lines.append(f"== {cid} [{c.get('lang','?')}] {q}")
            lines.append(f"   expect={c['expect']}  in_results={got or '-'}  "
                         f"place_after_dedupe={rank_win or '-'}  place_in_pool={rank_all or '-'}  "
                         f"dense={per[cid]['d']} lex={per[cid]['l']}")
            for i, it in enumerate(window, 1):
                exp = any(expect_key(it, e) for e in c["expect"])
                inout = next((j for j, x in enumerate(out, 1) if x["id"] == it["id"]), None)
                if i <= 5 or exp:
                    lines.append(
                        f"     win#{i} out={inout or '-'} d={it['d']} l={it['l']} "
                        f"rrf={it['rrf']:.4f} boost={it['boost']:.2f} tc={it['tc']} "
                        f"txt={it['txt']} {it['s']}/{it['r']}/{it['p']}"
                        + (" <<< EXPECTED" if exp else ""))
            lines.append("")

    n = len(cases)
    head = [
        f"gs_set={SET_PATH} md5={gs_md5} cases={n}",
        f"cases={n} in_results={stats['hit']} below_topk_but_in_window={stats['in_dedupe_below']} "
        f"outside_dedupe_window={stats['out_of_dedupe']} not_in_pool={stats['nopool']}",
        " ".join(f"hit@{k}={rk[k]}" for k in sorted(rk)) + f" MRR={mrr/n:.3f}"
        f"  (MRR over dedupe window={mrr_win/n:.3f} - ceiling at top_k*3 candidates)",
        f"empty fragments in results={stats['empty_text_slots']} "
        f"(of which lex-only={stats['lex_only_slots']})  dropped_by_budget={stats['budget_drops']}",
    ]
    lines[1:1] = head
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(OUT + ".cases", "w", encoding="utf-8") as fh:
        json.dump(per, fh, ensure_ascii=False, indent=1)
    print("\n".join(head))
    print(f"report: {OUT}")


if __name__ == "__main__":
    main()