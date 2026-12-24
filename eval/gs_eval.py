#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Retrieval quality measurement against the golden set (dense / hybrid / hybrid over a wide selection).

History: the previous version of the harness read the `hits` key from the API response, although `/search`
returns `results`, and sent `source: "any"` as a filter (the API looks for the value
"any" in payload.source and gets nothing). Both bugs drove the metrics to zero, so the
numbers from the old harness were not reproducible. Now:

  * the response is read by the `results` key;
  * `source` = None / "any" means "no filter", real values: git/youtrack/kiwi;
  * comparison is by document identity: for git this is the path in the repository, for
    YouTrack/Kiwi — the document key in payload.path (TB-12) with fallback matching by URL.

Metrics: recall@1/3/5/<top_k>, MRR, number of misses, precision@k,
nDCG@<top_k>, irrelevant ratio; breakdowns by query language and by source
(both are emitted in the stats output and printed as compact tables in
verbose mode). This is needed so that modes (dense/hybrid, selection width)
are chosen by the numbers.

Metric definitions (binary relevance: a hit is relevant iff it matches any
`expect` entry, using the same match() as recall):

  * precision@k = relevant hits within top-k / k (the denominator is always
    k, even when fewer hits were returned);
  * nDCG@k = DCG / IDCG with binary relevance, DCG = sum of rel_i / log2(i+1)
    over positions 1..min(k, n), IDCG = sum of 1 / log2(i+1) over positions
    1..min(k, len(expect)); 0 on a miss;
  * irrelevant_ratio = (n_hits - relevant_hits) / n_hits per case, averaged
    over the cases that returned at least one hit.

Existing fields (cases/errors/recall@k/miss/mrr) keep their historical
meaning and formulas so older numbers stay comparable.

The GS_OUT file carries a `provenance` block (generated_at, set_path,
set_md5, base_url, top_k, budget, hybrid, model) so every result file
identifies its own run: which set (by md5, same convention as gs_diag.py),
which API endpoint and which measurement parameters were used. The API key
is never part of it and is never printed.

    RAG_KEY=... python3 gs_eval.py                 # dense (default mode)
    RAG_KEY=... GS_HYBRID=1 python3 gs_eval.py     # hybrid
    RAG_KEY=... GS_TOPK=5 python3 gs_eval.py       # different Top-K
    RAG_KEY=... GS_MODEL=e5 python3 gs_eval.py     # a specific plan model
"""
import hashlib
import json
import math
import os
import urllib.request
from datetime import datetime, timezone

BASE = os.environ.get("RAG_BASE", "http://127.0.0.1:8080")
KEY = os.environ.get("RAG_KEY", "")
TOP_K = int(os.environ.get("GS_TOPK", "5"))
BUDGET = int(os.environ.get("GS_BUDGET", "6000"))
HYBRID = os.environ.get("GS_HYBRID", "")  # "", "0", "1"
MODEL = os.environ.get("GS_MODEL", "").strip()  # plan entry name; "" = default
STRICT = os.environ.get("GS_STRICT", "0") == "1"
SET_PATH = os.environ.get(
    "GS_SET", os.path.join(os.path.dirname(os.path.abspath(__file__)), "golden-set.json")
)
REAL_SOURCES = ("git", "youtrack", "youtrack-att", "kiwi", "web")
DOC_EXT = (".py", ".ts", ".tsx", ".js", ".jsx", ".md", ".yml", ".yaml", ".json",
           ".html", ".css", ".scss", ".sql", ".sh", ".env", ".txt", ".toml")


def search(query, source=None):
    body = {"query": query, "top_k": TOP_K, "max_tokens": BUDGET}
    if HYBRID in ("0", "1"):
        body["hybrid"] = HYBRID == "1"
    if MODEL:
        # route the dense channel to one planned model collection (the API
        # validates the name and answers 400 with the known names otherwise)
        body["model"] = MODEL
    # "any"/None in the golden set = "no filter"; the API filters by exact value
    if source in REAL_SOURCES:
        body["filters"] = {"source": source}
    req = urllib.request.Request(
        BASE + "/search",
        data=json.dumps(body).encode("utf-8"),
        headers={"content-type": "application/json", "x-api-key": KEY},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode("utf-8"))


def match(hit, want: str) -> bool:
    """Expected source == this hit's document (identity, not substring).

    GS_STRICT=1 disables fallback variants (matching by source and by URL tail): then
    only an exact payload.path counts. Needed to understand whether the
    loose matching inflates the metrics.
    """
    path = hit.get("path") or ""
    url = hit.get("url") or ""
    if not want:
        return False
    if path == want:
        return True
    if STRICT:
        return False
    if want in REAL_SOURCES and (hit.get("source") or "") == want:
        return True
    if want.endswith(DOC_EXT):
        # the path from the golden set may be relative or full
        return path.endswith("/" + want) or want.endswith("/" + path)
    # external documents (TB-12 / TC-3): id in path or at the end of URL
    return url.endswith("/" + want) or url.endswith("-" + want)


def rank(hits, expect) -> int | None:
    for i, h in enumerate(hits, 1):
        if any(match(h, w) for w in expect):
            return i
    return None


def evaluate(cases, dump=False):
    per = {}
    for c in cases:
        expect = c.get("expect", [])
        try:
            res = search(c["query"], c.get("source"))
            hits = res.get("results", [])
        except Exception as exc:  # network/API failure — also a miss, but marked
            per[c["id"]] = {"rank": None, "n": 0, "error": str(exc)}
            continue
        per[c["id"]] = {
            "rank": rank(hits, expect),
            "n": len(hits),
            # rel_i per returned position: feeds precision/nDCG/irrelevant_ratio
            "hits_relevant": [any(match(h, w) for w in expect) for h in hits],
        }
        if dump:  # what exactly search returned — to check that matching is not lying
            per[c["id"]]["top"] = [
                f"{h.get('source')}:{(h.get('path') or '')[-46:]}" for h in hits[:3]
            ]
    return per


def _rels(cid, per):
    """Relevance flags of one case; empty for errors and old per-structures."""
    return per.get(cid, {}).get("hits_relevant", [])


def precision_at(per, case, k):
    """precision@k for one case: relevant hits within top-k / k.

    The denominator is always k (documented formula), even when fewer hits
    were returned, so the value stays comparable across runs.
    """
    rels = _rels(case["id"], per)
    return sum(rels[:k]) / k


def ndcg_at(per, case, k):
    """nDCG@k for one case with binary relevance: DCG / IDCG, 0 on a miss.

    DCG = sum of rel_i / log2(i+1) over positions 1..min(k, n);
    IDCG = sum of 1 / log2(i+1) over positions 1..min(k, len(expect)).
    """
    rels = _rels(case["id"], per)[:k]
    dcg = sum(1.0 / math.log2(i + 1) for i, rel in enumerate(rels, 1) if rel)
    n_expect = len(case.get("expect", []))
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, min(k, n_expect) + 1))
    if idcg <= 0:
        return 0.0
    return dcg / idcg


def irrelevant(case_id, per):
    """Share of returned hits that matched no expected document.

    (n_hits - relevant_hits) / n_hits; None when the case returned no hits
    (such cases are covered by miss, not by this ratio).
    """
    rels = _rels(case_id, per)
    n = len(rels)
    if n == 0:
        return None
    return (n - sum(rels)) / n


def _mean(values):
    return sum(values) / len(values) if values else 0.0


def _breakdown(cases, per, field):
    """Group cases by a case field (missing or empty -> "unknown") and compute
    a compact metric set per group: counts, means, precision@5 and nDCG.
    """
    groups = {}
    for c in cases:
        key = c.get(field) or "unknown"
        groups.setdefault(key, []).append(c)
    out = {}
    for key in sorted(groups):
        group = groups[key]
        entry = {"cases": len(group)}
        for at in (1, 3, 5):
            entry[f"recall@{at}"] = sum(
                1 for c in group
                if per[c["id"]]["rank"] is not None and per[c["id"]]["rank"] <= at
            )
        entry["miss"] = sum(1 for c in group if per[c["id"]]["rank"] is None)
        mrr = sum(1.0 / per[c["id"]]["rank"] for c in group if per[c["id"]]["rank"])
        entry["mrr"] = round(mrr / len(group), 3) if group else 0.0
        entry["precision@5"] = round(
            _mean([precision_at(per, c, 5) for c in group]), 3)
        entry["ndcg"] = round(
            _mean([ndcg_at(per, c, TOP_K) for c in group]), 3)
        out[key] = entry
    return out


def stats(cases, per):
    out = {"cases": len(cases), "errors": sum(1 for v in per.values() if "error" in v)}
    for at in (1, 3, 5, TOP_K):
        out[f"recall@{at}"] = sum(
            1 for c in cases if per[c["id"]]["rank"] is not None and per[c["id"]]["rank"] <= at
        )
    out["miss"] = sum(1 for c in cases if per[c["id"]]["rank"] is None)
    mrr = sum(1.0 / per[c["id"]]["rank"] for c in cases if per[c["id"]]["rank"])
    out["mrr"] = round(mrr / len(cases), 3) if cases else 0.0
    # Additive metrics: existing fields above are untouched so that historical
    # numbers stay comparable; everything below is new.
    for at in (1, 3, 5, TOP_K):
        out[f"precision@{at}"] = round(
            _mean([precision_at(per, c, at) for c in cases]), 3)
    out[f"ndcg@{TOP_K}"] = round(
        _mean([ndcg_at(per, c, TOP_K) for c in cases]), 3)
    irr = [v for v in (irrelevant(c["id"], per) for c in cases) if v is not None]
    out["irrelevant_ratio"] = round(_mean(irr), 3)
    out["by_lang"] = _breakdown(cases, per, "lang")
    out["by_source"] = _breakdown(cases, per, "source")
    return out


def print_breakdowns(stats_out):
    """Compact by_lang / by_source tables for the verbose run output."""
    for field, title in (("by_lang", "by lang"), ("by_source", "by source")):
        table = stats_out.get(field) or {}
        if not table:
            continue
        print(f"{title}:")
        print(f"  {'key':<14}{'cases':>6}{'r@1':>5}{'r@3':>5}{'r@5':>5}"
              f"{'miss':>6}{'mrr':>7}{'p@5':>7}{'ndcg':>7}")
        for key, e in table.items():
            print(f"  {key:<14}{e['cases']:>6}{e['recall@1']:>5}{e['recall@3']:>5}"
                  f"{e['recall@5']:>5}{e['miss']:>6}{e['mrr']:>7}"
                  f"{e['precision@5']:>7}{e['ndcg']:>7}")


def _provenance(set_path, raw, base_url):
    """Run identity block for the GS_OUT file: when the run happened, against
    which set file and API endpoint, and with which measurement parameters.

    The set hash follows the same convention as gs_diag.py (md5 hexdigest of
    the raw file bytes, computed once from the bytes already read for the
    parse), so a stale copy of the set is spotted by comparing hashes. The
    API key is never part of this block.
    """
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "set_path": set_path,
        "set_md5": hashlib.md5(raw).hexdigest(),
        "base_url": base_url,
        "top_k": TOP_K,
        "budget": BUDGET,
        "hybrid": HYBRID,
        "model": MODEL,
    }


def main():
    with open(SET_PATH, "rb") as f:
        raw = f.read()
    doc = json.loads(raw)
    cases = doc["cases"] if isinstance(doc, dict) else doc
    prov = _provenance(SET_PATH, raw, BASE)
    mode = {"1": "hybrid", "0": "dense"}.get(HYBRID, "default")
    if STRICT:
        mode += "+strict"
    print(f"golden set: {os.path.basename(SET_PATH)}, cases {len(cases)}, "
          f"md5={prov['set_md5'][:8]}, base={BASE}, "
          f"top_k={TOP_K}, mode={mode}, budget={BUDGET}")
    per = evaluate(cases, dump=os.environ.get("GS_DUMP", "0") == "1")
    stats_out = stats(cases, per)
    print(json.dumps(stats_out, ensure_ascii=False))
    if os.environ.get("GS_VERBOSE", "1") != "0":
        print_breakdowns(stats_out)
        for c in cases:
            p = per[c["id"]]
            flag = "ok " if p["rank"] else "MISS"
            extra = f" err={p['error']}" if "error" in p else ""
            print(f"  {flag} {c['id']:5} rank={p['rank']} n={p['n']} "
                  f"src={c.get('source')}{extra}  {c['query'][:58]}")
            for t in p.get("top", []):
                print(f"        | {t}")
    if os.environ.get("GS_OUT"):
        with open(os.environ["GS_OUT"], "w", encoding="utf-8") as f:
            json.dump({"top_k": TOP_K, "mode": mode, "provenance": prov,
                       "stats": stats(cases, per), "per": per},
                      f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()