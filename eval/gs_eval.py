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

Metrics: recall@1/3/5/<top_k>, MRR, number of misses; breakdown by query language.
This is needed so that modes (dense/hybrid, selection width) are chosen by the numbers.

    RAG_KEY=... python3 gs_eval.py                 # dense (default mode)
    RAG_KEY=... GS_HYBRID=1 python3 gs_eval.py     # hybrid
    RAG_KEY=... GS_TOPK=5 python3 gs_eval.py       # different Top-K
"""
import json
import os
import urllib.request

BASE = os.environ.get("RAG_BASE", "http://127.0.0.1:8080")
KEY = os.environ.get("RAG_KEY", "")
TOP_K = int(os.environ.get("GS_TOPK", "5"))
BUDGET = int(os.environ.get("GS_BUDGET", "6000"))
HYBRID = os.environ.get("GS_HYBRID", "")  # "", "0", "1"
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
        try:
            res = search(c["query"], c.get("source"))
            hits = res.get("results", [])
        except Exception as exc:  # network/API failure — also a miss, but marked
            per[c["id"]] = {"rank": None, "n": 0, "error": str(exc)}
            continue
        per[c["id"]] = {"rank": rank(hits, c.get("expect", [])), "n": len(hits)}
        if dump:  # what exactly search returned — to check that matching is not lying
            per[c["id"]]["top"] = [
                f"{h.get('source')}:{(h.get('path') or '')[-46:]}" for h in hits[:3]
            ]
    return per


def stats(cases, per):
    out = {"cases": len(cases), "errors": sum(1 for v in per.values() if "error" in v)}
    for at in (1, 3, 5, TOP_K):
        out[f"recall@{at}"] = sum(
            1 for c in cases if per[c["id"]]["rank"] is not None and per[c["id"]]["rank"] <= at
        )
    out["miss"] = sum(1 for c in cases if per[c["id"]]["rank"] is None)
    mrr = sum(1.0 / per[c["id"]]["rank"] for c in cases if per[c["id"]]["rank"])
    out["mrr"] = round(mrr / len(cases), 3) if cases else 0.0
    return out


def main():
    with open(SET_PATH, encoding="utf-8") as f:
        doc = json.load(f)
    cases = doc["cases"] if isinstance(doc, dict) else doc
    mode = {"1": "hybrid", "0": "dense"}.get(HYBRID, "default")
    if STRICT:
        mode += "+strict"
    print(f"golden set: {os.path.basename(SET_PATH)}, cases {len(cases)}, "
          f"top_k={TOP_K}, mode={mode}, budget={BUDGET}")
    per = evaluate(cases, dump=os.environ.get("GS_DUMP", "0") == "1")
    print(json.dumps(stats(cases, per), ensure_ascii=False))
    if os.environ.get("GS_VERBOSE", "1") != "0":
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
            json.dump({"top_k": TOP_K, "mode": mode,
                       "stats": stats(cases, per), "per": per}, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()