"""cmp_live.py - compares live /search results with the offline gs_diag.py simulation.

Why: the offline reranker model (gs_diag.py) substitutes for the live API in parameter sweeps.
Until it is proven, its metrics cannot be trusted. This script runs each case
two ways - `POST /search` and in-memory ranking - and requires the id list to
match by position. If the lists diverge, the cause is in the embeddings or
filters, not in the model.

Run (inside the indexer container, where there is network to both the API and Qdrant):

    python3 /tmp/cmp_live.py

Variables: RAG_BASE, RAG_KEY, GS_SET, DIAG_TOPK, DIAG_BUDGET, TUNE_CACHE, CMP_OUT.
The key is not printed anywhere.
"""
import importlib.util
import json
import os
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("gsdiag", os.path.join(HERE, "gs_diag.py"))
g4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g4)

BASE = os.environ.get("RAG_BASE", "http://api:8080")
KEY = os.environ.get("RAG_KEY", os.environ.get("RAG_API_KEYS", "").split(",")[0])
TOPK = int(os.environ.get("DIAG_TOPK", "5"))
BUDGET = int(os.environ.get("DIAG_BUDGET", "6000"))
OUT = os.environ.get("CMP_OUT", "/tmp/gscmp.txt")


def live_search(query, flt):
    body = {"query": query, "top_k": TOPK, "max_tokens": BUDGET, "hybrid": True}
    if flt:
        body["filters"] = flt
    req = urllib.request.Request(BASE + "/search", data=json.dumps(body).encode("utf-8"),
                                 headers={"content-type": "application/json",
                                          "x-api-key": KEY})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode("utf-8", "replace"))


def main():
    gs = json.load(open(os.environ.get("GS_SET", "/tmp/golden-set.json"), encoding="utf-8"))
    cases = gs["cases"] if isinstance(gs, dict) else gs
    h = g4.Harness()
    lines, only_live, only_off, same = [], [], [], 0
    lv_hit = off_hit = lv_hit3 = off_hit3 = 0
    for c in cases:
        q = c["query"]
        src = c.get("source")
        flt = {"source": src} if isinstance(src, str) and src in g4.REAL_SOURCES else {}
        res = live_search(q, flt)
        lv = res.get("results", [])
        entry = h.pool(q, flt)
        merged = g4.rank_items(entry, q, True)
        win = g4.dedupe(list(merged), TOPK * 3)
        off = g4.finalize(win, TOPK, BUDGET)
        lv_ids = [x["id"] for x in lv]
        off_ids = [x["id"] for x in off]
        lv_rank = next((i for i, x in enumerate(lv, 1)
                        if any(g4.expect_key({"p": x.get("path") or "",
                                              "s": x.get("source") or "",
                                              "u": x.get("url") or ""}, w)
                               for w in c["expect"])), None)
        off_rank = next((i for i, x in enumerate(off, 1)
                         if any(g4.expect_key(x, w) for w in c["expect"])), None)
        if lv_rank:
            lv_hit += 1
            if lv_rank <= 3:
                lv_hit3 += 1
        if off_rank:
            off_hit += 1
            if off_rank <= 3:
                off_hit3 += 1
        if lv_ids == off_ids:
            same += 1
            continue
        if lv_rank and not off_rank:
            only_live.append(c["id"])
        if off_rank and not off_rank:
            only_off.append(c["id"])
        lines.append(f"== {c['id']} {q}")
        lines.append(f"   live: n={len(lv)} dense_hits={res.get('dense_hits')} "
                     f"lex_hits={res.get('lexical_hits')} merged={res.get('merged')} "
                     f"match={lv_rank}   offline: n={len(off)} pool_d={len(entry['dense'])} "
                     f"pool_l={len(entry['lex'])} match={off_rank}")
        for i in range(max(len(lv_ids), len(off_ids))):
            a = lv[i] if i < len(lv) else None
            b = off[i] if i < len(off) else None
            fa = (f"{a['source']}/{a['path'][-40:]} d={a['dense_rank']} l={a['lex_rank']} "
                  f"rrf={a['rrf']} b={a.get('boost', 1.0)}") if a else "-"
            fb = (f"{b['s']}/{b['p'][-40:]} d={b['d']} l={b['l']} "
                  f"rrf={b['rrf']:.6f} b={b['boost']:.2f}") if b else "-"
            mark = "  " if a and b and a["id"] == b["id"] else "!!"
            lines.append(f"  {mark}#{i+1} live : {fa}")
            lines.append(f"     #{i+1} offl : {fb}")
        lines.append("")
    head = [f"cases={len(cases)} identical_results={same} "
            f"only_live_hit={len(only_live)} {only_live}",
            f"only_offline_hit={len(only_off)} {only_off}",
            f"live hit={lv_hit}/{len(cases)} hit@3={lv_hit3}   "
            f"offline hit={off_hit}/{len(cases)} hit@3={off_hit3}"]
    lines[0:0] = head
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(head))
    print(f"report: {OUT}")


if __name__ == "__main__":
    main()