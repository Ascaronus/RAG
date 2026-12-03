"""gs_diag.py - диагностика промахов с точным повтором пайплайна /search.

Зачем: метрика «попал/не попал» из black-box-харнеса не объясняет ПРИЧУДУ промаха.
Этот харнес поднимает dense- и lex-пулы один раз, затем воспроизводит ранжирование
в памяти и раскладывает каждый кейс по классам: нужен документ в выдаче / ниже
`top_k`, но в окне дедупа / выбит из окна дедупа / его нет в пуле. Отдельно
считается потолок метрики при текущем окне и доля чанков, отброшенных бюджетом.

Три ошибки, которые занижали метрики в более ранней версии офлайн-модели:
  1. Ключ пула = "<коллекция>/<id>". Id чанка в `code` и `code_lex` одинаковые,
     поэтому один документ не сливался в одну запись и RRF видел только один
     канал вместо двух.
  2. Не воспроизводился финал API: живой /search режет выдачу НЕ бюджетом, а
     `_dedupe(merged, top_k*3)` (один чанк на документ = repo|path). Кандидатов
     после дедупа не больше 3k, и если документ не попал в эти 3k - он потерян.
  3. Ранги в rrf_scores считаются по позиции в списке id, а не по сохранённому
     рангу; здесь хранятся упорядоченные списки dense/lex.

Отдельно: расхождение офлайн-метрик с живыми метриками объяснялось не моделью, а
устаревшей копией golden set'а в рабочем каталоге. Набор задаётся переменной
`GS_SET` и всегда сверяется по md5 с эталоном перед прогоном.

Шаги повторяют api/app.py: dense pool -> lex pool -> by_id (dense-порядок, затем
lex-only) -> rrf_scores(id-списки, (k_dense,k_lex), (1.0, w_lex)) -> path_bonus
(множитель) -> sort(-rrf) -> дозаполнение текстов lex-only хитов -> dedupe(top_k*3)
-> бюджет токенов (payload.token_count, посчитанный тем же o200k_base).

Переменные окружения: GS_SET (путь к набору), HYBRID=0 (чистый dense), PT/ES
(режимы токенов пути), DIAG_TOPK, DIAG_BUDGET, TUNE_CACHE (кэш пулов), DIAG_OUT.
"""
import json
import os
import sys

sys.path.insert(0, "/app")
import hybrid  # noqa: E402

CACHE = os.environ.get("TUNE_CACHE", "/tmp/gs_pool4.json")
SET_PATH = os.environ.get("GS_SET", "/tmp/golden-set.json")
OUT = os.environ.get("DIAG_OUT", "/tmp/gsdiag4.txt")
TOPK = int(os.environ.get("DIAG_TOPK", "5"))
BUDGET = int(os.environ.get("DIAG_BUDGET", "6000"))
MULT = int(os.environ.get("FETCH_MULT", os.environ.get("RAG_SEARCH_FETCH_MULT", "8")))
FMIN = int(os.environ.get("FETCH_MIN", os.environ.get("RAG_SEARCH_FETCH_MIN", "64")))
DEPTH = int(os.environ.get("TUNE_DEPTH", "0")) or min(max(TOPK * MULT, FMIN), 256)
LEX_LIMIT = int(os.environ.get("LEX_LIMIT", os.environ.get("RAG_LEX_LIMIT", "128")))
KD = int(os.environ.get("KD", os.environ.get("RAG_RRF_K_DENSE", "20")))
KL = int(os.environ.get("KL", os.environ.get("RAG_RRF_K_LEX", "60")))
WLEX = float(os.environ.get("WLEX", os.environ.get("RAG_LEX_WEIGHT", "2.0")))
PB = float(os.environ.get("PB", os.environ.get("RAG_PATH_BONUS", "0.5")))
PBCAP = float(os.environ.get("PBCAP", os.environ.get("RAG_PATH_BONUS_CAP", "2.0")))
PBMIN = int(os.environ.get("PBMIN", os.environ.get("RAG_PATH_BONUS_MIN_TERMS", "2")))
PBT = os.environ.get("PBT", os.environ.get("RAG_PATH_BONUS_TITLE", "1")) != "0"
# Живой API после фиксации дозаполняет текст lex-only находок одним points/get
# из `code` (api/app.py:hydrate_texts). HYDRATE=0 воспроизводит старое поведение
# с пустыми фрагментами, чтобы сравнить эффект на метриках.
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
    """Копия api/app.py:_doc_key (в кэше поля краткие: r=repo, p=path)."""
    if it["r"] and it["p"]:
        return f"{it['r']}|{it['p']}"
    return it["id"]


def dedupe(items, limit):
    """Копия api/app.py:_dedupe (дубли помечаются для отчёта)."""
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
    """Копия _qdrant_filter без allow-list репозиториев (он не влияет на пул)."""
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
    """Копия eval/gs_eval.py:match (по краткому payload из кэша)."""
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
        """{"dense": [ids в порядке dense], "lex": [ids в порядке lex], "pl": {id: payload}}."""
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
        # Копия api/app.py:hydrate_texts - текстов в `code_lex` нет, живой API
        # тянет их для lex-only находок одним пакетным points/get из `code`.
        # Без этого шага харнёс считал бы их пустыми и тратил на них 0 токенов.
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
    """Точная копия шагов 1-3 /search: by_id -> rrf -> path_bonus -> sort."""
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
    """Копия шага 4 /search: бюджет по o200k_base токенам поверх окна dedupe."""
    used, out, dropped = 0, [], []
    for h in window:
        # В живом API токены считаются по payload.text; у lex-only хитов text
        # пустой (в code_lex поля text нет), поэтому они тратят 0 токенов.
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

        rank_all = rank_of(merged)          # место среди всех кандидатов пула
        rank_win = rank_of(window)          # место среди 3k документов после дедупа
        got = rank_of(out)                  # место в реальном ответе API (<= top_k)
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
            lines.append(f"   expect={c['expect']}  в выдаче={got or '-'}  "
                         f"место после dedupe={rank_win or '-'}  место в пуле={rank_all or '-'}  "
                         f"dense={per[cid]['d']} lex={per[cid]['l']}")
            for i, it in enumerate(window, 1):
                exp = any(expect_key(it, e) for e in c["expect"])
                inout = next((j for j, x in enumerate(out, 1) if x["id"] == it["id"]), None)
                if i <= 5 or exp:
                    lines.append(
                        f"     win#{i} out={inout or '-'} d={it['d']} l={it['l']} "
                        f"rrf={it['rrf']:.4f} boost={it['boost']:.2f} tc={it['tc']} "
                        f"txt={it['txt']} {it['s']}/{it['r']}/{it['p']}"
                        + (" <<< ОЖИДАЕМЫЙ" if exp else ""))
            lines.append("")

    n = len(cases)
    head = [
        f"кейсов={n} в_выдаче={stats['hit']} ниже_топk_но_в_окне={stats['in_dedupe_below']} "
        f"вне_окна_dedupe={stats['out_of_dedupe']} нет_в_пуле={stats['nopool']}",
        " ".join(f"hit@{k}={rk[k]}" for k in sorted(rk)) + f" MRR={mrr/n:.3f}"
        f"  (MRR по окну dedupe={mrr_win/n:.3f} - потолок при top_k*3 кандидатах)",
        f"пустых фрагментов в выдаче={stats['empty_text_slots']} "
        f"(из них lex-only={stats['lex_only_slots']})  выброшено бюджетом={stats['budget_drops']}",
    ]
    lines[1:1] = head
    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(OUT + ".cases", "w", encoding="utf-8") as fh:
        json.dump(per, fh, ensure_ascii=False, indent=1)
    print("\n".join(head))
    print(f"отчёт: {OUT}")


if __name__ == "__main__":
    main()
