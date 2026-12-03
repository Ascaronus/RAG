"""TAMIR RAG API: retrieval-only поиск по индексу (никакой генерации).

Гибрид (этап 6): dense-канал (cosine по MiniLM в коллекции `code`) плюс
lexical-канал (BM25-sparse в коллекции `code_lex`), слияние — RRF на этой
стороне. sparse-форматы и детерминированный словарь BM25 берёт модуль
`hybrid.py` — та же копия, что и в индексаторе (md5 совпадает), иначе id
термина запроса не совпадут с id в индексе и lexical-канал станет мусором.

Топология аддитивная: `code` не трогается; если `code_lex` нет или её конфиг
отличается от ожидаемого, lexical-канал просто выключается, dense работает.

Контракт (живой стенд): GET /health без ключа; POST /status, POST /search с
заголовком `x-api-key`. Бюджет контекста <= 2048 реальных BPE-токенов
(tiktoken o200k_base), Top-K по умолчанию 3. Эмбеддинги на CPU, образ получает
0.4 ядра.
"""
import json
import math
import os
import urllib.error
import urllib.request

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel

import hybrid

QDRANT_URL = os.environ.get("QDRANT_URL", "http://qdrant:6333")
QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY", "")
COLLECTION = os.environ.get("RAG_COLLECTION", "code")
LEX_COLLECTION = os.environ.get("RAG_LEX_COLLECTION", "code_lex")
LEX_LIMIT = int(os.environ.get("RAG_LEX_LIMIT", "30"))
RRF_K = int(os.environ.get("RAG_RRF_K", "60"))
# Ранговая константа считается отдельно по каналам (hybrid.rrf_scores принимает
# пару). Смысл: у dense-канала соседние места различаются по смыслу слабее, чем
# у BM25, поэтому общей константы не хватает. Golden set при wlex=2.0:
# k_dense=20/k_lex=60 -> mrr@5 0.382, общая k=60 -> 0.360.
RRF_K_DENSE = int(os.environ.get("RAG_RRF_K_DENSE", str(RRF_K)))
RRF_K_LEX = int(os.environ.get("RAG_RRF_K_LEX", str(RRF_K)))
LEX_ENABLED = os.environ.get("RAG_LEX_ENABLED", "1").strip().lower() not in ("0", "off", "false")
# Вес lexical-канала в RRF. Без веса (1.0) lex затапливает dense: его rank 1
# (1/61 = 0.0164) обходит dense rank 4 (1/64 = 0.0156) — golden set показал
# падение mrr 0.272 -> 0.223. 0.6 оставляет lex усилителем, а не хозяином.
LEX_WEIGHT = float(os.environ.get("RAG_LEX_WEIGHT", "0.6"))
# По умолчанию hybrid НЕ включаем: на golden set-е lexical-канал хуже dense при
# любом весе (mrr 0.216..0.226 против 0.269), поэтому dense — базовый режим,
# а lexical включают точечно (`hybrid: true` в запросе) под точные идентификаторы.
LEX_DEFAULT = os.environ.get("RAG_LEX_DEFAULT", "0").strip().lower() not in ("0", "off", "false")

# Бонус за совпадение пути/заголовка файла с запросом (hybrid.path_bonus).
# Путь в BM25 не индексируется, а dense не различает «тот же модуль» и чужой
# файл с похожей фразой: 17 из 21 промаха golden set — ожидаемый файл в
# выборке, но на 9..68 месте. Множитель ограничен потолком, иначе он перекрывает
# честное dense-попадание ранга 1..5 (pb=2.0 без потолка: +12 кейсов и −5
# регрессов; pb=1.0 cap=1.0 порог 2: +13 кейсов, регрессов нет).
# 0 = режим выключен, поведение прежнее.
PATH_BONUS = float(os.environ.get("RAG_PATH_BONUS", "0"))
PATH_BONUS_CAP = float(os.environ.get("RAG_PATH_BONUS_CAP", "1.0"))
PATH_BONUS_MIN_TERMS = max(1, int(os.environ.get("RAG_PATH_BONUS_MIN_TERMS", "2")))
PATH_BONUS_TITLE = os.environ.get("RAG_PATH_BONUS_TITLE", "1").strip().lower() not in ("0", "off", "false")
RAG_REPOS = [r.strip() for r in os.environ.get("RAG_REPOS", "").split(",") if r.strip()]

# Контракт: эмбеддинги на CPU, весь RAG <= 2.2 CPU; api получает 0.4 ядра.
os.environ.setdefault("OMP_NUM_THREADS", "1")
EMBED_MODEL = os.environ.get("EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

# Бюджет контекста считается реальным BPE-токенайзером (тот же o200k_base, что и
# token_count в payload чанков). Токенайзер только режет текст — генерации нет.
TOKENIZER_NAME = os.environ.get("RAG_TOKENIZER", "o200k_base")
MAX_CONTEXT_TOKENS = int(os.environ.get("RAG_MAX_CONTEXT_TOKENS", "2048"))

# Ширина dense-выборки из Qdrant до дедупликации «один чанк на документ».
# 3 (историческое top_k*3) давало меньше документов в Top-K, чем просили: после
# дедупликации оставалось 2-3 записи при top_k=5. Дефолт 8 подобран по golden set.
SEARCH_FETCH_MULT = max(1, int(os.environ.get("RAG_SEARCH_FETCH_MULT", "8")))
SEARCH_FETCH_MIN = max(8, int(os.environ.get("RAG_SEARCH_FETCH_MIN", "64")))

# Подозрительные пути (подстроки, без регистра), которые выкидываются из выдачи до
# Top-K. Аудит корпуса (eval/): 312 чанков (2.6%) — это агентские артефакты (.opencode/,
# */skills/*), а не знание о продукте; при этом они регулярно забирают верхние места у
# посторонних запросов. Вырезается на стороне запроса, а не удалением точек: коллекция
# остаётся нетронутой (только аддитивные операции), режим включается одной переменной.
# Пустая строка = режим выключен.
JUNK_PATHS = [s.strip().lower() for s in os.environ.get("RAG_JUNK_PATHS", "").split(",") if s.strip()]


def r_ok(candidate: str) -> bool:
    """Кандидат в ключи: непустой и не заглушка из примера."""
    c = candidate.strip().lower()
    return bool(c) and "change-me" not in c and "changeme" not in c


API_KEYS = {k.strip() for k in os.environ.get("RAG_API_KEYS", "").split(",") if r_ok(k)}
RAG_API_KEY = os.environ.get("RAG_API_KEY", "").strip()
if r_ok(RAG_API_KEY):
    API_KEYS.add(RAG_API_KEY)
if not API_KEYS:
    raise RuntimeError("not_configured: set RAG_API_KEYS or RAG_API_KEY")

# Приватность публичного репозитория: ключи наружу не печатаем — ни в ответах,
# ни в логах (тексты ошибок Qdrant прокидываем в ответ, они могут содержать URL).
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


# ---------------- lexical-канал ----------------
#
# Словарь BM25 (униграммы+биграммы, term_id = sha256 % 2^31) — в hybrid.py.
# Значения в точке — tf-составляющая BM25 с фиксированным REF_LEN, значения
# запроса — единицы, idf применяет сам Qdrant через modifier:"idf". Проверено
# на сборке 1.16.0 (probes/lex-probe.sh): редкий термин 1.204 против 0.105 у
# частого при равном tf; длина документа работает через значения точки.
#
# Запрос идёт строго в /points/search именованным вектором: /points/query на
# этой сборке не применяет modifier (idf пропадает), а `{"vector":..., "using":
# ...}` отвергается (NamedVectorStruct) — см. docstring hybrid.py.

_lex_ok: bool | None = None


def lex_available() -> bool:
    """Коллекция существует И конфиг sparse-вектора совпадает с нашим.

    Совпадение конфига обязательно: без modifier:"idf" BM25-скоры молча
    искажаются, и сравнивать их с dense-рангами нельзя. Кэш сбрасывается при
    ошибке запроса, чтобы канал умел возвращаться после пересоздания коллекции.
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
    """Точки `code_lex`, ранжированные BM25 (idf применяет Qdrant)."""
    vec = hybrid.query_vector(query)
    if not vec.get("indices"):
        return []
    body = hybrid.lex_search_body(hybrid.LEX_VECTOR, vec, max(limit, 1), flt)
    try:
        res = qdrant(f"/collections/{LEX_COLLECTION}/points/search", "POST", body)
    except urllib.error.HTTPError:
        _lex_ok = False  # формат/конфиг разъехались — переключаемся на dense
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
    hybrid: bool | None = None  # None = режим по умолчанию (RAG_LEX_DEFAULT)


def _qdrant_filter(req: SearchRequest) -> dict | None:
    """Ограничение индекса: только разрешённые репозитории + пользовательские фильтры."""
    must: list[dict] = []
    flt = req.filters or {}
    if RAG_REPOS and not flt.get("repo"):
        # Allow-list репозиториев относится только к git-точкам: у внешних
        # коннекторов payload.repo = хост (youtrack.example.com), и голый
        # `repo any RAG_REPOS` молча выбрасывал бы все точки YouTrack/Kiwi
        # из выдачи (замер: filter source=youtrack -> 0 hits).
        must.append({"should": [
            {"key": "repo", "match": {"any": RAG_REPOS}},
            {"must_not": {"key": "source", "match": {"value": "git"}}},
        ]})
    if flt.get("repo"):
        must.append({"key": "repo", "match": {"any": [flt["repo"]] if isinstance(flt["repo"], str) else flt["repo"]}})
    if flt.get("path_prefix"):
        # путь в payload — обычный keyword, поэтому префикс = match(text), а не not keyword-подстрока
        must.append({"key": "path", "match": {"text": flt["path_prefix"]}})
    if flt.get("source"):
        must.append({"key": "source", "match": {"any": [flt["source"]] if isinstance(flt["source"], str) else flt["source"]}})
    if flt.get("kind"):
        must.append({"key": "kind", "match": {"any": [flt["kind"]] if isinstance(flt["kind"], str) else flt["kind"]}})
    if flt.get("max_tokens") is not None:
        # payload-индекс `token_count` (integer) — чанки в окне модели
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
        # Qdrant >= 1.12: POST /collections/{name}/facet с ключом "key"
        # (варианты /facets + facet_name в 1.16.0 дают 404).
        facets = qdrant(f"/collections/{COLLECTION}/facet", "POST",
                        {"key": "repo", "exact": True, "limit": 20})
        out["by_repo"] = {f["value"]: f["count"]
                          for f in facets.get("result", {}).get("hits", [])}
        facets = qdrant(f"/collections/{COLLECTION}/facet", "POST",
                        {"key": "source", "exact": True, "limit": 20})
        out["by_source"] = {f["value"]: f["count"]
                            for f in facets.get("result", {}).get("hits", [])}
    except Exception:
        out["by_repo"] = None  # фацеты не критичны: статус не должен падать из-за них
    lex = {"collection": LEX_COLLECTION, "enabled": lex_available(),
           "points": lex_points_count(), "rrf_k": RRF_K, "lex_weight": LEX_WEIGHT,
           "lex_limit": LEX_LIMIT, "lex_default": LEX_DEFAULT,
           "modifier": hybrid.LEX_MODIFIER}
    out["lexical"] = lex
    out["search"] = {
        "fetch_mult": SEARCH_FETCH_MULT,
        "fetch_min": SEARCH_FETCH_MIN,
        "dedupe": "document",  # один чанк на (repo, path) в Top-K
        "junk_paths": JUNK_PATHS,  # пусто = фильтр мусорных путей выключен
        "rrf_k_dense": RRF_K_DENSE,
        "rrf_k_lex": RRF_K_LEX,
        "path_bonus": PATH_BONUS,
        "path_bonus_cap": PATH_BONUS_CAP,
        "path_bonus_min_terms": PATH_BONUS_MIN_TERMS,
        "path_bonus_title": PATH_BONUS_TITLE,
        # разбор терминов пути: 1 = snake_case/camelCase разбиваются, 0 = целиком
        "path_tokens": hybrid.PATH_TOKEN_MODE,
        "path_ext_stop": int(hybrid.PATH_EXT_STOP_ON),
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
    """Один чанк на документ в Top-K: документ = (repo, path) или id чанка."""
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
    """Дозаполняет текст у точек, пришедших только из lexical-канала.

    В `code_lex` текстов нет (там только sparse-векторы), поэтому лексические
    находки попадали в Top-K пустыми фрагментами: на golden set 14 из 29 выдачи
    приходили без текста, и бюджет токенов их не считал. Один пакетный
    `points/get` дешевле, чем дублировать тексты в lex-коллекции, и оставляет
    инвариант `code_lex` subset `code` по id.

    Возвращает число заполненных точек.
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
        return 0  # тексты не критичны: лучше пустой фрагмент, чем ошибка поиска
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

    # 1) dense-канал: cosine по MiniLM (окно модели 128 токенов, см. probes/)
    vector = list(get_model().embed([req.query]))[0]
    # Выборка берётся с запасом: ниже Top-K сворачивается в «один чанк на
    # документ» (дедуп по repo+path), и узкая выборка после дедупликации даёт
    # меньше документов, чем Top-K. Замер по golden set: 3x -> 8x поднимает
    # MRR, подробнее в eval/. Ширина настраивается без пересборки образа.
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

    # 2) lexical-канал: BM25 по `code_lex`, те же фильтры, те же id чанков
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

    # 3) слияние RRF: скорые шкалы каналов несопоставимы (cosine 0..1 против
    # BM25), поэтому складываем места: rrf = sum w/(k_channel + rank).
    rrf = hybrid.rrf_scores(dense_ids, lex_ids, (RRF_K_DENSE, RRF_K_LEX),
                            (1.0, LEX_WEIGHT))
    for pid, item in by_id.items():
        item["rrf"] = rrf.get(pid, 0.0)

    # 3b) бонус за принадлежность модулю: пересечение терминов запроса с путём
    # (и заголовком) файла как ограниченный сверху множитель RRF-скора. Путь в
    # BM25 не индексируется, dense «свой файл» от чужого не отличает. Выключен
    # при RAG_PATH_BONUS=0 (дефолт). Работает и в dense-only режиме.
    if PATH_BONUS > 0:
        qterms = set(hybrid.tokenize(req.query))
        for item in by_id.values():
            item["rrf"], item["boost"] = hybrid.path_bonus(
                item["rrf"], qterms, item["path"], item["title"],
                weight=PATH_BONUS, cap=PATH_BONUS_CAP,
                min_terms=PATH_BONUS_MIN_TERMS, use_title=PATH_BONUS_TITLE)
    merged = sorted(by_id.values(), key=lambda x: -x["rrf"])
    hybrid_used = bool(lex_ids)

    # 3c) тексты лексических находок: в `code_lex` текстов нет, поэтому до
    # бюджета токенов тянем их одним пакетным points/get из `code`. Иначе в
    # Top-K стоят пустые фрагменты, которые ещё и бюджет не учитывает.
    hydrated = hydrate_texts(by_id)

    # 4) бюджет контекста по реальным BPE-токенам (не символам)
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
            # самый релевантный чанк не влезает целиком — берём префикс до бюджета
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
    }
