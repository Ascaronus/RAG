"""Lexical-канал гибридного поиска: детерминированный BM25-sparse без ML-кода.

Зачем отдельная коллекция (`code_lex`), а не sparse-вектор внутри `code`:
Qdrant 1.16.0 не позволяет добавить sparse-вектор в уже созданную коллекцию.
Проверено на стенде (probes/fmt*-probe.sh, коллекции-зонды `probe_fmt`,
`probe_lex`):

- `PUT /collections/code/indexes` с `type: sparse` -> 400;
- `vectors.create` на существующей коллекции -> 400 `Wrong input: VectorsConfig`;
- `sparse_vectors` на существующей коллекции -> 409 `Collection already exists`;
- upsert точки с неизвестным именем вектора -> `Not existing vector name error`.

Поэтому гибрид аддитивный: `code` (dense) не трогаем, lexical-канал живёт в своей
коллекции с теми же id чанков. Слияние рангов (RRF) считает API: нативный
`fusion`/`prefetch` на этой сборке не работает (prefetch без top-level query ->
`Bad request: A query is needed to merge the prefetches`, а с top-level query
скоры не меняются — проверено probes/fmt3-probe.sh).

Формат запроса в коллекцию с именованным sparse-вектором (проверено на стенде
probes/lex-probe.sh, ответы Qdrant печатались целиком):

    POST /collections/code_lex/points/search
      {"vector": {"name": "sparse", "vector": {"indices": [...], "values": [...]}},
       "limit": N, "filter": {...}, "with_payload": [...]}

Варианты `{"vector": {...}, "using": "sparse"}` -> 400 `data did not match any
variant of untagged enum NamedVectorStruct`; `{"sparse": ...}`, `{"query": ...}`
в `/points/search` -> 400 `missing field vector`. В `/points/query` большинство
форм принимается, НО там modifier не применяется: скор = чистое скалярное
произведение, idf пропадает. Поэтому lexical-канал ходит именно в `/points/search`.

Эмпирически подтверждено на этой сборке (probe_lex):
- `modifier: "idf"` действительно домножает вклад термина: редкий термин (1 точка
  из 4) даёт 1.204 против 0.105 у частого при одинаковом tf; вклады терминов
  складываются (0.105 + 1.204 = 1.309);
- длина документа проходит через значения точки: короткая точка со значением
  1.571 бьёт длинную со 1.080 (1.618 против 1.112), то есть doc-side BM25 работает;
- payload-фильтры (в т.ч. `range` по `token_count`) на sparse-поиске работают;
- конфиг читается как `config.params.sparse_vectors.<name>.modifier` (у sparse-
  коллекции ключ `sparse_vectors`, а не `vectors`).

Алгоритм обязан совпадать в индексаторе и в API бит в бит: словарь BM25 строится
по хэшу термина, поэтому любое расхождение делает lexical-канал мусором. Копия
модуля в `api/` обязательна (образы строятся раздельно), контроль совпадения —
probes/lex-check.sh сравнивает md5 двух копий.
"""
import hashlib
import os
import re

# ID термина = старшие 8 байт sha256(term) mod 2^31: стабильно между процессами
# и запусками (в отличие от встроенного hash() Python, который солится).
TERM_ID_MOD = 2 ** 31

# 2+ символа: одиночные буквы и цифры только размывают словарь.
TOKEN_RE = re.compile(r"\w{2,}", re.UNICODE)

# Параметры BM25. k1/b — классика; REF_LEN фиксирован, а не считается по корпусу:
# чанки ограничены окном модели (<=139 токенов), медиана ~98, поэтому опорная
# длина константа убирает зависимость весов от момента индексации.
K1 = 1.2
B = 0.75
REF_LEN = 96.0

# Имя sparse-вектора в коллекции code_lex.
LEX_VECTOR = "sparse"
# modifier=idf: Qdrant сам домножает вклад термина на его idf по статистике
# коллекции. Значения в точке — чистая tf-составляющая BM25, значения запроса —
# единицы. Так idf не нужно считать на API (а значит, не гонять scroll по всему
# корпусу на 0.4 CPU). На этой сборке допустимы только `none` и `idf`
# (`ScoreF` -> 400 unknown variant, probes/lex-probe.sh).
LEX_MODIFIER = "idf"


def tokenize(text: str) -> list[str]:
    r"""Слова в нижнем регистре (кириллица/латиница/цифры — через \w UNICODE)."""
    return [t.lower() for t in TOKEN_RE.findall(text)]


def terms(text: str) -> list[str]:
    """Униграммы плюс биграммы смежных слов.

    Биграммы держат связки вида `test_login` или «оформить заказ»: без них
    двухсловный запрос распадается на два частотных шума и тащит мусор.
    """
    toks = tokenize(text)
    out = list(toks)
    out += [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
    return out


def term_id(term: str) -> int:
    h = hashlib.sha256(term.encode("utf-8", errors="ignore")).digest()
    return int.from_bytes(h[:8], "big") % TERM_ID_MOD


def tf_map(text: str) -> dict[int, int]:
    """Текст -> {id термина: частота}. Порядок не важен, значения >= 1."""
    counts: dict[int, int] = {}
    for t in terms(text):
        tid = term_id(t)
        counts[tid] = counts.get(tid, 0) + 1
    return counts


def doc_vector(text: str) -> dict:
    """BM25 tf-составляющая документа в формате sparse-вектора Qdrant.

    Значение = tf*(k1+1)/(tf + k1*(1-b+b*dl/REF_LEN)). Длина документа входит
    через значения точки, поэтому удлинённые чанки не выигрывают lexical-канал
    просто за счёт объёма (проверено probes/lex-probe.sh).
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
    """Запрос -> sparse-вектор с единичными весами.

    Единичные веса, а не tf запроса: idf (idf-модификатор коллекции) и tf
    документа уже учитываются, а повтор слова в запросе не должен удваивать
    вклад в скор.
    """
    tf = tf_map(text)
    if not tf:
        return {}
    return {"indices": sorted(tf.keys()), "values": [1.0] * len(tf)}


def lex_collection_body() -> dict:
    """Тело PUT /collections для lexical-коллекции (sparse, modifier=idf)."""
    return {"sparse_vectors": {LEX_VECTOR: {"modifier": LEX_MODIFIER}}}


def lex_sparse(name: str, vec: dict) -> dict:
    """Именованный sparse-вектор в форме, которую принимает /points/search.

    `{"vector": vec, "using": name}` эта сборка отвергает (NamedVectorStruct), а
    /points/query игнорирует modifier=idf — поэтому только именованная структура.
    """
    return {"name": name, "vector": vec}


def lex_search_body(name: str, vec: dict, limit: int, flt: dict | None = None,
                    with_payload=True) -> dict:
    """Готовое тело POST /collections/<lex>/points/search."""
    body = {"vector": lex_sparse(name, vec), "limit": limit}
    if flt:
        body["filter"] = flt
    if with_payload:
        body["with_payload"] = True
    return body


def lex_sparse_params(info: dict) -> dict:
    """Из GET /collections/<name> -> конфиг sparse-векторов ({} если их нет).

    У sparse-коллекции Qdrant кладёт конфиг в `config.params.sparse_vectors`,
    а не в `vectors` (проверено probes/lex-probe.sh).
    """
    params = ((info.get("result") or info).get("config", {})
              .get("params", {})) or {}
    return params.get("sparse_vectors") or {}


def rrf_scores(dense_ids: list[str], lex_ids: list[str], k: int | tuple[int, int] = 60,
               weights: tuple[float, float] = (1.0, 1.0)) -> dict:
    """Reciprocal Rank Fusion: {id: sum w/(k+rank) по каналам}.

    Ранг (место в выдаче), а не скор: у dense-косинуса и BM25 разные шкалы,
    суммировать их нельзя, а ранги сопоставимы. k гасит разницу в топ-рангах.

    weights = (dense, lex). Без веса lexical-канал затапливает dense: его hit
    ранга 1 (1/61 = 0.0164) обходит dense ранга 4 (1/64 = 0.0156), и чистый
    dense-топ вытесняется из выдачи — замерено golden set (regress G-01, G-06,
    G-24 при mrr 0.272 -> 0.223). Вес <1 делает lex дополнением: он поднимает
    документы, которые dense тоже увидел, и остаётся ниже dense-хвоста для
    чисто лексических находок.

    k принимает и пару (k_dense, k_lex): каналы по-разному выглядят у топ-ранга,
    и малая константа у dense (20 вместо 60) поднимает вес dense-топа над
    лексическим голосом. Замер на golden set при wlex=2.0: mrr@5 0.382 -> 0.408
    только за счёт k_dense=20 при k_lex=60.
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
# Бонус за совпадение пути/заголовка документа с запросом (шаг после RRF).
#
# Почему отдельный шаг: BM25 строится по тексту чанка, путь файла в code_lex не
# индексируется. Когда запрос называет модуль («пароль», «заказ», «login»),
# файлы этого модуля релевантнее чужого текста со похожей фразой, и dense этого
# не видит: 17 из 21 промаха golden set — ожидаемый файл есть в выборке, но на
# 9..68 месте dense, а в топ-5 сидит чужой файл.
#
# Формула — множитель к score, а не прибавка: прибавка сравнивается с
# RRF-скором, который сам падает как 1/rank, и на хвостах выборки любая
# константа становится всесильной. Множитель ограничен сверху (cap): pb=2.0 без
# потолка дал +12 кейсов, но и −5 регрессов — совпадение по пути перекрывало
# честное dense-попадание ранга 1..5. С cap=1.0 и порогом в 2 совпадения
# выигрыш сохраняется, регрессов нет (mrr@5 0.246 -> 0.408, hit@5 0.417 -> 0.583).
# ---------------------------------------------------------------------------

# Термин короче 3 символов — шум: api, db, ru есть в пути почти каждого файла.
PATH_TERM_MIN_LEN = 3

# Из заголовка берётся не больше N терминов: у youtrack/kiwi title — длинный
# текст, его хвост раздувает пересечение с запросом.
PATH_TITLE_TERMS = 12

# `\w` не разбивает подчёркивание: путь `qa/rate_limit.py` даёт один термин
# `rate_limit`, и запрос «rate limit login attempts» в него не попадает (кейс
# G-03). Режим 1 (по умолчанию) дополнительно разбирает snake_case и camelCase;
# режим 0 оставляет прежнее поведение.
PATH_TOKEN_MODE = int(os.environ.get("RAG_PATH_TOKENS", "1"))

# Расширения файлов признаком модуля не являются: py/ts/md есть у каждого
# второго файла, и совпадение по ним только портит порядок.
PATH_EXT_STOP = {
    "py", "pyc", "pyo", "pyw", "tsx", "jsx", "mjs", "cjs", "json", "md",
    "yml", "yaml", "toml", "sql", "sh", "ps1", "html", "css", "scss",
    "txt", "lock", "lockb", "cfg", "ini", "xml", "csv", "png", "jpg",
    "jpeg", "svg",
}
PATH_EXT_STOP_ON = os.environ.get("RAG_PATH_EXT_STOP", "1") != "0"

PATH_SEP_RE = re.compile(r"[^0-9A-Za-z\u0400-\u04FF]+")
# Границы camelCase: loginRateLimit -> login, Rate, Limit (и HTTPResponse -> HTTP, Response).
CAMEL_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def tokenize_path(text: str) -> list[str]:
    """Термины пути: целые фрагменты плюс разбор `_` и camelCase."""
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
    """Термины пути (плюс заголовка), по которым судят принадлежность модулю.

    Title участвует, потому что у youtrack/kiwi путь — только идентификатор
    (TB-11), а смысл задачи живёт в заголовке. Замер: с title средний mrr@5
    по сетке конфигураций 0.283 -> 0.352.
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
    """Множитель релевантности за совпадения пути с запросом -> (score, boost).

    Порог min_terms отсекает одиночные совпадения: одно короткое слово вида
    «test» есть у десятков файлов и только портит порядок (замер: min_terms=2
    против 1 поднимает средний mrr@5 0.303 -> 0.330).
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

