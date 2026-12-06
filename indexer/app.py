"""Git Indexer: GitHub -> чанки -> Qdrant. Инкрементально, раз в RAG_POLL_SECONDS.

Модель корректности (см. CHANGE-PLAN.md):
- источник истины — sha256 содержимого файла, а не git-diff; коммит только информирует payload;
- ID чанка контентно-адресованный: uuid5(sha256(text)) — ретрай не плодит дублей;
- порядок намеренный: сначала эмбеддинги и upsert, и только потом удаление старых
  чанков файла. При сбое эмбеддинга файл остаётся в индексе в прошлом состоянии,
  state по нему не обновляется, следующая волна повторит попытку;
- сироты (удалённые файлы, отфильтрованные пути, пропавшие репо) вычищаются sweep'ом
  по state после успешного прогона.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import tiktoken
from fastembed import TextEmbedding

from sources import Doc, Source, create_source, source_names

import hybrid

# Контракт: весь RAG <= 2 CPU суммой; indexer получает 0.3 и один поток BLAS
os.environ.setdefault("OMP_NUM_THREADS", "1")

GITHUB_TOKEN = os.environ.get("GITHUB_TOKEN", "")
RAG_REPOS = [r.strip() for r in os.environ.get("RAG_REPOS", "").split(",") if r.strip()]
POLL_SECONDS = int(os.environ.get("RAG_POLL_SECONDS", "300"))
MAX_FILE_KB = int(os.environ.get("RAG_MAX_FILE_KB", "128"))
QDRANT_URL = os.environ.get("QDRANT_URL", "http://qdrant:6333")
QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY", "")
COLLECTION = os.environ.get("RAG_COLLECTION", "code")
MODEL = os.environ.get("EMBED_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
DIM = int(os.environ.get("EMBED_DIM", "384"))
REPOS_DIR = Path(os.environ.get("RAG_REPOS_DIR", "/repos"))
# Пересоздание коллекции по несовпадению размерности — только по явному согласию.
ALLOW_RECREATE = os.environ.get("RAG_ALLOW_RECREATE", "").strip().lower() in ("1", "true", "yes")

# Реальное окно эмбеддинга — 128 токенов: потолок зашит в truncation.max_length в
# tokenizer.json снапшота модели (models--qdrant--paraphrase-...-onnx-Q) и fastembed
# применяет его через enable_truncation. Хвост чанка за окном в вектор не попадает,
# поэтому чанкуем по окну, а не по байтам. 96 токенов по tiktoken дают запас: по живому
# корпусу отношение токенов модели к tiktoken 0.75..1.20 (медиана 0.98), то есть
# <= 96 tiktoken -> примерно <= 118 токенов модели.
CHUNK_TOKENS = int(os.environ.get("RAG_CHUNK_TOKENS", "96"))
# хвосты короче этого — отдельного смысла не несут, склеиваем с предыдущим чанком
MIN_CHUNK_TOKENS = int(os.environ.get("RAG_MIN_CHUNK_TOKENS", "8"))
# защита от раздувания: один файл не выдаёт больше чанков за проход
# (самый большой файл нашего корпуса, 184 КБ, даёт 185 чанков — лимит выше с запасом)
MAX_CHUNKS_PER_FILE = int(os.environ.get("RAG_MAX_CHUNKS_PER_FILE", "256"))
# смена чанкера инвалидирует state: файлы перечанковываются без смены содержимого
CHUNKER_VERSION = "3-scrub"

# Точный счётчик токенов для бюджета контекста (контракт: 2048 токенов на выдачу).
# o200k_base — мультиязычный BPE (ru/en/sr), кэш BPE зашит в образ (TIKTOKEN_CACHE_DIR).
TOKENIZER_NAME = os.environ.get("RAG_TOKENIZER", "o200k_base")

# Lexical-канал гибрида (этап 6): отдельная sparse-коллекция, потому что Qdrant
# 1.16.0 не даёт добавить sparse-вектор в существующую `code` (см. гибридa notes
# в hybrid.py). Плотный канал при этом не трогается вообще.
LEX_COLLECTION = os.environ.get("RAG_LEX_COLLECTION", "code_lex")
LEX_ENABLED = os.environ.get("RAG_LEX_ENABLED", "1").strip().lower() not in ("0", "false", "no", "")

_encoding = None


def get_encoding():
    global _encoding
    if _encoding is None:
        _encoding = tiktoken.get_encoding(TOKENIZER_NAME)
    return _encoding


def count_tokens(text: str) -> int:
    """Тикены tiktoken (o200k_base) — та же метрика, что и бюджет контекста в API."""
    return len(get_encoding().encode_ordinary(text))

# расширяемые файлы, которые вообще стоит индексировать
CODE_EXTS = {
    ".py", ".js", ".jsx", ".ts", ".tsx", ".java", ".kt", ".go", ".rs", ".c",
    ".h", ".hpp", ".cpp", ".cs", ".rb", ".php", ".scala", ".swift", ".sql",
    ".sh", ".yml", ".yaml", ".toml", ".ini", ".json", ".xml", ".html", ".css",
    ".scss", ".md", ".txt",
}

# --- антиутечка: секреты не попадают в индекс, рабочий код не теряется -------
# Файл отсекается только по пути/имени (явное хранилище секретов). Значение,
# похожее на ключ/пароль/DSN, вычищается на [REDACTED] до чанкования: раньше
# такой чанк (и часто весь файл) молча выбрасывался, из-за чего из индекса
# пропадали рабочие файлы с парольными словами в именах, а проверяющему не было видно ничего.

# блокируются только имена-«хранилища»: password-reset.ts или SECRETS.md - это
# рабочий код и документация, а не файл с ключами
SECRET_WORDS = (
    "secret", "credential", "keystore", "passwd", "passfile", "passphrase",
    "private_key", "private-key", "secret_key", "secret-key", "api_key",
    "apikey", "api-key", "access_key", "access-key", "auth_key", "auth-key",
    "session_secret", "client_secret", "client-secret",
)
SECRET_NAME_RE = re.compile(
    r"^(?:" + "|".join(SECRET_WORDS) + r")(?:s|es)?(?=[0-9_\-]|$)", re.I
)
# пути-конфиги, где секреты живут по умолчанию; .env.example не трогаем
SECRET_PATH_RE = re.compile(
    r"(?:"
    r"(?:^|/)\.env(?!\S*(?:example|sample|template|dist|schema)$)"
    r"|(?:^|/)(?:secrets?|credentials?|keystore)(?:/|$|[._-])"
    r"|(?:^|/)env\.local$"
    r"|(?:^|/)config\.(?:local|secret|private)(?:\.[A-Za-z0-9]+)?$"
    r"|(?:^|/)(?:aws|gcp|sa|account|service)[_-]?credentials?\.json$"
    r"|(?:^|/)id_(?:rsa|ed25519|dsa|ecdsa)(?:\.pub)?$"
    r"|(?:^|/)(?:\.netrc|[A-Za-z]*passwd(?:\.d)?|passfile)$"
    r")",
    re.I,
)
# расширение, а не путь: закрытые ключи и связки ключей
SECRET_PATH_EXTS = (".pem", ".key", ".pfx", ".p12", ".jks", ".asc", ".kdbx")
# документацию не отсекаем по имени: в ней секреты только как плейсхолдеры,
# а описание password-reset/секретов в поиске нужно
DOC_EXTS = (".md", ".rst", ".txt", ".adoc", ".org")

# известные форматы значений и DSN - это секрет независимо от контекста
SECRET_FORMAT_RE = re.compile(
    r"(?:"
    r"(?<![A-Za-z0-9])sk-(?:[A-Za-z0-9_]{1,12}-){0,3}[A-Za-z0-9_]{16,}"
    r"|gh[pousr}]?_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9]{20,}"
    r"|xapp-[A-Za-z0-9]{16,}|xox[baprs]-[A-Za-z0-9_\-]{10,}"
    r"|AKIA[0-9A-Z]{16,}|AIza[0-9A-Za-z_\-]{30,}|ya29\.[A-Za-z0-9_\-]{20,}"
    r"|(?<![A-Za-z0-9])eyJ[A-Za-z0-9_\-]{4,}\.[A-Za-z0-9_\-]{4,}(?:\.[A-Za-z0-9_\-]{4,})?"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----|\bBearer [A-Za-z0-9_\-\.\=]{20,}"
    r"|(?:mongodb\+srv://)?[A-Za-z0-9._%+-]+:[A-Za-z0-9._%+\-]{6,}@"
    r"[A-Za-z0-9.\-]+\.[A-Za-z]{2,}"
    r")"
)
# 5) DSN с паролем внутри (нужен user:pass@, голый redis://host не трогаем):
# postgres://user:pass@host -> postgres://user:[REDACTED]@host, URL остаётся читаемым
SECRET_DSN_RE = re.compile(
    r"((?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis|rediss|amqp|ftp|sftp|"
    r"smtp|smtps|nats)://[^\s'\"`/@]{1,64}:)([^\s'\"`@]{1,128})(@)"
)
# basic auth в командах и документации: curl -u admin:S3cr3t -> curl -u
# admin:[REDACTED]. Значения с $ { } (переменные CI) не трогаем.
SECRET_BASIC_AUTH_RE = re.compile(
    r"(\s-{1,2}u\s+[\"']?)([^\s\"':$]{1,40}):([^\s\"'${}\[\]]{8,})"
)
_SECRET_KEY = (
    r"(?:secret|passwd|password|pwd|token|api[ _]?key|access[_ _]?key"
    r"|private[_ _]?key|client[_ _]?secret|auth[_ _]?key"
    r"|session[_ _]?secret|credential)"
)
# имя-ключ и строка в кавычках: password: "..." / 'token': '...'.
# Кавычка разная (группа 3) - так `token: "a" + "b"` не склеивается в одно.
# Значение должно выглядеть как ключ, а не как человек: цифра, символ или
# длина >= 20. Иначе `"password": "Password"` (подпись формы) терялось.
_SECRETISH = r"(?=[^'\"`\s]{0,300}[0-9$@!%^&*+=~|<>/])"
_NO_VAR = r"(?![$(<%])"
_NO_ENV = (
    r"(?!process\.env|os\.environ|os\.getenv|getenv|params|config|settings"
    r"|secrets|cookie|header|value|input|payload)"
)
SECRET_KEYVAL_QUOTED = re.compile(
    r"(?i)(" + _SECRET_KEY + r")([\s\"']{0,3}[:=][\s\"']{0,2})"
    r"(['\"`])" + _NO_VAR + _SECRETISH + r"(?!\[REDACTED\])([^'\"`\s]{8,})\3"
)
# имя-ключ и «голое» значение: password = <пример-значения>. Без точки внутри
# значения и с обязательной цифрой/символом: parseCookieValue(, creds.password,
# process.env.X и пустые '' в такой шаблон не попадают.
SECRET_KEYVAL_BARE = re.compile(
    r"(?i)(" + _SECRET_KEY + r")([\s\"']{0,3}[:=][\s\"']{0,2})"
    + _NO_ENV + _NO_VAR
    + r"(?=[A-Za-z0-9@#$%^&*+=!~_\-]{8,}(?:[\s,;)\]}]|$))"
    r"(?=[A-Za-z0-9@#$%^&*+=!~_\-]*[0-9@#$%^&*])"
    r"([A-Za-z0-9@#$%^&*+=!~_\-]{8,})"
)
# заведомо не секрет: заглушка из документации или примера
PLACEHOLDER_RE = re.compile(
    r"(?ix)^(?:x{3,}|<[^>]*>|\.{2,}|REDACTED|CHANGE_?ME|REPLACE\w*|your[_\-]?\w*|TODO|TBD"
    r"|null|undefined|none|false|true|0+|place-?holder|example\w*|dummy\w*"
    r"|sample\w*|test\w*|default\w*|\$\{?\w+\}?|%\w*|__\w+__)$"
)


def is_secret_path(path: str) -> bool:
    """Путь/имя похоже на файл с секретами (документацию не трогаем)."""
    p = path.lower()
    if p.endswith(DOC_EXTS):
        return False
    if SECRET_PATH_RE.search(p):
        return True
    if p.endswith(SECRET_PATH_EXTS):
        return True
    return bool(SECRET_NAME_RE.search(Path(p).stem))


def scrub_secrets(text: str) -> tuple[str, int]:
    """Секретоподобные значения -> [REDACTED]. Возвращает (текст, число замен).

    Файл остаётся в поиске, ключ - нет. Пустые строки и заглушки документаций
    ('', 'changeme', '<токен>') не считаются: они и так не секреты.
    """
    n = 0

    def _fmt(m: re.Match) -> str:
        nonlocal n
        n += 1
        return "[REDACTED]"

    def _quoted(m: re.Match) -> str:
        nonlocal n
        if PLACEHOLDER_RE.fullmatch(m.group(4)):
            return m.group(0)
        n += 1
        return m.group(1) + m.group(2) + m.group(3) + "[REDACTED]" + m.group(3)

    def _bare(m: re.Match) -> str:
        nonlocal n
        if PLACEHOLDER_RE.fullmatch(m.group(3)):
            return m.group(0)
        n += 1
        return m.group(1) + m.group(2) + "[REDACTED]"

    def _basic(m: re.Match) -> str:
        nonlocal n
        if PLACEHOLDER_RE.fullmatch(m.group(3)):
            return m.group(0)
        n += 1
        return m.group(1) + m.group(2) + ":[REDACTED]"

    def _dsn(m: re.Match) -> str:
        nonlocal n
        if PLACEHOLDER_RE.fullmatch(m.group(2)):
            return m.group(0)
        n += 1
        return m.group(1) + "[REDACTED]" + m.group(3)

    out = SECRET_BASIC_AUTH_RE.sub(_basic, text)
    out = SECRET_DSN_RE.sub(_dsn, out)
    out = SECRET_FORMAT_RE.sub(_fmt, out)
    out = SECRET_KEYVAL_QUOTED.sub(_quoted, out)
    out = SECRET_KEYVAL_BARE.sub(_bare, out)
    return out, n


def qdrant(path: str, method: str = "GET", body: dict | None = None):
    req = urllib.request.Request(
        f"{QDRANT_URL}{path}",
        method=method,
        data=json.dumps(body).encode() if body is not None else None,
        headers={
            "Content-Type": "application/json",
            **({"api-key": QDRANT_API_KEY} if QDRANT_API_KEY else {}),
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            raw = r.read().decode()
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as e:
        detail = e.read().decode(errors="replace")[:2000]
        raise RuntimeError(f"{method} {path}: HTTP {e.code}: {detail}") from None


def ensure_collection():
    """Создаёт коллекцию; при несовпадении размерности НЕ роняет данные молча."""
    try:
        info = qdrant(f"/collections/{COLLECTION}")["result"]
        vectors_cfg = (info.get("config", {}).get("params", {}) or {}).get("vectors") or {}
        size = vectors_cfg.get("size") if isinstance(vectors_cfg, dict) else None
        if size is not None and size != DIM:
            if not ALLOW_RECREATE:
                sys.exit(
                    f"collection {COLLECTION}: dim {size} != {DIM}. Это удалило бы весь индекс. "
                    "Сделайте снапшот и запустите с RAG_ALLOW_RECREATE=true, если пересоздание согласовано."
                )
            snap = qdrant(f"/collections/{COLLECTION}/snapshots", "POST")
            print(f"snapshot перед пересозданием: {snap.get('result', {}).get('name', 'n/a')}", flush=True)
            qdrant(f"/collections/{COLLECTION}", "DELETE")
        else:
            # коллекция уже есть — всё равно доводим payload-индексы (идемпотентно)
            index_payload_fields()
            return
    except RuntimeError as e:
        if "HTTP 404" not in str(e):
            raise
    qdrant(
        f"/collections/{COLLECTION}",
        "PUT",
        {"vectors": {"size": DIM, "distance": "Cosine"}},
    )
    index_payload_fields()


def index_payload_fields():
    """Payload-индексы по контракту; PUT идемпотентен — можно гонять каждый цикл."""
    for field, ftype in (
        ("repo", "keyword"), ("path", "keyword"), ("commit", "keyword"),
        ("kind", "keyword"), ("source", "keyword"), ("url", "keyword"),
        # внешние источники (этап 4): space — проект/категория, hash — sha256 чанка
        ("space", "keyword"), ("hash", "keyword"),
        ("token_count", "integer"),
        ("text", "text"),
    ):
        qdrant(
            f"/collections/{COLLECTION}/index",
            "PUT",
            {"field_name": field, "field_type": ftype},
        )


# --- lexical-канал гибридного поиска (этап 6) ---------------------------------
# Отдельная sparse-коллекция, а не sparse-вектор в `code`: Qdrant 1.16.0 не даёт
# добавить sparse-вектор в существующую коллекцию, а пересоздание `code` нарушило бы
# контракт «только аддитивные операции». Всё здесь аддитивно: `code` не меняется,
# при любой неполадке sparse-канала он выключается и индексация идёт как раньше.
LEX_MIRROR_KEYS = ("kind", "source", "repo", "space", "path", "url", "commit", "title", "chunk",
                   "token_count")
LEX_FILTER_FIELDS = (
    ("kind", "keyword"), ("source", "keyword"), ("repo", "keyword"),
    ("commit", "keyword"), ("space", "keyword"), ("path", "keyword"),
    ("token_count", "integer"),
)

_lex_state = "unknown"  # unknown -> ok | off
_lex_baseline: tuple[int, int] | None = None  # (dense, lex) после последней полной сверки


def lex_collection_config_ok() -> bool:
    """Имя sparse-вектора в существующей коллекции должно совпадать с нашим."""
    try:
        sparse = hybrid.lex_sparse_params(qdrant(f"/collections/{LEX_COLLECTION}"))
    except Exception:
        return True  # форму конфига этой сборки не читаем — не глушим канал на всякий случай
    if not sparse:
        print(f"[lex] в {LEX_COLLECTION} нет sparse-вектора — канал выключен", flush=True)
        return False
    if hybrid.LEX_VECTOR not in sparse:
        print(f"[lex] sparse-вектор называется не {hybrid.LEX_VECTOR!r} ({list(sparse)}) "
              f"— канал выключен", flush=True)
        return False
    modifier = (sparse.get(hybrid.LEX_VECTOR) or {}).get("modifier")
    if modifier != hybrid.LEX_MODIFIER:
        # idf даёт Qdrant; без него ранжирование хуже, но остаётся валидным
        print(f"[lex] modifier={modifier!r}, ожидаем {hybrid.LEX_MODIFIER!r} — "
              f"lexical-канал будет без idf", flush=True)
    return True


def ensure_lex_collection() -> bool:
    """Создаёт sparse-коллекцию (только если её нет) и готовит payload-индексы."""
    global _lex_state
    if not LEX_ENABLED:
        _lex_state = "off"
        return False
    if _lex_state == "ok":
        return True
    try:
        qdrant(f"/collections/{LEX_COLLECTION}")
    except RuntimeError as e:
        if "HTTP 404" not in str(e):
            print(f"[lex] {LEX_COLLECTION} не читается: {e} — канал выключен", flush=True)
            _lex_state = "off"
            return False
        try:
            qdrant(f"/collections/{LEX_COLLECTION}", "PUT", hybrid.lex_collection_body())
            print(f"[lex] создана sparse-коллекция {LEX_COLLECTION} "
                  f"(modifier={hybrid.LEX_MODIFIER})", flush=True)
        except RuntimeError as ce:
            print(f"[lex] не удалось создать {LEX_COLLECTION}: {ce} — канал выключен", flush=True)
            _lex_state = "off"
            return False
    if not lex_collection_config_ok():
        _lex_state = "off"
        return False
    for field, ftype in LEX_FILTER_FIELDS:
        try:
            qdrant(f"/collections/{LEX_COLLECTION}/index", "PUT",
                   {"field_name": field, "field_type": ftype})
        except RuntimeError as e:
            # без индекса фильтр работает, просто медленнее
            print(f"[lex] payload-индекс {field}: {e}", flush=True)
    _lex_state = "ok"
    return True


def lex_mirror_points(points: list[dict]) -> list[dict]:
    """Точки плотного канала -> sparse-точки с теми же id и срезом payload.

    Тот же id — смысл гибрида: API сливает каналы по id (RRF), отдельный дедуп
    не нужен. `text` в lexical-коллекцию не пишем: он весит вдвое больше самих
    весов, а за текстом API идёт в плотный канал.
    """
    mirror = []
    for p in points:
        pl = p.get("payload") or {}
        vec = hybrid.doc_vector(pl.get("text", ""))
        if not vec:
            continue
        mirror.append({
            "id": p["id"],
            "vector": {hybrid.LEX_VECTOR: vec},
            "payload": {k: pl[k] for k in LEX_MIRROR_KEYS if k in pl},
        })
    return mirror


def lex_upsert(points: list[dict]):
    if not ensure_lex_collection():
        return
    mirror = lex_mirror_points(points)
    if mirror:
        qdrant(f"/collections/{LEX_COLLECTION}/points", "PUT", {"points": mirror})


def upsert_points(points: list[dict]):
    """Плотный канал — источник истины: его сбой прекращает запись файла.

    Сбой lexical-канала не считаем: без него поиск остаётся полностью рабочим,
    просто без второго канала, и достроится при сверке.
    """
    qdrant(f"/collections/{COLLECTION}/points", "PUT", {"points": points})
    try:
        lex_upsert(points)
    except Exception as e:
        print(f"[lex] upsert пропущен (плотный канал цел): {str(e)[:200]}", flush=True)


def lex_delete_ids(ids: list[str]):
    if _lex_state != "ok" or not ids:
        return
    for start in range(0, len(ids), 256):
        try:
            qdrant(f"/collections/{LEX_COLLECTION}/points/delete",
                   "POST", {"points": ids[start:start + 256]})
        except Exception as e:
            print(f"[lex] delete пропущен: {str(e)[:200]}", flush=True)


def collection_points_count(name: str) -> int | None:
    try:
        return int(qdrant(f"/collections/{name}")["result"].get("points_count", 0))
    except Exception:
        return None


def lex_rebuild():
    """Достраивает lexical-канал из плотного: текст лежит в payload, эмбеддинги не нужны.

    Заодно вычищает сирот — точки sparse-канала, у которых нет пары в плотном.
    Операция аддитивна к `code`: читает её и никогда не пишет в неё.
    """
    made, seen, offset = 0, 0, None
    known: set[str] = set()
    while True:
        body: dict = {"limit": 64, "with_payload": True}
        if offset:
            body["offset"] = offset
        res = qdrant(f"/collections/{COLLECTION}/points/scroll", "POST", body).get("result", {})
        page = res.get("points", [])
        seen += len(page)
        known.update(p["id"] for p in page)
        mirror = lex_mirror_points(page)
        if mirror:
            qdrant(f"/collections/{LEX_COLLECTION}/points", "PUT", {"points": mirror})
            made += len(mirror)
        offset = res.get("next_page_offset")
        if not offset:
            break
    # чанки без слов остаются без sparse-вектора: это легальный разрыв каналов
    if seen - made:
        print(f"[lex] чанков без слов (в lexical-канал не пишутся): {seen - made}", flush=True)
    stale, offset = [], None
    while True:
        body = {"limit": 256, "with_payload": False}
        if offset:
            body["offset"] = offset
        res = qdrant(f"/collections/{LEX_COLLECTION}/points/scroll", "POST", body).get("result", {})
        for p in res.get("points", []):
            if p["id"] not in known:
                stale.append(p["id"])
        offset = res.get("next_page_offset")
        if not offset:
            break
    for start in range(0, len(stale), 256):
        qdrant(f"/collections/{LEX_COLLECTION}/points/delete",
               "POST", {"points": stale[start:start + 256]})
    print(f"[lex] перестроено {made} точек, сирот удалено {len(stale)}", flush=True)


def lex_reconcile():
    """Сверка каналов по инварианту `code_lex ⊆ code`.

    Равенство счётчиков — неверный критерий: у чанка без слов нет sparse-вектора,
    поэтому lexical-канал легально меньше плотного, и равенство ловило бы вечное
    «расхождение». Считаем разрыв `dense - lex` и бьём тревогу только если он вырос
    относительно эталона, снятого сразу после полной перестройки (значит плотный
    канал уехал вперёд — записи в sparse-канал терялись), или если lexical-канал
    стал больше плотного (в нём появились сироты без пары).

    Scroll'ить оба канала каждый цикл дороже для лимита 0.4 CPU, чем два запроса
    счётчиков: расхождение — редкое событие, а обычный путь пишет оба канала сразу.
    """
    global _lex_baseline
    if not ensure_lex_collection():
        return
    dense = collection_points_count(COLLECTION)
    lex = collection_points_count(LEX_COLLECTION)
    if dense is None or lex is None:
        return
    if _lex_baseline is not None:
        gap = dense - lex
        base = _lex_baseline[0] - _lex_baseline[1]
        if 0 <= gap <= base:
            return
        why = "сироты в lexical-канале" if gap < 0 else f"отставание {gap - base} точек"
    else:
        why = "первая сверка"
    print(f"[lex] dense={dense}, lex={lex} ({why}) — сверяем lexical-канал", flush=True)
    lex_rebuild()
    _lex_baseline = (collection_points_count(COLLECTION), collection_points_count(LEX_COLLECTION))


def git(repo_dir: Path, *args: str) -> str:
    r = subprocess.run(
        ["git", *args], cwd=repo_dir, capture_output=True, text=True, timeout=600
    )
    if r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {r.stderr.strip()[:500]}")
    return r.stdout.strip()


def repo_url(slug: str) -> str:
    return f"https://x-access-token:{GITHUB_TOKEN}@github.com/{slug}.git"


def sync_repo(slug: str) -> tuple[str, str]:
    """Клонирует или подтягивает репо. Возвращает (ветка, commit)."""
    repo_dir = REPOS_DIR / slug.replace("/", "__")
    if not (repo_dir / ".git").exists():
        repo_dir.mkdir(parents=True, exist_ok=True)
        git(repo_dir.parent, "clone", "--depth", "50", repo_url(slug), str(repo_dir))
    else:
        git(repo_dir, "remote", "set-url", "origin", repo_url(slug))
        git(repo_dir, "fetch", "--depth", "50", "origin")
        branch = git(repo_dir, "rev-parse", "--abbrev-ref", "HEAD")
        git(repo_dir, "reset", "--hard", f"origin/{branch}")
    branch = git(repo_dir, "rev-parse", "--abbrev-ref", "HEAD")
    commit = git(repo_dir, "rev-parse", "HEAD")
    return branch, commit


def indexable(rel: str) -> bool:
    low = rel.lower()
    if any(seg in low for seg in ("/node_modules/", "/.git/", "/dist/", "/build/", "/__pycache__/")):
        return False
    ext = "." + low.rsplit("/", 1)[-1].rsplit(".", 1)[-1] if "." in low.rsplit("/", 1)[-1] else ""
    return ext in CODE_EXTS and not is_secret_path(rel)


def read_file_chunks(repo_dir: Path, rel: str):
    """Файл -> (sha256 байт, чанки в окно эмбеддинга с границами по строкам)."""
    fp = repo_dir / rel
    try:
        raw = fp.read_bytes()
        if len(raw) > MAX_FILE_KB * 1024:
            return None, []
        text = raw.decode("utf-8", errors="ignore")
    except OSError:
        return None, []
    text, scrubbed = scrub_secrets(text)
    if scrubbed:
        # не молчим: файл индексируется, но в нём нашли секретоподобное значение
        print(f"[secret-scrub] {rel}: {scrubbed} значений заменено на [REDACTED]",
              flush=True)
    if not text.strip():
        return None, []
    return hashlib.sha256(raw).hexdigest(), chunk_text(text, rel)


def chunk_text(text: str, label: str = "") -> list[str]:
    """Общий чанкер под окно эмбеддинга — один для git и внешних источников.

    Границы по строкам, размер по токенам (CHUNK_TOKENS), а не по байтам: модель
    видит только первые 128 токенов входа, поэтому чанк больше окна теряет хвост
    из вектора. Строка длиннее окна режется по словам; хвост короче
    MIN_CHUNK_TOKENS приклеивается к предыдущему чанку, чтобы из обрывков не
    получалось отдельных эмбеддингов. Больше MAX_CHUNKS_PER_FILE чанков не отдаём:
    хвост сверх лимита в индекс не попадает, о этом пишем.
    """
    chunks: list[str] = []
    buf: list[str] = []
    size = 0
    for ln in text.splitlines(keepends=True):
        n = count_tokens(ln)
        if n > CHUNK_TOKENS:
            if buf:
                chunks.append("".join(buf))
                buf, size = [], 0
            chunks.extend(split_long_line(ln))
        elif buf and size + n > CHUNK_TOKENS:
            chunks.append("".join(buf))
            buf, size = [ln], n
        else:
            buf.append(ln)
            size += n
    if buf:
        chunks.append("".join(buf))

    merged: list[str] = []
    for c in chunks:
        if merged and count_tokens(c) < MIN_CHUNK_TOKENS:
            merged[-1] += c
        else:
            merged.append(c)
    if len(merged) > MAX_CHUNKS_PER_FILE:
        print(
            f"чанкер: {label or 'документ'} обрезан с {len(merged)} до {MAX_CHUNKS_PER_FILE} чанков"
            " — хвост файла в индекс не попал",
            flush=True,
        )
        merged = merged[:MAX_CHUNKS_PER_FILE]
    return merged


def split_long_line(line: str) -> list[str]:
    """Строка длиннее окна -> куски по словам в пределах CHUNK_TOKENS."""
    out: list[str] = []
    buf: list[str] = []
    size = 0
    for word in re.findall(r"\S+\s*", line):
        n = count_tokens(word)
        if buf and size + n > CHUNK_TOKENS:
            out.append("".join(buf))
            buf, size = [word], n
        else:
            buf.append(word)
            size += n
    if buf:
        out.append("".join(buf))
    return out


def chunk_point_id(text: str) -> str:
    """Контентно-адресованный ID: один и тот же текст даёт одну и ту же точку."""
    h = hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"chunk:{h}"))


def delete_ids(ids: list[str]):
    for start in range(0, len(ids), 256):
        batch = ids[start:start + 256]
        qdrant(
            f"/collections/{COLLECTION}/points/delete",
            "POST",
            {"points": batch},
        )
        # те же id в lexical-канале: иначе в sparse-коллекции останутся мёртвые точки
        lex_delete_ids(batch)


def index_file(model: TextEmbedding, slug: str, commit: str, rel: str, repo_dir: Path) -> list[str]:
    """Эмбеддинг ВСЕХ чанков -> upsert -> только потом удаление старых ID.

    Возвращает новые ID; исключение означает «ничего не тронуто в state»,
    старые точки файла остаются в индексе.
    """
    fhash, chunks = read_file_chunks(repo_dir, rel)
    if fhash is None:
        return []
    prepared = []  # (id, text, vector, tokens)
    enc = get_encoding()
    for start in range(0, len(chunks), 8):
        batch = chunks[start:start + 8]
        vectors = list(model.embed(batch))
        for vec, txt in zip(vectors, batch):
            vec = [float(x) for x in vec]
            if len(vec) != DIM:
                raise RuntimeError(f"вектор {len(vec)} != EMBED_DIM {DIM} — модель и конфиг разъехались")
            prepared.append((chunk_point_id(txt), txt, vec, len(enc.encode_ordinary(txt))))
    # эмбеддинги удалось получить все — можно писать
    for start in range(0, len(prepared), 8):
        points = [
            {
                "id": pid,
                "vector": vec,
                "payload": {
                    "kind": "code",
                    "source": "git",
                    "repo": slug,
                    "path": rel,
                    "url": f"https://github.com/{slug}/blob/{commit}/{rel}",
                    "commit": commit,
                    "hash": hashlib.sha256(txt.encode("utf-8", errors="ignore")).hexdigest(),
                    "chunk": i,
                    "title": rel,
                    "text": txt[:8000],
                    # число токенов в сохраняемом тексте — по нему API считает бюджет
                    "token_count": len(enc.encode_ordinary(txt[:8000])),
                },
            }
            for i, (pid, txt, vec, _tc) in enumerate(prepared[start:start + 8], start=start)
        ]
        upsert_points(points)
    return [pid for pid, _, _, _ in prepared]


def sweep_orphans(slug: str, expected_ids: set[str], source: str = ""):
    """Удаляет точки репо, которых нет в state (удалённые файлы, секреты, сброс фильтров).

    source — дополнительный фильтр payload.source: у внешних источников slug может
    совпадать (youtrack и youtrack-att — один хост), без этого фильтра sweep одного
    источника сносил бы точки другого. У git-точек source всегда "git" — фильтр не нужен.
    """
    must = [{"key": "repo", "match": {"value": slug}}]
    if source:
        must.append({"key": "source", "match": {"value": source}})
    stale, offset = [], None
    while True:
        body = {
            "filter": {"must": must},
            "limit": 256,
            "with_payload": False,
        }
        if offset:
            body["offset"] = offset
        res = qdrant(f"/collections/{COLLECTION}/points/scroll", "POST", body).get("result", {})
        for p in res.get("points", []):
            if p["id"] not in expected_ids:
                stale.append(p["id"])
        offset = res.get("next_page_offset")
        if not offset:
            break
    if stale:
        print(f"[{slug}] sweep: удаляем {len(stale)} сирот", flush=True)
        delete_ids(stale)


def load_state() -> dict:
    sp = REPOS_DIR / "state.json"
    if sp.exists():
        try:
            return json.loads(sp.read_text())
        except json.JSONDecodeError:
            print("state.json повреждён — начинаем с чистого state (sweep его восстановит)", flush=True)
            return {}
    return {}


def save_state(state: dict):
    sp = REPOS_DIR / "state.json"
    tmp = sp.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2))
    tmp.replace(sp)


def sync_repo_index(model: TextEmbedding, state: dict, slug: str):
    repo_dir = REPOS_DIR / slug.replace("/", "__")
    try:
        _, commit = sync_repo(slug)
    except Exception as e:
        print(f"[{slug}] git: {e}", flush=True)
        return
    st = state.setdefault(slug, {"commit": "", "files": {}, "failed": {}, "stats": {}})
    prev_files = st.get("files", {})

    # обход всего дерева по хэшу содержимого — git-diff больше не источник истины
    tracked: dict[str, str] = {}
    for rel in git(repo_dir, "ls-files").splitlines():
        if not indexable(rel):
            continue
        fp = repo_dir / rel
        try:
            if fp.stat().st_size > MAX_FILE_KB * 1024:
                continue
            tracked[rel] = hashlib.sha256(fp.read_bytes()).hexdigest()
        except OSError:
            continue

    stale_files = [p for p in prev_files if p not in tracked]
    # источник истины — хэш содержимого плюс версия чанкера: сменился чанкер,
    # содержимое то же, а чанки другие, поэтому файл снова считается changed
    changed = [
        p
        for p, h in tracked.items()
        if prev_files.get(p, {}).get("hash") != h
        or prev_files.get(p, {}).get("chunker") != CHUNKER_VERSION
    ]
    if st.get("commit") == commit and not stale_files and not changed:
        return
    print(
        f"[{slug}] commit {commit[:8]}: файлов {len(tracked)}, переиндексация {len(changed)}, "
        f"удаление {len(stale_files)}",
        flush=True,
    )

    done = 0
    for p in changed:
        try:
            new_ids = index_file(model, slug, commit, p, repo_dir)
        except Exception as e:
            failed = st.setdefault("failed", {})
            rec = failed.setdefault(p, {"count": 0})
            rec["count"] += 1
            rec["last_error"] = str(e)[:300]
            print(f"[{slug}] {p}: сбой #{rec['count']} (старые точки целы): {e}", flush=True)
            save_state(state)
            continue
        old_ids = prev_files.get(p, {}).get("ids", [])
        dropped = [i for i in old_ids if i not in set(new_ids)]
        if dropped:
            delete_ids(dropped)
        st["files"][p] = {
            "hash": tracked[p],
            "chunker": CHUNKER_VERSION,
            "chunks": len(new_ids),
            "ids": new_ids,
        }
        st.get("failed", {}).pop(p, None)
        # прогресс пишем пачками: цикл перечанковки длинный, перезапуск контейнера
        # не должен обнулять уже сделанное. Считаем обработанные в этом цикле файлы:
        # len(st["files"]) при уже загруженном state константа и % никогда не даёт 0
        done += 1
        if done % 25 == 0:
            save_state(state)
            print(f"[{slug}] прогресс {done}/{len(changed)}", flush=True)

    # удалённые/переставшие быть индексируемыми файлы: точки чистим после основной волны
    for p in stale_files:
        delete_ids(prev_files[p].get("ids", []))
        st["files"].pop(p, None)

    expected = {i for f in st["files"].values() for i in f.get("ids", [])}
    sweep_orphans(slug, expected)

    st["commit"] = commit  # информационно: сбой файла на корректность не влияет
    st["stats"] = {
        "documents": len(st["files"]),
        "chunks": sum(f.get("chunks", 0) for f in st["files"].values()),
        "skipped_unchanged": len(tracked) - len(changed),
        "failed_files": len(st.get("failed", {})),
    }
    save_state(state)


def index_document(model: TextEmbedding, src: Source, doc: Doc) -> list[str]:
    """Внешний документ -> чанки -> эмбеддинги батчами по 8 -> upsert.

    Порядок как у git: сначала все эмбеддинги, потом запись; исключение значит
    «в индексе ничего не тронуто», старые точки документа остаются.
    """
    # Секреты скрабим до чанкования — как на git-пути: страницы внешнего сайта
    # и карточки трекеров могут содержать секретоподобные значения (DSN, ключи,
    # curl -u). Хэш в state.json считается от исходного текста — тот же паттерн,
    # что у read_file_chunks: смена скрабера не требует перемолки корпуса.
    text, scrubbed = scrub_secrets(doc.text)
    if scrubbed:
        print(f"[secret-scrub] {src.name}:{doc.id}: {scrubbed} значений заменено на [REDACTED]", flush=True)
    chunks = chunk_text(text, f"{src.name}:{doc.id}")
    prepared = []  # (id, text, vector, tokens)
    enc = get_encoding()
    for start in range(0, len(chunks), 8):
        batch = chunks[start:start + 8]
        vectors = list(model.embed(batch))
        for vec, txt in zip(vectors, batch):
            vec = [float(x) for x in vec]
            if len(vec) != DIM:
                raise RuntimeError(f"вектор {len(vec)} != EMBED_DIM {DIM} — модель и конфиг разъехались")
            prepared.append((chunk_point_id(txt), txt, vec, len(enc.encode_ordinary(txt))))
    for start in range(0, len(prepared), 8):
        points = [
            {
                "id": pid,
                "vector": vec,
                "payload": {
                    "kind": doc.kind,
                    "source": src.name,
                    # repo сохранён ради совместимости фильтра: для внешних — slug источника
                    "repo": src.slug,
                    "space": doc.space,
                    "path": doc.id,
                    "url": doc.url,
                    "commit": "",  # у внешних источников коммита нет
                    "hash": hashlib.sha256(txt.encode("utf-8", errors="ignore")).hexdigest(),
                    "chunk": i,
                    "title": doc.title[:2000],
                    "text": txt[:8000],
                    "token_count": len(enc.encode_ordinary(txt[:8000])),
                    "meta": doc.meta,
                },
            }
            for i, (pid, txt, vec, _tc) in enumerate(prepared[start:start + 8], start=start)
        ]
        upsert_points(points)
    return [pid for pid, _, _, _ in prepared]


def sync_source_index(model: TextEmbedding, state: dict, src: Source):
    """Один внешний источник за цикл: sync -> documents -> embed/upsert -> prune.

    Схема как у git: sha256 содержимого документа, embed -> upsert -> delete;
    удалений пропавших документов нет, пока обход документов не завершён успешно
    (обороть ошибка сети в середине — точки целы, state по ним не трогается).
    """
    key = f"{src.name}:{src.slug}"
    try:
        src.sync()
    except Exception as e:
        print(f"[{key}] sync failed (пропускаем источник в этом цикле): {e}", flush=True)
        return
    st = state.setdefault(key, {"commit": "", "files": {}, "failed": {}, "stats": {}})
    prev_files = st.get("files", {})

    seen: set[str] = set()
    skipped = 0
    complete = False
    try:
        for doc in src.documents():
            seen.add(doc.id)
            dhash = hashlib.sha256(doc.text.encode("utf-8", errors="ignore")).hexdigest()
            prev = prev_files.get(doc.id, {})
            if prev.get("hash") == dhash and prev.get("chunker") == CHUNKER_VERSION:
                skipped += 1
                continue
            try:
                new_ids = index_document(model, src, doc)
            except Exception as e:
                failed = st.setdefault("failed", {})
                rec = failed.setdefault(doc.id, {"count": 0})
                rec["count"] += 1
                rec["last_error"] = str(e)[:300]
                print(f"[{key}] {doc.id}: сбой #{rec['count']} (старые точки целы): {e}", flush=True)
                save_state(state)
                continue
            old_ids = prev_files.get(doc.id, {}).get("ids", [])
            dropped = [i for i in old_ids if i not in set(new_ids)]
            if dropped:
                delete_ids(dropped)
            st["files"][doc.id] = {
                "hash": dhash,
                "chunker": CHUNKER_VERSION,
                "chunks": len(new_ids),
                "ids": new_ids,
            }
            st.get("failed", {}).pop(doc.id, None)
        complete = True
    except Exception as e:
        print(f"[{key}] documents() оборвался: {e} — prune и sweep в этом цикле не делаем", flush=True)

    if complete:
        # пропавшие документы (закрыли/удалили в источнике) — чистим после основной волны
        for p in [p for p in prev_files if p not in seen]:
            delete_ids(prev_files[p].get("ids", []))
            st["files"].pop(p, None)
        expected = {i for f in st["files"].values() for i in f.get("ids", [])}
        sweep_orphans(src.slug, expected, src.name)

    st["stats"] = {
        "documents": len(st["files"]),
        "chunks": sum(f.get("chunks", 0) for f in st["files"].values()),
        "skipped_unchanged": skipped,
        "failed": len(st.get("failed", {})),
    }
    save_state(state)


def sync_external(model: TextEmbedding, state: dict):
    """Внешние источники из реестра; нет env-кредов — create_source вернёт None."""
    enabled = []
    for name in source_names():
        try:
            src = create_source(name, os.environ)
        except Exception as e:
            print(f"[{name}] не создан: {e}", flush=True)
            continue
        if src is None:
            continue  # гейт: кредов нет — источника нет
        enabled.append(src)
        try:
            sync_source_index(model, state, src)
        except Exception as e:
            print(f"[{src.name}:{src.slug}] cycle error: {e}", flush=True)
    # источники, которые выключили (убрали env): вычищаем их точки из индекса
    active = {f"{s.name}:{s.slug}" for s in enabled}
    for key in [k for k in list(state) if ":" in k and k not in active]:
        try:
            name, slug = key.split(":", 1)
            sweep_orphans(slug, set(), name)
            state.pop(key, None)
            save_state(state)
        except Exception as e:
            print(f"[{key}] drop error: {e}", flush=True)


def sync_all(model: TextEmbedding, state: dict):
    ensure_lex_collection()
    for slug in RAG_REPOS:
        try:
            sync_repo_index(model, state, slug)
        except Exception as e:
            print(f"[{slug}] cycle error: {e}", flush=True)
    sync_external(model, state)
    # репо, которые убрали из RAG_REPOS: вычищаем их точки из индекса
    for slug in [s for s in list(state) if ":" not in s and s not in RAG_REPOS]:
        try:
            sweep_orphans(slug, set())
            state.pop(slug, None)
            save_state(state)
        except Exception as e:
            print(f"[{slug}] drop error: {e}", flush=True)
    try:
        lex_reconcile()
    except Exception as e:
        print(f"[lex] сверка каналов не удалась (плотный канал цел): {str(e)[:200]}", flush=True)


def main():
    print(f"indexer start: repos={RAG_REPOS} model={MODEL} sources={source_names()}", flush=True)
    for _ in range(60):
        try:
            ensure_collection()
            break
        except Exception as e:
            print(f"qdrant wait: {e}", flush=True)
            time.sleep(5)
    else:
        sys.exit("Qdrant недоступен")
    model = TextEmbedding(MODEL)
    print("model loaded", flush=True)
    state = load_state()
    while True:
        try:
            sync_all(model, state)
        except Exception as e:
            print(f"cycle error: {e}", flush=True)
        time.sleep(POLL_SECONDS)


if __name__ == "__main__":
    main()
