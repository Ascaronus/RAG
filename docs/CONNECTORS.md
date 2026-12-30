[← Документация](README.md)

# Собственные коннекторы

Коннектор (source) — адаптер к внешней системе: он загружает данные за цикл и
возвращает готовые документы. Всё остальное — чанкинг, эмбеддинги, дедупликация,
состояние, инкрементальность, очистка сирот, журнал событий — **общее для всех
источников** и лежит на стороне индексатора. Добавление своего источника — это
один Python-файл в `rag/indexer/sources/` с декоратором регистрации; поисковое
ядро и контракт API при этом не меняются.

Список готовых источников и их переменные — в [SOURCES.md](SOURCES.md);
переменные окружения — в [CONFIGURATION.md](CONFIGURATION.md); как источник
выглядит глазами агента (поля `source`/`repo`/`path`) — в [AGENTS.md](AGENTS.md).
Источник истины — код: [`rag/indexer/sources/base.py`](../rag/indexer/sources/base.py),
[`registry.py`](../rag/indexer/sources/registry.py), [`sync.py`](../rag/indexer/sync.py),
[`indexing.py`](../rag/indexer/indexing.py).

## Архитектура

```mermaid
flowchart TD
    S[rag/indexer/sources/__init__.py<br/>импорты = регистрация] --> R[registry.py<br/>_REGISTRY: name -> factory]
    R --> C["create_source(name, env)"]
    C -- "нет учётных данных" --> N[None: источник в этом<br/>цикле не существует]
    C -- Source --> SY["sync_source_index(model, state, src)"]
    SY --> SY1["src.sync() — загрузка данных"]
    SY1 --> SY2["src.documents() — итерация Doc"]
    SY2 --> ID["index_document(model, src, doc)<br/>чанкинг + эмбеддинги + upsert"]
    ID --> SW["sweep_orphans: удаление<br/>старых точек после успешного цикла"]
```

Три уровня:

1. **[`base.py`](../rag/indexer/sources/base.py)** — контракт источника:
   датакласс `Doc` (документ) и базовый класс `Source` (методы `sync()` и
   `documents()`). Только stdlib, без внешних зависимостей.
2. **[`registry.py`](../rag/indexer/sources/registry.py)** — реестр:
   `@register_source("имя")` регистрирует фабрику `factory(env) -> Source | None`
   (мульти-экземплярные коннекторы возвращают список источников — см. раздел
   «Универсальный REST-коннектор» ниже); `create_source(name, env)` создаёт
   источник по имени; `source_names()` — все зарегистрированные имена.
3. **[`sync.py`](../rag/indexer/sync.py)** — цикл: `sync_external()` обходит
   `source_names()`, создаёт включённые источники (результат фабрики
   нормализуется: `Source`, `None` или список источников) и для каждого
   вызывает `sync_source_index()`; git-путь — отдельный встроенный цикл
   (`sync_repo_index`), не коннектор.

**Принцип включается/выключается средой.** Фабрика источника читает свою
переменную окружения: нет учётных данных — возвращается `None`, источника в этом
цикле просто нет, стек не падает. Убрали переменные — источник перестаёт
участвовать в цикле, а его точки удаляются из индекса (sweep по state.json;
подробнее — в SOURCES.md, раздел «Отключение источника»).

Регистрация происходит как побочный эффект импорта: модули коннекторов
импортируются в [`sources/__init__.py`](../rag/indexer/sources/__init__.py) —
декораторы срабатывают при импорте пакета. Новый файл-коннектор нужно добавить
в этот список импортов, иначе он не попадёт в реестр.

## Контракт источника

### Базовый класс `Source`

```python
# rag/indexer/sources/base.py (сокращённо, сигнатуры из кода)
class Source:
    name: str = ""   # "youtrack" | "kiwi" | ... — ключ state.json и payload.source
    kind: str = ""   # дефолтный kind документов этого источника
    slug: str = ""   # короткий идентификатор: payload.repo и часть ключа state.json

    def sync(self) -> None:
        """Загрузить данные источника. Вызывается индексатором ОДИН раз за цикл."""
        raise NotImplementedError

    def documents(self) -> Iterator[Doc]:
        """Готовые документы после sync(). Порядок не важен."""
        raise NotImplementedError
        yield  # pragma: no cover — делает метод генератором для наследников
```

Атрибуты класса:

- `name` — имя источника: уходит в `payload.source` и в ключ state.json
  (`"{name}:{slug}"`); по нему же работают фильтры `source`;
- `slug` — короткий идентификатор: уходит в `payload.repo` (у внешних
  источников это обычно хост системы) и в ключ state.json;
- `kind` — значение `payload.kind` по умолчанию (можно переопределять на
  отдельный `Doc`).

### Датакласс `Doc`

```python
# rag/indexer/sources/base.py
@dataclass
class Doc:
    id: str            # стабильный идентификатор сущности (TM-12, TC-123, путь файла)
    title: str         # заголовок карточки
    url: str           # ссылка на исходную систему
    text: str          # полный текст; индексатор порежет его чанкером
    space: str = ""    # необязательное поле (например, пространство Confluence)
    kind: str = "issue"
    meta: dict = field(default_factory=dict)
    updated_ts: int = 0  # unix-секунды времени обновления сущности в
                         # исходной системе (0 = нет даты; см. ниже)
```

### Время обновления внешних источников (`updated_ts`)

Внешние коннекторы, чья исходная система отдаёт дату изменения сущности,
передают её в `Doc.updated_ts` через хелпер `base.to_unix_ts(value)` — он
нормализует unix-секунды/мс/мкс/нс (по величине), ISO 8601 (включая `Z`,
`+03:00` и смещение без двоеточия `+0300` у Jira, запятую-разделитель у
Atlassian), HTTP-date
(RFC 1123, Nextcloud), `datetime` и строку только с датой; наивные значения
трактуются как UTC, нераспознанное — `0`. Индексатор при `updated_ts > 0`
дописывает поле в `payload.updated_ts` каждой точки документа и создаёт
payload-индексы (`updated_ts` integer, `title` text, `url` keyword) — фильтры
`updated_from`/`updated_to`/`title`/`url` работают по нему. Точки без даты
(источник не сообщил, либо точка заиндексирована до релиза — до
переиндексации) поле не несут и оконный фильтр не проходят; payload
источника без даты не меняется байт-в-байт. Список «кто что отдаёт» —
[SOURCES.md](SOURCES.md), раздел «Время обновления по коннекторам».

Требования к `id` (вытекают из механики индексатора):

- **стабильный** между циклами: это ключ в state.json и `payload.path`;
  изменился id — старая точка останется сиротой до sweep;
- **уникальный** в пределах источника: коллизии id разных сущностей склеивают
  их состояние (в `logs.py` прямо задокументированное требование: basename'ы
  файлов должны быть уникальны между glob-паттернами);
- человекочитаемый: id уходит в выдачу как `path` и в `/status`.

### Payload точки: что строит индексатор

Коннектор возвращает `Doc` — остальной контракт навешивает
[`indexing.py::index_document`](../rag/indexer/indexing.py):

| Поле payload | Источник |
|---|---|
| `id` точки | `chunk_point_id(text)` — content-addressed uuid5(sha256 текста чанка) |
| `kind` | `doc.kind or src.kind` (коннектор обычно передаёт `src.kind` при создании `Doc`) |
| `source` | `src.name` |
| `repo` | `src.slug` |
| `kb` | вычисляется индексатором из `RAG_KB_MAP` по паре `(source, repo)` (`rag/kb.py::kb_for`) |
| `space` | `doc.space` |
| `path` | `doc.id` |
| `url` | `doc.url` |
| `commit` | `""` (пустая строка — внешний источник не привязан к коммиту) |
| `hash` | sha256 исходного `doc.text` (до chunking и до scrubbing) |
| `chunk` | порядковый номер чанка |
| `title` | `doc.title[:2000]` |
| `text` | `chunk[:8000]` — текст одного чанка из `chunk_text` (страховочный предел 8000 символов) |
| `token_count` | точный пересчёт токенайзером (budget-сверка) |
| `updated_ts` | `doc.updated_ts`, только при значении `> 0` (время обновления сущности в исходной системе, unix-секунды; у точек без даты поля нет — payload не меняется) |
| `meta` | `doc.meta` (произвольный dict источника) |

Значения `kind`, встречающиеся в коде: `code` (git и gitlab — файлы кода),
`issue` (youtrack, jira, github), `pull_request` (github), `testcase` и `run`
(kiwi), `page` (confluence, web, notion), `log` (logs), `attachment`
(youtrack-att), `message` (slack), `document` (локальные файлы, объекты S3,
файлы Google Drive), `api-record` (rest-api — записи внешних REST API).
`kind` — свободная строка: фильтр
`kind` в `/search` принимает любое значение; новые источники вводят собственные
значения (например, `kb-article` у вики-коннектора из CHANGE-PLAN).

## Пошагово: новый коннектор

1. **Изучите `base.py` и 1–2 существующих коннектора.** Самый короткий пример —
   `logs.py` (локальные файлы, без сети); средний — `web_pages.py` (HTTP,
   ретраи, robots.txt); полнее — `youtrack.py`/`kiwi.py` (JSON-RPC, пагинация).
2. **Напишите класс-наследник** `Source` в новом файле
   `rag/indexer/sources/<name>.py`: атрибуты `name`/`kind`/`slug`, методы
   `sync()` (загрузка) и `documents()` (итерация `Doc`).
3. **Зарегистрируйте** декоратором `@register_source("<name>")` на фабрике
   `create(env)` и добавьте модуль в импорт-список
   `rag/indexer/sources/__init__.py`.
4. **Добавьте переменные окружения.** Коннектор читает свои переменные из
   env-словаря в фабрике `create()` (gate-паттерн: нет значений — `None`).
   Общие для индексатора настройки живут в [`rag/indexer/settings.py`](../rag/indexer/settings.py);
   описанные там значения читаются один раз при импорте. Новые переменные
   добавьте в [`.env.example`](../.env.example) и [CONFIGURATION.md](CONFIGURATION.md).
5. **Подключите в развёртывании.** Все сервисы compose читают `.env` целиком
   (`env_file: .env` в [docker-compose.yml](../docker-compose.yml)), поэтому
   для нового источника обычно достаточно добавить переменные в `.env` и
   пересоздать контейнер `rag-indexer` — правки compose не нужны. Новый модуль
   попадает в образ при сборке (`docker compose build indexer`).
6. **Протестируйте.** Юнит-тесты чистой логики — по образцу
   [`tests/test_sources_ext.py`](../tests/test_sources_ext.py) (моки транспорта
   без сети, gate-тесты фабрики, разбор/пагинация на скриптованных ответах).
   Живая проверка: запустить цикл индексатора с новыми переменными, убедиться,
   что источник появился в секции `sources` ответа `POST /status`, и найти его
   документы фильтром `{"filters": {"source": "<name>"}}`.

### Минимальный пример

Упрощённый коннектор «каталог локальных текстовых файлов» (по мотивам
`logs.py`; только stdlib):

```python
"""rag/indexer/sources/files.py — каталог текстовых файлов: файл -> Doc.

env: RAG_FILES_DIR — корневой каталог. Пустой/несуществующий — источник
выключен (фабрика возвращает None). Нечитаемый файл пропускается с логом и
не роняет цикл. Инкрементальность — на стороне индексатора: sha256 текста
(doc.id -> state.json).
"""
import os
from typing import Iterator

from .base import Doc, Source
from .registry import register_source

MAX_DOC_CHARS = 40000  # как у logs/web: защита state.json от раздутых документов


class FilesSource(Source):
    name = "files"
    kind = "page"        # значения kind — см. контракт payload; при желании введите своё
    slug = "local-files" # уходит в payload.repo и ключ state.json ("files:local-files")

    def __init__(self, root: str):
        self.root = root
        self._docs: list[Doc] = []

    def sync(self) -> None:
        """Обойти каталог, прочитать файлы, собрать Doc на каждый."""
        self._docs = []
        for dirpath, _dirs, filenames in os.walk(self.root):
            for filename in sorted(filenames):
                path = os.path.join(dirpath, filename)
                rel = os.path.relpath(path, self.root).replace(os.sep, "/")
                try:
                    with open(path, "r", encoding="utf-8", errors="replace") as f:
                        text = f.read()
                except OSError as e:
                    # нечитаемый файл — пропуск с логом, цикл не роняем
                    print(f"[files] {path}: unreadable ({e}) — skipped", flush=True)
                    continue
                if not text.strip():
                    continue  # пустые файлы индексовать нечем
                self._docs.append(Doc(
                    id=rel,                  # стабильный id: ключ state.json и payload.path
                    title=filename,
                    url=f"file://{path}",    # ссылка на исходник
                    text=text[:MAX_DOC_CHARS],
                    kind=self.kind,
                    meta={"size": len(text)},
                ))
        print(f"[files:{self.slug}] files indexed: {len(self._docs)}", flush=True)

    def documents(self) -> Iterator[Doc]:
        yield from self._docs


@register_source("files")
def create(env: dict) -> FilesSource | None:
    """Gate: нет RAG_FILES_DIR — источника нет."""
    root = (env.get("RAG_FILES_DIR") or "").strip()
    if not root or not os.path.isdir(root):
        return None
    return FilesSource(root)
```

Далее: добавить `files` в импорт `rag/indexer/sources/__init__.py`, прописать
`RAG_FILES_DIR=/data/files` в `.env` и пересоздать `rag-indexer`. После цикла
источник виден в `POST /status` (секция `sources`, ключ `files:local-files`), а
документы находятся фильтром `{"query": "...", "filters": {"source": "files"}}`.

Примечания к примеру: `slug` уникален между источниками (иначе `payload.repo`
смешает их в фильтрах и facets); `id` — путь относительно корня, значит
переименование файла создаст новый документ, а старый удалит sweep; для
сетевых источников вместо `os.walk` — свой transport (см. `_get`/`_request` в
`youtrack.py`/`gitlab.py`) с ретраями по образцу `web_pages.py`.

## Пример: универсальный REST-коннектор (rest-api)

[`rest_api.py`](../rag/indexer/sources/rest_api.py) подключает любой REST API
без кода под каждого поставщика: соединения описываются JSON-конфигурацией
(`RAG_REST_SOURCES` — путь к файлу), а коннектор превращает записи ответов в
`Doc`. Как образец расширения контракта он демонстрирует три вещи:

- **Мульти-экземплярность.** Фабрика возвращает СПИСОК источников — по одному
  на экземпляр конфигурации (`sources[]`); у каждого свой ключ состояния
  `rest-api:<id>`, своя политика запросов и своё расписание. Синхронизация
  (`sync.py`) нормализует результат фабрики (`Source | None | list[Source]`),
  так что коннекторы с одним источником продолжают работать байт-в-байт.
  Экземпляр может нести необязательный хук `is_due() -> bool`: пока
  индивидуальный интервал `interval_sec` не прошёл, экземпляр пропускается
  циклом БЕЗ касания его состояния (пропуск «не срок» ≠ «удалено» — записи
  выживают pop-sweep).
- **Общий исходящий клиент.** Все запросы — через
  [`rag/http_client.py`](../rag/http_client.py) (stdlib-only, верхний пакет
  `rag`, общий для индексатора и будущих сервисов): SSRF-валидация цели
  (https по умолчанию, приватные диапазоны — только через явный allowlist,
  metadata-адреса облаков заблокированы всегда), DNS-пиннинг (соединение на
  проверенный IP, Host/SNI/сертификат — по имени хоста), ограниченные
  ретраи с backoff и `Retry-After`, общий дедлайн вызова, кап тела ответа,
  rate limit, ручные редиректы с повторной валидацией каждого hop'а и
  снятием учёток при смене origin, маскирование известных секретов в
  ошибках. Политика — на подключение: `defaults.policy` сливается с
  `policy` экземпляра. Справочник ключей политики —
  [CONFIGURATION.md](CONFIGURATION.md).
- **Модель отказов как у `web_pages`:** ошибки и лимиты эндпоинтов
  собираются, `documents()` отдаёт собранное и затем бросает — незавершённый
  обход помечает цикл неполным, prune/sweep не выполняются, уже
  проиндексированные записи не теряются.

Условные запросы (ETag/Last-Modified) и кэш документов живут файлами в
repos-dir (`rest_api_validators.json`, `rest_api_cache.json`,
`rest_api_runs.json`); кэш пишется только после полного успешного обхода.

Схема JSON-конфигурации (defaults/sources/endpoints, auth, пагинация,
маппинг полей) — в [CONFIGURATION.md](CONFIGURATION.md), обзор источника и
переменные — в [SOURCES.md](SOURCES.md), рабочий пример с mock-сервером —
[`examples/rest-api/`](../examples/rest-api/). Безопасный тест подключения:
`python -m rag.indexer.sources.rest_api --config PATH [--instance ID]
[--sample N]` — первая страница каждого эндпоинта, маскированный отчёт,
exit 0/1.

## Извлечение текста из бинарных вложений

Для бинарных форматов (PDF, Office) есть общий слой экстракторов
[`rag/indexer/extractors/`](../rag/indexer/extractors/) — коннектор не пишет
парсеры сам:

```python
from rag.indexer.extractors import (
    MIN_CHARS,              # порог «пустого» извлечённого текста (200 символов)
    available_exts,         # расширения, для которых библиотека сейчас импортируема
    extract,                # extract(body: bytes, filename: str) -> str
    ExtractorError,         # файл битый — детерминированный пропуск без ретраев
    ExtractorUnavailable,   # библиотека не установлена — мягкая деградация
    NoTextLayer,            # скан без текстового слоя
)
```

- Поддерживаются `.pdf` (pypdf), `.docx`/`.xlsx`/`.pptx`
  (python-docx/openpyxl/python-pptx). Импорт библиотек ленивый: отсутствие
  любой из них не роняет индексатор, а деградирует мягко (пропуск + лог).
- Вызывать `available_exts()` один раз за цикл и не пытаться извлекать форматы
  без библиотек (паттерн `youtrack_att.py`); текст короче `MIN_CHARS` —
  мусорный, пропускается.
- **OCR** (план item 33): страницы PDF-сканов, у которых извлечённый текст
  короче `pdf.OCR_MIN_CHARS` (16 символов), при заданном `RAG_OCR_URL`
  перевыпускаются в одностраничные PDF и отправляются на внешний OCR endpoint
  по отдельности (multipart/form-data, поле `file`, имя части `page-<N>.pdf`;
  не более 200 вызовов на файл — `pdf.OCR_MAX_PAGES`; Bearer-токен
  `RAG_OCR_API_KEY`, таймаут `RAG_OCR_TIMEOUT`; успех — text/plain как есть или
  JSON-поле `"text"`). Тем же эндпоинтом OCR-ятся встроенные изображения DOCX
  (`word/media/*`, до 20 на документ). Если суммарный текст короче `MIN_CHARS`
  (200) — действует исторический пропуск `NoTextLayer`; сбой OCR логируется и
  не ломает индексацию (страница сохраняет raw-текст). Без `RAG_OCR_URL`
  поведение историческое. Токен OCR никогда не попадает в тексты ошибок.
- Готовый пример подключения — [`youtrack_att.py`](../rag/indexer/sources/youtrack_att.py):
  выборка вложений задач, даунлоад байтов, `extract()`, счётчики пропусков
  (`unreadable`/`unsupported`/`noextractor`/`error`) и итоговый лог.

## Что делает индексатор (коннектору не нужно)

Эти стадии общие и применяются к `Doc` автоматически — не воспроизводите их в
коннекторе:

- **инкрементальность**: sha256 текста документа сравнивается со state.json;
  совпал — документ пропускается (`skipped`);
- **чанкинг**: `chunk_text` режет текст в чанки по 96 tiktoken-токенов с
  переносами строк (`rag/chunking.py`, режимы `fixed`/`adaptive`); id чанка
  content-addressed — ретрай не порождает дубликаты;
- **дедупликация**: отпечаток нормализованного текста (`RAG_DEDUP=1` по
  умолчанию): идентичный текст под другим `(key, path)` не эмбеддингится, в
  state сохраняется ссылка `duplicate_of`;
- **очистка секретов**: `scrub_secrets` до чанкинга (токены/пароли
  секретоподобных строк заменяются на `[REDACTED]`);
- **эмбеддинги и запись**: порядок «сначала все эмбеддинги и upsert, потом
  удаление старых точек»; сбой эмбеддинга оставляет файл в индексе в
  прежнем состоянии;
- **sweep сирот**: после успешно пройденного обхода удаляются точки, которых
  нет в state (исчезнувшие документы, выключенный источник);
- **журналирование**: события `doc_upsert`, `embed_index`, `duplicate`,
  ошибки — в журнале индексатора;
- **пауза control plane**: проверка между документами; пауза останавливает
  обход на сохранённой границе батча.

Конвейер индексации целиком — в [INDEXING.md](INDEXING.md).

## Обработка ошибок: коннектор не роняет цикл

Уровень изоляции зависит от места сбоя (всё — в `sync.py`):

| Сбой | Что происходит |
|---|---|
| Исключение в фабрике `create(env)` | Источник пропускается в этом цикле с логом; остальные источники работают |
| Исключение в `src.sync()` | Источник помечается `error` в state, цикл источника пропускается; точки не трогаются |
| Исключение в `src.documents()` | Обход прерывается: **prune и sweep этого цикла не выполняются** (`complete=False`) — уже проиндексированные точки целы; следующий цикл повторит |
| Исключение на отдельном документе | Счётчик неудач в state (`failed[doc.id].count`), старый файл/документ остаётся в индексе, обход продолжается |

Отсюда два полезных паттерна, используемые существующими коннекторами:

- **временная ошибка блокирует очистку**: `web_pages.py` собирает ошибки
  (5xx, таймауты) и в конце `documents()` бросает `RuntimeError` — цикл
  помечается незавершённым, и transient-сбой не удаляет уже проиндексированные
  страницы;
- **постоянное исчезновение удаляет точки**: 404/410 намеренно НЕ возвращаются
  как документы — их точки удалит sweep (страницу удалили — она исчезает из
  индекса).

## Рекомендации

- **Секреты.** Токены/пароли — только из env, только в заголовках запросов; не
  печатать в логах, исключениях и payload (паттерн `web_pages.py`: credentials
  из URL обрезаются на входе, Basic-auth уходит только заголовком `Authorization`).
  Секреты в текстах документов вырежет общий `scrub_secrets`, но полагаться на
  это как на единственную защиту нельзя.
- **Rate limits.** Уважайте лимиты внешней системы: ретраи с backoff (паттерн
  `web_pages.py`: `ATTEMPTS = 3`, `RETRY_BACKOFF_SECONDS = (1.0, 3.0)`,
  ретраить только `502/503/504`), пагинация с запасом, не долбите API в цикле
  чаще, чем нужно.
- **Scope и фильтры.** Индексируйте только нужное: бели списки URL
  (`web_pages.py` — обход запрещён вне whitelist), выборки по JQL/CQL/проектам,
  лимиты длины документа (`MAX_DOC_CHARS ~ 40000` защищает state.json).
- **User-Agent.** Коннекторы используют честный UA из `base.py`
  (`rag-indexer/1.0 (+retrieval-only; ...)`, переопределяется `RAG_USER_AGENT`):
  серверная защита (например, Cloudflare WAF) режет ботов, а не почтенных
  клиентов.
- **Опциональные зависимости.** Импорт тяжёлых/редких библиотек — ленивый,
  внутри функций, с мягкой деградацией (паттерн `extractors`).
- **Идемпотентность.** Один и тот же прогон цикла не должен плодить дубли:
  content-addressed id чанков и запись «upsert до delete» это обеспечивают —
  не изобретайте собственные id точек.
- **Поставка плагином.** Коннектор может жить не в форке репозитория, а в
  отдельном пакете с entry point'ом в группе `rag.plugins`: загрузчик
  (`rag/plugins.py`) регистрирует его на старте индексатора, сбой плагина
  цикл не роняет. Контракт регистрации — [PROVIDERS.md](PROVIDERS.md),
  раздел «Сторонние плагины (entry points)». SDK и полный гайд —
  [PLUGIN-SDK.md](PLUGIN-SDK.md), готовый пример пакета-коннектора —
  [`examples/plugins/echo-source`](../examples/plugins/echo-source/).

## Связанные документы

- [SOURCES.md](SOURCES.md) — готовые источники: что индексируют, переменные,
  включение/отключение, удаление данных при выключении.
- [PROVIDERS.md](PROVIDERS.md) — интерфейсы эмбеддингов, реранкеров и
  обработчиков документов; сторонние плагины (entry points).
- [INDEXING.md](INDEXING.md) — конвейер индексации: инкрементальность,
  чанкинг, дедупликация, расписание.
- [CONFIGURATION.md](CONFIGURATION.md) — переменные окружения всех сервисов.
- [AGENTS.md](AGENTS.md) — как источники видны агенту: поля `source`/`repo`/
  `path`, фильтры.
- [API.md](API.md) — контракт `POST /search` (фильтр `source`/`kind` для
  проверки нового источника).
- [DEVELOPMENT.md](DEVELOPMENT.md) — структура репозитория и локальная
  разработка; тесты источников — в [`tests/`](../tests/).
- [CONTRIBUTING.md](../CONTRIBUTING.md) — как вносить изменения в репозиторий.