[← Документация](README.md)

# REST API

Справочник HTTP API сервиса RAG: эндпоинты, контракты запросов и ответов, коды ошибок.
RAG — retrieval-only поисковый сервис: API отдаёт найденные фрагменты индекса, без
генеративной модели. Источник истины — код в `rag/api/` (`main.py`, `routes/`,
`schemas.py`, `auth.py`, `services/`).

## Обзор

- Базовый адрес: `http://127.0.0.1:8080`. Порт публикуется только на loopback
  (`127.0.0.1:8080:8080` в [docker-compose.yml](../docker-compose.yml)); доступ с других
  машин — через SSH-туннель или Tailscale, см. [QUICKSTART.md](QUICKSTART.md) и
  [SECURITY.md](../SECURITY.md).
- Аутентификация — заголовок `x-api-key`. Ключи задаются в `RAG_API_KEYS` (несколько
  ключей через запятую; также принимается одиночный `RAG_API_KEY`). MCP-сервер
  форвардит собственный ключ MCP-клиента (сервисный ключ — фолбэк
  для клиентов без ключа); веб-панель подставляет свой ключ только
  сервер-side (см. [WEB-PANEL.md](WEB-PANEL.md)).
- Единственное исключение — `GET /health`: работает без ключа (probes готовности).
- Все эндпоинты, кроме `/health`, отвечают `401` без корректного ключа.
- Именованные ключи со скоупами: если задан `RAG_ACL_FILE`, ключ
  резолвится в principal со списками допуска `kb`/`source`/`repo`; явный запрос
  вне скоупа отвечает `403` (см. раздел «Аутентификация» ниже).
- Каждый вызов `/search` привязан к `request_id` (поле ответа), который связывает
  ответ, журнал событий и серверный лог.

## Каталог эндпоинтов

| Метод | Путь | Назначение | Аутентификация |
|---|---|---|---|
| `GET` | `/health` | Проверка готовности: доступность Qdrant и наличие lexical-канала | нет |
| `POST` | `/search` | Поисковый эндпоинт: dense + опциональный lexical (hybrid) + реранкер, бюджет токенов; маршрутизация по провайдерам поиска | `x-api-key` |
| `GET` | `/retrieval/providers` | Реестр провайдеров поиска: возможности, ревизии контракта, состояние breaker, статистика (`?check=1` — зонд доступности) | `x-api-key` |
| `POST` | `/documents` | Полное извлечение документа: все чанки одного документа по `source`+`path` (+`repo`), склеенные в порядке чанков | `x-api-key` |
| `POST` | `/documents/related` | Связанные документы: граф связей (git) + похожие документы через поисковый конвейер | `x-api-key` |
| `POST` | `/status` | Статистика коллекции, facets, lexical-канал, конфигурация поиска, freshness источников, секция `retrieval` | `x-api-key` |
| `GET` | `/metrics` | JSON-агрегация журнала событий: метрики запросов 1ч/24ч/7д + состояние индексатора | `x-api-key` |
| `GET` | `/metrics/prometheus` | Те же числа в Prometheus text exposition format | `x-api-key` |

Других роутеров в `rag/api/routes/` нет: `main.py` подключает ровно эти шесть
роутеров (`health`, `status`, `search`, `retrieval`, `documents`, `metrics`).

## Аутентификация

Проверка — `rag/api/auth.py::check_key`: значение заголовка `x-api-key` должно входить
в множество ключей из `RAG_API_KEYS`/`RAG_API_KEY`.

```
curl -sS -H 'x-api-key: <API_KEY>' -H 'Content-Type: application/json' \
  -d '{"query": "..."}' http://127.0.0.1:8080/search
```

- Нет ключа или ключ не совпадает → `401` с телом `{"detail": "invalid or missing x-api-key"}`.
- Ключи-заглушки (`change-me`, `changeme` в любом регистре) отклоняются при чтении
  настроек; если валидных ключей нет, приложение не стартует
  (`RuntimeError: not_configured: set RAG_API_KEYS or RAG_API_KEY`).
- Тексты ошибок Qdrant проходят через redaction: известные секреты (ключи API,
  `QDRANT_API_KEY`) вырезаются из ответов (`rag/api/deps.py::redact`).

### Именованные ключи со скоупами

При заданном `RAG_ACL_FILE` ключ резолвится в principal (`rag/acl.py`) со
списками допуска по трём направлениям: `kb`, `source`, `repo`. Env-ключи
(`RAG_API_KEYS`/`RAG_API_KEY`) остаются legacy unscoped-принципалами с полным
доступом (имена-отпечатки `legacy-<sha256[:8]>`); поведение `401` без ключа или
с неверным ключом не меняется.

Новый код ответа — `403` («access denied»): явный фильтр запроса со значением
вне скоупа ключа отклоняется до эмбеддинга (тихая пустая выдача не
используется). Пример: ключ со скоупом `kb: ["team-a"]` и запрос

```json
{"query": "...", "filters": {"kb": "team-b"}}
```

получит `403`. Скоупованный ключ без явного фильтра получает только точки
своего скоупа (принудительные клаузы в `build_filter`); секция `acl` и
ограниченные facet-счётчики — в `POST /status` ниже. Скоупы принудительно
применяются и на документной поверхности: `POST /documents` и
`POST /documents/related` (и MCP-инструменты `get_document`/`get_related`,
которые являются тонким прокси к этим маршрутам) ограничиваются скоупами ключа
так же, как `/search` — явный вне-скоуповый `source`/`repo` отклоняется с
`403` до чтения хранилища, документ вне скоупа неотличим от отсутствующего.
Формат файла ключей и полное поведение — [AGENTS.md](AGENTS.md), переменная —
[CONFIGURATION.md](CONFIGURATION.md).

## `POST /search`

Поисковый конвейер (`rag/api/services/search.py`): dense-канал (cosine по MiniLM в
коллекции `code`) + опциональный lexical-канал (BM25-sparse в `code_lex`) + слияние RRF,
бонус графа связей, опциональный реранкер, затем фильтр junk-путей и бюджет контекста
в реальных BPE-токенах.

### Тело запроса

Модель `SearchRequest` (`rag/api/schemas.py`):

| Поле | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `query` | `str` | — | Текстовый запрос. Пустая строка → `400` |
| `top_k` | `int` | `3` | Число результатов; фактически зажимается в диапазон 1..20 |
| `max_tokens` | `int \| null` | `null` | Бюджет токенов ответа; не может превышать `RAG_MAX_CONTEXT_TOKENS` (значение больше — молча урезается) |
| `filters` | `dict \| null` | `null` | Вложенный объект фильтров (см. ниже) |
| `hybrid` | `bool \| null` | `null` | `null` — режим по умолчанию из `RAG_LEX_DEFAULT` (по умолчанию выключен); `true` — подключить lexical-канал |
| `providers` | `list[str] \| null` | `null` | Имена провайдеров поиска из плана (`local` и/или внешние движки). `null` — default-выборка плана. Неизвестное/выключенное имя → `400`, пустой список → `400`, не-список → `422`. Подробнее — [RETRIEVAL.md](RETRIEVAL.md) |
| `language` | `str \| null` | `null` | Языковая подсказка единого контракта: передаётся провайдерам с поддержкой языка; если не поддерживает ни один выбранный провайдер — помечается сброшенной (`providers.options_dropped`) |

Необязательный заголовок `X-RAG-Channel` (`mcp` | `mcp-anon` | `web` | `api`): помечает,
откуда пришёл запрос (`mcp-anon` — MCP-запрос без ключа клиента, обслуженный
сервисным ключом); значение нормализуется (нижний регистр, не
длиннее 16 символов) и пишется в журнал событий. Неаутентифицированная метка —
на авторизацию не влияет.

### Фильтры

Фильтры передаются только внутри вложенного объекта `filters` (поля верхнего уровня
модель `SearchRequest` отбрасывает). Поддерживаемые ключи — `rag/api/services/filters.py`:

| Ключ | Тип | Назначение |
|---|---|---|
| `repo` | строка или список строк | Фильтр по репозиторию. Явный `repo` — жёсткий: внешние источники (YouTrack, Kiwi и т. п.) выпадają |
| `source` | строка или список строк | Источник: `git`, `gitlab`, `github`, `youtrack`, `youtrack-att`, `jira`, `confluence`, `kiwi`, `logs`, `local`, `notion`, `s3`, `slack`, `gdrive`, `web`, `rest-api` |
| `kb` | строка или список строк | База знаний из `RAG_KB_MAP` (строится индексатором) |
| `kind` | строка или список строк | Тип точки: `code` (git/gitlab), `issue` (youtrack, jira, github), `pull_request` (github), `testcase`/`run` (kiwi), `page` (confluence, web, notion), `log` (logs), `attachment` (youtrack-att), `message` (slack), `document` (local, s3, gdrive), `api-record` (rest-api) |
| `path_prefix` | строка | Префикс пути (полнотекстовое совпадение по payload-полю `path`) |
| `max_tokens` | число | Ограничение `token_count` точки (`range lte`) |
| `history` | строка | Область выборки: `current` — по умолчанию, только актуальное состояние; `history` — только точки истории; `all` — и те, и другие. Любое другое значение — `400` |
| `commit` | строка или список строк | Точное совпадение по полю `commit` точки |
| `branch` | строка или список строк | Точное совпадение по полю `branch` точки |
| `date_from` / `date_to` | целое | Границы диапазона даты коммита в unix-секундах (`range` по `commit_ts`); нецелое значение — `400` |

History-фильтры применяются независимо от allow-list репозиториев.
`commit`/`branch`/`date_from`/`date_to` срабатывают на любой точке, у которой
проставлено соответствующее поле: при включённой индексации истории метки есть
и у текущих git-точек. Валидация — до эмбеддинга
(`rag/api/services/search.py`): при неверном `history` —
`detail: "filters.history must be one of: current, history, all"`, при нецелых
датах — `detail: "filters.date_from must be an integer unix timestamp"`.

Главная ловушка фильтров (allow-list `RAG_REPOS`, `kb`, вложенность `filters`) подробно
разобрана в [AGENTS.md](AGENTS.md#4-фильтры-и-главная-ловушка) — не дублируется здесь.

### Режимы dense/hybrid

- По умолчанию (`hybrid: null`, `RAG_LEX_DEFAULT=0`) работает только dense-канал.
- `hybrid: true` подключает BM25-канал по коллекции `code_lex`, если коллекция
  доступна и её sparse-конфигурация совпадает с ожидаемой (`modifier: "idf"`); иначе
  канал молча отключается и ответ приходит с `hybrid: false`.
- Слияние — RRF с отдельными константами на канал (`RAG_RRF_K_DENSE`, `RAG_RRF_K_LEX`)
  и весом lexical-канала (`RAG_LEX_WEIGHT`, по умолчанию 0.6).

### Бюджет токенов

Бюджет считается точным токенайзером tiktoken `o200k_base` (переменная `RAG_TOKENIZER`),
тот же, что у чанкера индексатора. По умолчанию — `RAG_MAX_CONTEXT_TOKENS=2048`
(см. [CONFIGURATION.md](CONFIGURATION.md)). Правила (`rag/api/services/budget.py`):

- кандидаты просматриваются в порядке ранжирования после дедупликации
  «один чанк на документ» (`repo|path`);
- чанк, который не помещается в бюджет, пропускается (могут помещаться следующие,
  более короткие);
- если первый чанк не влезает целиком, берётся его токенный префикс, результат
  помечается `"truncated": true`.

### Провайдеры поиска (внешние RAG-движки)

Поиск — не только встроенный конвейер. Поле `providers` выбирает бэкенды,
которые обслужат запрос: встроенный пайплайн (`local`) и/или внешние RAG-движки,
подключённые планом провайдеров (`RAG_RETRIEVAL_PROVIDERS` / файл панели).
Запрос расходится по выбранным провайдерам параллельно под одним общим
дедлайном, результаты сливаются в один отранжированный список (дедупликация +
RRF по рангам; оценки движков между собой не сравниваются).

- **Без конфигурации и без `providers`** — только встроенный пайплайн, ответ
  байт-в-байт как прежде (без секции `providers`).
- **С внешним провайдером** — ответ дополняется секцией `providers`
  (отчёт о маршрутизации) и полями `provider` / `sources` / `version` у хитов.
- **Частичный успех** — отказ одного движка не роняет поиск (`200`,
  `providers.partial: true`, сбой живёт в `providers.failures`); все выбранные
  провайдеры упали — `502`; ни один не доступен для области запроса (ACL,
  breaker или обязательный фильтр исключили всех ДО вызова) — `403`.

Полный контракт, план провайдеров, правила слияния, ACL-гейт и диагностика —
в [RETRIEVAL.md](RETRIEVAL.md); реестр и состояние провайдеров —
`GET /retrieval/providers` (ниже).

### Пример запроса

```bash
curl -sS -X POST http://127.0.0.1:8080/search \
  -H 'x-api-key: <API_KEY>' \
  -H 'Content-Type: application/json' \
  -d '{
        "query": "как устроен control plane",
        "top_k": 3,
        "filters": {"source": "git", "kb": "default"}
      }'
```

Тот же запрос с гибридным режимом и лимитом бюджета:

```bash
curl -sS -X POST http://127.0.0.1:8080/search \
  -H 'x-api-key: <API_KEY>' \
  -H 'Content-Type: application/json' \
  -d '{"query": "pbkdf2_sha256", "top_k": 5, "max_tokens": 1024, "hybrid": true}'
```

### Пример ответа

Dense-only режим (поля `lex_rank`/`lex_score` — `null`, пока lexical-канал не
использовался; `boost` появляется только при включённом `RAG_PATH_BONUS`,
`rerank` — только при включённом реранкере):

```json
{
  "query": "как устроен control plane",
  "results": [
    {
      "rank": 1,
      "id": "<POINT_ID>",
      "score": 0.62,
      "rrf": 0.016129,
      "dense_rank": 1,
      "lex_rank": null,
      "lex_score": null,
      "path": "rag/control.py",
      "repo": "example-org/RAG",
      "chunk": 0,
      "source": "git",
      "kind": "code",
      "title": "control.py",
      "text": "<фрагмент индекса>",
      "commit": "<COMMIT_SHA>",
      "branch": "",
      "is_history": false,
      "url": "<ССЫЛКА_НА_ИСТОЧНИК>",
      "tokens": 412
    }
  ],
  "tokens": 412,
  "budget": 2048,
  "hybrid": false,
  "dense_hits": 64,
  "lexical_hits": 0,
  "merged": 64,
  "junk_dropped": 0,
  "hydrated": 0,
  "rerank": {"mode": "none", "n": 0, "scored": 0, "error": null},
  "request_id": "<REQUEST_ID>"
}
```

Поля верхнего уровня (`rag/api/services/search.py`):

| Поле | Назначение |
|---|---|
| `query` | Исходный запрос (без query expansion) |
| `expanded` | Только если включён query expansion (`RAG_QUERY_EXPANSION`): список добавленных вариантов |
| `results` | Отобранные результаты (не более `top_k`) |
| `tokens` | Сколько токенов реально отдано как контекст (никогда не больше `budget`) |
| `budget` | Действующий бюджет |
| `hybrid` | Фактически ли использовался lexical-канал |
| `dense_hits` / `lexical_hits` | Число кандидатов в каждом канале до слияния |
| `merged` | Число кандидатов после слияния/бонусов |
| `junk_dropped` | Сколько кандидатов снял фильтр `RAG_JUNK_PATHS` |
| `hydrated` | Сколько точек только из lexical-канала получили тексты доборным `points/get` |
| `rerank` | Статистика реранкера: `mode`, `n`, `scored`, `error` |
| `providers` | Только когда участвует внешний провайдер: отчёт о маршрутизации (`contract`, `requested`, `used`, `skipped`, `failures`, `partial`, `options_dropped`, `elapsed_ms`). Без внешнего движка секции нет — историческая форма |
| `request_id` | Идентификатор запроса: связывает ответ с журналом событий и логом |

Поля результата (`rank`, `id`, `score`, `rrf`, `dense_rank`, `lex_rank`, `lex_score`,
`path`, `repo`, `chunk`, `source`, `kind`, `title`, `text`, `commit`, `branch`,
`is_history`, `url`, `tokens`), условные `boost`, `truncated`, `rerank` — строго по
коду ответа в `services/search.py` (модуль `schemas.py` содержит только модель
запроса). Поля `kb` в результате нет: `kb` работает как фильтр запроса, но не
возвращается в результатах.

В многорежиме провайдеров у каждого хита дополнительно есть `provider`
(победивший провайдер), `sources` (все источники документа: `provider`,
`doc_id`, `url`, `version`, `rank`, `score`, `title` каждого движка) и
`version`; `score` — слитый RRF-балл рангов (округление до 6 знаков).

`branch` — имя ветки: у точек истории — ветка коммита, у текущих
git-точек — ветка синхронизации (метки проставляются только при включённой
индексации истории); пустая строка, если поле не проставлено. `is_history` —
`bool`, `true` только у точек истории; у текущих точек `false`.

### Коды ошибок

| Код | Когда |
|---|---|
| `400` | `{"query": ""}` — пустой запрос (`detail: "query is empty"`); неизвестное имя в `providers` (`detail` содержит список настроенных) или пустой список провайдеров |
| `401` | Нет/неверный `x-api-key` |
| `403` | Явный фильтр со значением вне скоупа ключа (именованные ключи со скоупами; `detail: "access denied"`); либо ни один провайдер поиска не доступен для этой области запроса — все исключены до вызова (ACL, breaker или обязательный фильтр) |
| `422` | Тело не соответствует `SearchRequest` (стандартная валидация FastAPI), в т.ч. `providers` не-список |
| `429` | Превышение rate limit или дневной токен-квоты principal'а (когда квоты настроены: `RAG_RATE_LIMIT_RPM` / `RAG_QUOTA_TOKENS_PER_DAY`); ответ содержит заголовок `Retry-After` (секунды до сброса окна / до смены суток UTC) |
| `409` | Несовпадение размерности вектора запроса и коллекции: `detail` содержит модель, плановую и фактическую размерности, имя коллекции и рекомендацию дождаться commit пересборки либо проверить план моделей / выполнить full rebuild |
| `500` | Сбой эмбеддинга (`detail: "embedding failed"`) |
| `502` | Остальные ошибки Qdrant (`detail` — замаскированный текст ошибки); либо все выбранные провайдеры поиска упали (`detail: "retrieval providers failed: ..."`) |

## `GET /retrieval/providers`

Read-only реестр универсального интерфейса провайдеров поиска
(`rag/api/routes/retrieval.py` → `rag/retrieval/orchestrator.py::diagnostics`):
настроенные провайдеры, их возможности, ревизии контракта, состояние circuit
breaker и процесс-локальная статистика маршрутизации. query-параметр `check=1`
добавляет зонд доступности к каждому провайдеру (сломанный зонд — это данные,
не сбой эндпоинта). Провайдер, который не может быть даже построен (отсутствует
bearer env-переменная, плохая политика), отчитывается по-записно как `error`:
одна битая запись конфига не роняет эндпоинт.

Текст запроса здесь никогда не появляется; аудит маршрутизации живёт в журнале
событий (`retrieval_route`).

<details>
<summary>Пример ответа</summary>

```json
{
  "contract": 1,
  "source": "env",
  "defaults": ["local"],
  "deadline_sec": 20.0,
  "max_concurrent": 3,
  "rrf_k": 60,
  "kinds": ["http_json", "local"],
  "providers": [
    {
      "name": "local",
      "kind": "local",
      "enabled": true,
      "contract": 1,
      "weight": 1.0,
      "enforces_acl": true,
      "breaker": {"failures": 0, "open": false, "opened_ago_sec": null},
      "stats": null,
      "capabilities": {"supports_filters": true, "supports_language": false,
                        "supports_budget": true, "supports_availability": true,
                        "supports_versions": true, "supports_url": true,
                        "notes": ["language: the embedding model is natively multilingual, the option is not applied"]}
    }
  ],
  "requests": {"requests": 0, "partial": 0, "all_failed": 0},
  "last_error": ""
}
```

</details>

`stats` у провайдера — `null`, пока через него не прошёл ни один запрос;
после первого появления счётчики: `selected`, `ok`, `empty`, `error`,
`skipped`, `breaker_opened`, `breaker_restored`, `ms_sum`, `ms_count`,
`ms_avg`.

Полное описание контракта, плана провайдеров и правил маршрутизации —
в [RETRIEVAL.md](RETRIEVAL.md).

## `POST /documents`

Полное извлечение документа (`rag/api/services/documents.py`): все чанки
одного документа собираются scroll-пагинацией с точным фильтром `source` +
`path` (+ `repo`, если задан), сортируются по `payload.chunk` и склеиваются
переводом строки. Чтение ограничено скоупами ключа: вне tenant-изоляции чанки
собираются из коллекции по умолчанию (`RAG_COLLECTION`), при включённой
`RAG_TENANT_ISOLATION` — fan-out по dense-коллекциям (`tenant_<kb>`) скоупов
ключа (тот же механизм, что у `/search`) с дедупликацией чанков. В отличие от
`/search`, бюджет токенов не применяется: возвращается весь документ,
ограниченный только `max_chars`.

Для скоупованного ключа фильтр каждого scroll-запроса дополняется
принудительными клаузами по всем ограниченным измерениям (`kb`, `source`,
`repo`): отсутствующее в запросе поле `repo` не отключает ACL по репозиторию —
клауза скоупа `repo` накладывается в любом случае, а точка без поля `kb`
никогда не совпадёт с kb-скоупованным ключом. Явный `source`/`repo` вне
скоупа ключа отклоняется с `403` до чтения хранилища (до scroll); документ
вне скоупа неотличим от отсутствующего (пустой ответ, не `404`). Legacy-ключ
без скоупов (unscoped) сохраняет прежнее поведение байт-в-байт.

### Тело запроса

| Поле | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `source` | `str` | — | Источник: `git`, `youtrack`, `kiwi` и т. п. Пустая строка → `400` |
| `path` | `str` | — | Путь документа (точное совпадение). Пустая строка → `400` |
| `repo` | `str \| null` | `null` | Репозиторий (git); `null` — фильтр по репозиторию не накладывается, но для скоупованного ключа ACL по `repo` действует в любом случае (принудительная клауза скоупа накладывается даже без поля `repo` в запросе) |
| `max_chars` | `int \| null` | `null` | Лимит текста в символах; зажимается в диапазон [1, `RAG_DOCUMENT_MAX_CHARS`] |

### Ответ

Документ не найден — не ошибка: `200` с `found: false` и `document: null`
(единообразно с пустой выдачей поиска, не `404`). Документ вне скоупа ключа
неотличим от отсутствующего: тот же пустой ответ `{"found": false,
"document": null}` — ни `404`, ни факта существования (в том числе когда у
разных баз знаний совпадают `source`/`path`/`repo`).

```json
{
  "found": true,
  "document": {
    "source": "git",
    "repo": "example-org/RAG",
    "path": "rag/control.py",
    "kind": "code",
    "title": "control.py",
    "url": "<ССЫЛКА_НА_ИСТОЧНИК>",
    "commit": "<COMMIT_SHA>",
    "chunk_count": 12,
    "tokens": 4210,
    "text": "<полный текст документа>",
    "text_chars": 18340,
    "truncated": false,
    "meta": {"kb": "default"}
  }
}
```

Поля: `title`/`url`/`commit`/`kind`/`meta` — из первого чанка (`meta` — все
остальные payload-поля этого чанка: `kb`, `branch`, `commit_ts`, `is_history`
и т. п.); `tokens` — сумма `token_count` чанков, вошедших в ответ;
`text_chars` — длина возвращённого текста; `truncated` — лимит `max_chars`
обрезал текст (или остановил сбор чанков, пока документ может продолжаться).

### Пример запроса

```bash
curl -sS -X POST http://127.0.0.1:8080/documents \
  -H 'x-api-key: <API_KEY>' \
  -H 'Content-Type: application/json' \
  -d '{"source": "git", "path": "rag/control.py", "repo": "example-org/RAG", "max_chars": 50000}'
```

### Коды ошибок

| Код | Когда |
|---|---|
| `400` | Пустые `source` или `path` |
| `401` | Нет/неверный `x-api-key` |
| `403` | Явный `source` или `repo` вне скоупа ключа — отклоняется до чтения хранилища (до scroll) |
| `422` | Тело не соответствует модели запроса (стандартная валидация FastAPI) |
| `429` | Превышение rate limit или дневной токен-квоты (как у `/search`) |
| `502` | Ошибка Qdrant или битая scroll-страница (`detail` — замаскированный текст ошибки) |

Ограничения: вне tenant-изоляции читается только коллекция по умолчанию
(`RAG_COLLECTION`); при включённой `RAG_TENANT_ISOLATION` — dense-коллекции
(`tenant_<kb>`) скоупов ключа. Коллекции плана `RAG_EMBED_MODELS` и
lexical-зеркала не охватываются ни в одном режиме; `max_chars` не может
превышать `RAG_DOCUMENT_MAX_CHARS` (по умолчанию 200000, значение больше —
молча урезается).

## `POST /documents/related`

Связанные документы (`rag/api/services/documents.py`): ответ состоит из двух
независимых секций — графа связей и похожего поиска. Как и `/documents`,
поверхность ограничена скоупами ключа: в tenant-режиме (`RAG_TENANT_ISOLATION`)
чтение идёт по dense-коллекциям (`tenant_<kb>`) скоупов ключа, а проверка
существования, зонды соседей и похожий поиск выполняются под полным скоупованным
фильтром; явный `source`/`repo` вне скоупа отклоняется с `403` до чтения
хранилища.

### Тело запроса

| Поле | Тип | По умолчанию | Назначение |
|---|---|---|---|
| `source` | `str` | — | Источник (обязателен, непустой) |
| `path` | `str` | — | Путь документа (обязателен, непустой) |
| `repo` | `str \| null` | `null` | Репозиторий (git) |
| `limit` | `int` | `8` | Число похожих документов; зажимается в диапазон [1, 50] |

### Ответ

```json
{
  "found": true,
  "graph": [
    {"path": "rag/mcp/toolnames.py", "direction": "out"},
    {"path": "rag/api/main.py", "direction": "in"}
  ],
  "similar": [
    {
      "path": "rag/api/services/search.py",
      "title": "search.py",
      "source": "git",
      "kind": "code",
      "url": "<ССЫЛКА_НА_ИСТОЧНИК>",
      "score": 0.812
    }
  ],
  "similar_error": null
}
```

- `found` — существует ли документ (та же проверка, что у `/documents`: один
  scroll-точечный запрос под скоупами ключа); при `found: false` все секции
  пустые, `similar_error` равен `null`. Документ вне скоупа ключа неотличим от
  отсутствующего (пустой ответ, не `404`).
- `graph` — только для `source: "git"`: `direction: "out"` — файлы, на которые
  ссылается документ; `"in"` — файлы того же репозитория, чьи ссылки содержат
  этот путь. Источник — `graph.json` индексатора (тот же TTL-кэш, что у бонуса
  графа в поиске); битый или отсутствующий файл — пустая секция. Сортировка по
  пути, кап 50. Для не-git источников — пустой массив. Для скоупованного ключа
  каждый сосед раскрывается только после одноточечного зонда доступности под
  полным скоупованным фильтром: недоказуемый сосед или ошибка зонда скрываются
  (fail-safe), кап применяется до зондов — соседи вне скоупа ключа не
  раскрываются ни как факт существования, ни в самом графе. Legacy-ключ без
  скоупов получает полный граф.
- `similar` — похожие документы через **поисковый конвейер**: `/search`
  переиспользуется как библиотека (требование эпика — специализированные
  инструменты переиспользуют поисковый механизм, а не дублируют его). Запрос —
  заголовок документа или первые 500 символов его текста; только dense-канал;
  фильтры `source` (+ `repo`, если задан); документ-сам-себя исключён; чанки
  одного документа группируются по пути с лучшим score; остаются лучшие
  `limit`. Действуют внутренние ограничения поискового механизма (Top-K ≤ 20,
  бюджет контекста); поиск выполняется под скоупом запрошивающего ключа — при
  отказе по скоупу ошибка попадёт в `similar_error`.
- `similar_error` — fail-safe: сбой поиска оставляет `similar` пустым и кладёт
  текст ошибки сюда; секция графа при этом не страдает.

### Пример запроса

```bash
curl -sS -X POST http://127.0.0.1:8080/documents/related \
  -H 'x-api-key: <API_KEY>' \
  -H 'Content-Type: application/json' \
  -d '{"source": "git", "path": "rag/control.py", "repo": "example-org/RAG", "limit": 5}'
```

### Коды ошибок

| Код | Когда |
|---|---|
| `400` | Пустые `source` или `path` |
| `401` | Нет/неверный `x-api-key` |
| `403` | Явный `source` или `repo` вне скоупа ключа — отклоняется до чтения хранилища |
| `422` | Тело не соответствует модели запроса (стандартная валидация FastAPI) |
| `429` | Превышение rate limit или дневной токен-квоты (как у `/search`) |
| `502` | Ошибка Qdrant при проверке существования документа |

## `POST /status`

Сводка состояния индекса и конфигурация поиска (`rag/api/services/status.py`).
Тело запроса не требуется. Раздел `sources` — freshness по каждому источнику из
`state.json` индексатора (read-only том; `rag/api/services/freshness.py`): время и
результат последней попытки (`ok` | `partial` | `error`), время последней полностью
успешной проверки, счётчики `documents`/`chunks`/`failed`. Отсутствующее измерение —
`null`, а не ноль; метки времени — UTC ISO-8601.

```bash
curl -sS -X POST http://127.0.0.1:8080/status -H 'x-api-key: <API_KEY>'
```

Пример ответа (значения — плейсхолдеры):

```json
{
  "collection": "code",
  "points": 1234,
  "indexed": true,
  "embed_model": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
  "embed_dim": 384,
  "embed_model_loaded": true,
  "max_context_tokens": 2048,
  "by_repo": {"example-org/RAG": 900},
  "by_source": {"git": 900, "youtrack": 300, "kiwi": 34},
  "by_kb": {"team-a": 900, "team-b": 334},
  "lexical": {
    "collection": "code_lex",
    "enabled": true,
    "points": 1234,
    "rrf_k": 60,
    "lex_weight": 0.6,
    "lex_limit": 30,
    "lex_default": false,
    "modifier": "idf"
  },
  "search": {
    "fetch_mult": 8,
    "fetch_min": 64,
    "dedupe": "document",
    "junk_paths": [],
    "rrf_k_dense": 60,
    "rrf_k_lex": 60,
    "path_bonus": 0.0,
    "path_bonus_cap": 1.0,
    "path_bonus_min_terms": 2,
    "path_bonus_title": true,
    "path_tokens": 1,
    "path_ext_stop": 1,
    "rerank_mode": "none",
    "rerank_n": 30,
    "rerank_weight": 3.0,
    "rerank_requested": null,
    "rerank_effective": "none",
    "rerank_model_available": false,
    "rerank_model_loaded": false,
    "rerank_last_error": null
  },
  "sources": {
    "example-org/RAG": {
      "last_attempt_at": "2026-12-10T22:05:00Z",
      "last_attempt_result": "ok",
      "last_attempt_error": null,
      "last_success_at": "2026-12-10T22:05:00Z",
      "documents": 120,
      "chunks": 340,
      "failed": 0
    }
  },
  "history": {
    "enabled": false,
    "points": 0
  },
  "acl": {
    "enabled": true,
    "keys": 2,
    "unscoped": ["legacy-1a2b3c4d"],
    "scoped": ["team-a"]
  }
}
```

При включённой tenant-изоляции ответ дополнительно содержит секцию
`tenant` — она аддитивна и при выключенной фиче отсутствует:

```json
{"tenant": {"enabled": true}}
```

Замечания:

- `by_repo`/`by_source` — facet-счётчики Qdrant; при сбое facets могут быть `null`
  (статус из-за этого не падает). При включённых именованных ключах со скоупами
  счётчики ограничиваются скоупом запрашивающего ключа: чужая структура
  корпуса (репозитории, источники и их числа) не утекает.
- `by_kb` — аддитивная facet-секция по базам знаний (payload-поле `kb`): форма
  та же, что у `by_source` (`{"<имя базы>": <число точек>}`), секция
  располагается сразу после `by_source`. `null` — сбой facet-вызова (статус не
  падает); пустой объект `{}` — facet отработал, но точек с `kb` нет. Скоуп
  именованных ключей и агрегация по коллекциям principal'а в tenant-режиме —
  как у `by_source`; пустые значения `kb` в ключи не попадают. Ограничение:
  facet требует payload-индекс по полю `kb` — индексатор создаёт его
  идемпотентно при каждом прогоне, но для коллекции, созданной более старой
  версией и ещё не обслуженной текущей, секция деградирует в `null`.
- `history` — состояние индексации истории коммитов: `enabled` — значение
  `RAG_HISTORY_ENABLED` (по умолчанию `false`), `points` — число точек истории в
  коллекции (при включённой tenant-изоляции — сумма по dense-коллекциям
  principal'а). Секция присутствует всегда (аддитивное поле ответа); при сбое
  подсчёта `points` остаётся `null` и статус не падает.
- `acl` — состояние именованных ключей со скоупами: `enabled` — загружен
  ли ACL-файл (`RAG_ACL_FILE`); `keys` — общее число principal'ов (env-ключи +
  файл); `unscoped` — имена ключей полного доступа (legacy), `scoped` — имена
  ключей, у которых хотя бы один скоуп задан; секреты не
  возвращаются никогда, только имена.
- `tenant` — аддитивная секция режима изоляции: `{"enabled": true}`
  присутствует только при включённой пер-арендаторской изоляции
  (`RAG_TENANT_ISOLATION`); при выключенной фиче секции нет и форма ответа
  прежняя. В этом режиме `points`, `by_repo`/`by_source`/`by_kb`, `lexical` и
  `history` агрегируются по коллекциям principal'а, а записи `sources` скрыты
  вне его repo/source-скоупов.
- `rerank_requested` — переключатель панели (control-том), `rerank_effective` — режим,
  который `/search` использует сейчас; `rerank_model_available`/`rerank_model_loaded` —
  наличие и загрузка файлов модели (стадия ленивая), `rerank_last_error` — последняя
  ошибка загрузки/инференса.
- `sources: null`, если `state.json` индексатора недоступен.

Коды ошибок: `401` (ключ), `429` (rate limit или дневная токен-квота principal'а —
эндпоинт входит в набор защищаемых квотами наравне с `/search`), `502` (ошибка
Qdrant; сбой дополнительно журналируется как событие `error`).

## `GET /health`

Единственный эндпоинт без ключа. Проверяет доступность хранилища векторов: вызывает
`collection_info` для основной коллекции; дополнительно сообщает, доступен ли
lexical-канал (`rag/api/routes/health.py`).

```bash
curl -sS http://127.0.0.1:8080/health
```

```json
{"status": "ok", "qdrant": "ok", "lexical": true}
```

При недоступности хранилища — `503` с замаскированным текстом ошибки
(`{"detail": "qdrant: ..."}`).

## `GET /metrics`

JSON-агрегация журнала событий (`rag/api/services/metrics.py`), не прометеевский
формат. Разделы:

- `search` — по каждому периоду `1h`, `24h`, `7d`: `count` (истинный ноль),
  `error_rate`, `median_ms`, `p95_ms`, `tokens_delivered`, `tokens_avg`, `cached_hits`;
  отсутствующее измерение — `null`, а не ноль;
- `indexer` — `heartbeat` (liveness индексатора) и последний `run_progress`
  (`processed`, `added`, `updated`, `skipped`, `errors`; проценты не выдумываются,
  если объём работы заранее неизвестен).

```bash
curl -sS http://127.0.0.1:8080/metrics -H 'x-api-key: <API_KEY>'
```

```json
{
  "search": {
    "generated_at": "2026-12-10T22:10:00Z",
    "1h": {
      "count": 12,
      "error_rate": 0.0,
      "median_ms": 143.2,
      "p95_ms": 310.5,
      "tokens_delivered": 4820,
      "tokens_avg": 401.7,
      "cached_hits": 2
    },
    "24h": {"count": null, "error_rate": null, "median_ms": null, "p95_ms": null,
            "tokens_delivered": null, "tokens_avg": null, "cached_hits": 0},
    "7d": {"count": null, "error_rate": null, "median_ms": null, "p95_ms": null,
           "tokens_delivered": null, "tokens_avg": null, "cached_hits": 0}
  },
  "indexer": {"heartbeat": null, "last_run": null}
}
```

Код ошибки: `401`.

## `GET /metrics/prometheus`

Те же числа в текстовом exposition-формате Prometheus
(`text/plain; version=0.0.4`). Это gauge, а не counter: журнал событий обрезается по
retention, монотонно растущий счётчик был бы неправдой. Метрики:

- `rag_search_requests_total{period}`, `rag_search_errors_total{period}`;
- `rag_search_duration_ms{period,quantile}` (0.5 и 0.95);
- `rag_search_tokens_delivered{period}`, `rag_search_tokens_avg{period}`;
- `rag_search_cache_hits_total{period}`;
- `rag_indexer_last_heartbeat_unix_seconds`;
- `rag_indexer_last_run_{processed,added,updated,skipped,errors}`.

```bash
curl -sS http://127.0.0.1:8080/metrics/prometheus -H 'x-api-key: <API_KEY>'
```

Готовый дашборд Grafana и правила скрейпа — в [`deploy/grafana/`](../deploy/grafana/),
подробнее в [MONITORING.md](MONITORING.md).

## Ограничения и особенности

- **Бюджет 2048 токенов по умолчанию** (`RAG_MAX_CONTEXT_TOKENS`); `max_tokens` запроса
  не может увеличить бюджет, только уменьшить. Токенайзер — tiktoken `o200k_base`.
- **Кэш запросов** (`RAG_SEARCH_CACHE_TTL`, по умолчанию 0 — выключен): одинаковые
  запросы внутри TTL отдаются без пере-эмбеддинга; ключ кэша покрывает `query`,
  `top_k`, `max_tokens`, `filters`, `hybrid`, а также подпись скоупов principal'а
  (`scope_signature()`) и — при включённой tenant-изоляции — набор
  коллекций fan-out'а principal'а: закешированный результат не
  обслуживается ни ключом с другим набором скоупов, ни другим набором коллекций;
  ошибки не кэшируются. Кэш in-memory на
  процесс: не разделяется между репликами и не переживает рестарт
  (`RAG_SEARCH_CACHE_MAX`, по умолчанию 128 записей).
- **Реранкер** выключен по умолчанию (`RAG_RERANK=none`; режимы `none|blend|ce`).
  Режим можно переопределить переключателем панели (control-том `rerank.json`) — см.
  [CONTROL.md](CONTROL.md) и [WEB-PANEL.md](WEB-PANEL.md); фактическое состояние
  модели видно в `/status`. Сбой модели не ломает поиск: сохраняется порядок stage-1.
- **Фильтры и «главная ловушка»** (allow-list `RAG_REPOS`, вложенность `filters`,
  `kb`): см. [AGENTS.md](AGENTS.md), раздел про фильтры.
- **Дедупликация**: в Top-K — по одному чанку на документ (`repo|path`).
- **Junk-пути** (`RAG_JUNK_PATHS`): кандидаты с подозрительными путями (артефакты
  агентов) срезаются до Top-K; счётчик — `junk_dropped`.
- **Бонус графа связей** (`RAG_GRAPH_ENABLED`, по умолчанию включён): связанные файлы
  одного репозитория немного повышаются в выдаче; ошибка графа поиск не ломает.
- **Журналирование**: каждый вызов `/search` пишет событие `search` (включая нулевые
  выдачи и ошибки) и `embed_search`; журнал хранит только обрезанные превью запросов,
  без ключей и полных текстов. Подробнее — [MONITORING.md](MONITORING.md).

## Связанные документы

- [MCP.md](MCP.md) — MCP-обёртка над этим API (13 инструментов, 2 ресурса,
  2 промпта); [integrations.md](integrations.md) — подключение внешних
  инструментов.
- [WEB-PANEL.md](WEB-PANEL.md) — backend панели управления (прокси к этому API,
  управление индексацией и ресурсами).
- SDK: [`sdk/python`](../sdk/python/) и [`sdk/typescript`](../sdk/typescript/) —
  клиентские обёртки; подробности в их README и в [integrations.md](integrations.md).
- [SEARCH.md](SEARCH.md) — как устроен поиск; [CONFIGURATION.md](CONFIGURATION.md) —
  переменные окружения; [TROUBLESHOOTING.md](TROUBLESHOOTING.md) — диагностика.