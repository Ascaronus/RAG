# TAMIR RAG

Векторный поиск по коду, задачам и тест-кейсам. **Строго retrieval-only: без LLM** —
наружу отдаются только релевантные фрагменты из проиндексированных источников.

Развернута на Ubuntu Server 24.04 (стенд `staging.example.com`) в `/opt/tamir-rag`.

## Быстрый старт (свой проект, минимум действий)

Стек не привязан к TAMIR: все источники и хосты — параметры `.env`. Чтобы поднять
его для своего проекта, достаточно пяти шагов.

1. **Сервер с Docker Compose** и ~4 GiB RAM свободно (контракт из README — 10 GiB
   с запасом под тяжёлые корпуса; на меньшем индексация просто идёт медленнее —
   лимиты в `docker-compose.yml` можно урезать).
2. ```bash
   git clone https://github.com/Ascaronus/RAG.git && cd RAG
   cp .env.example .env && chmod 600 .env
   ```
3. **Заполни в `.env` только обязательное** — остальное имеет рабочие дефолты:

   | Переменная | Зачем |
   |---|---|
   | `QDRANT_API_KEY` | придумай длинную случайную строку (секрет БД) |
   | `RAG_API_KEYS` | ещё одна случайная строка (ключ поиска; MCP использует её сам) |
   | `RAG_REPOS` | какие репозитории индексировать, формат `owner/repo:branch` через запятую |
   | `GITHUB_TOKEN` | только для приватных репозиториев; с public-репо можно не задавать |

   Источники YouTrack/Kiwi/веб-страницы **выключены, пока не заданы их
   переменные** — стек стартует и работает только с git. Добавляешь источник
   позже — дописываешь `YOUTRACK_*`, `KIWI_*` или `RAG_WEB_*` в `.env` и
   перезапускаешь индексатор.
4. ```bash
   docker compose up -d --build    # первая индексация стартует сама
   ```
5. **Проверка и подключение:**

   ```bash
   curl -sS http://127.0.0.1:8080/health                                  # живость
   curl -sS -X POST -H "x-api-key: $RAG_API_KEYS" \
        http://127.0.0.1:8080/status                                      # что проиндексировано
   ```

   Для агента (OpenCode/Claude/любой MCP-клиент) — добавь сервер в его конфиг:
   `{"type": "remote", "url": "http://<хост>:8081/mcp"}`. Порт наружу сам по себе
   не публикуй: слушай на loopback/VPN или за реверс-прокси с аутентификацией
   (у MCP-слоя своей аутентификации клиентов нет — ключ API он подставляет сам).

   Порядок поиска и ловушки фильтров — в [`docs/AGENTS.md`](docs/AGENTS.md);
   полный набор Tunables с дефолтами — выше в «Конфигурация» и в `.env.example`.

## Состав

| Сервис | Образ | Ресурсы | Назначение |
|---|---|---|---|
| `rag-qdrant` | `qdrant/qdrant:v1.16.0` | 0.8 CPU / 2048 MiB | Векторная БД (коллекции `code` и `code_lex`, порт наружу не публикуется, api-key) |
| `rag-indexer` | `docker/indexer.Dockerfile` | 1.0 CPU / 4096 MiB | Раз в 5 минут: git + YouTrack + Kiwi TCMS + веб-страницы (белый список), индексация только изменённого (FastEmbed, ONNX, CPU) |
| `rag-api` | `docker/api.Dockerfile` | 0.5 CPU / 3584 MiB | FastAPI: `POST /search`, `POST /status`, `GET /health` (только `127.0.0.1:8080`) |
| `rag-mcp` | `docker/mcp.Dockerfile` | 0.2 CPU / 512 MiB | MCP-сервер: тулзы `search_code`, `list_repos`; транспорт `streamable-http` (`127.0.0.1:8081`) или `stdio` |
| `rag-web` | `docker/web.Dockerfile` | 0.2 CPU / 256 MiB | Серверная часть веб-панели (TB-55): авторизация, роли, прокси к API, control-команды (порт `8082`) |

Суммарный потолок — **2.7 CPU и 10496 MiB RAM**; на хосте рядом живут YouTrack, Kiwi TCMS,
Postgres и GitHub-раннер, поэтому лимиты фиксированы. CPU-потолки выставлены по замеру
троттлинга, RAM-потолки подняты после замера свободного memory budget хоста (ревизия
06.12.2026: прежний контракт — 2.2 CPU / 7680 MiB; подъём проведён под сравнение
альтернативной модели эмбеддингов, сама модель по итогам свипа не сменилась).

## Структура репозитория

Единый Python-пакет `rag/`: все сервисы делят один код, Docker-образы собираются
из корня репозитория (`docker-compose.yml`: `context: .`, `dockerfile: docker/*.Dockerfile`).

```
rag/
  config.py qdrant.py lexical.py secrets.py chunking.py  # общие модули (одна копия)
  api/         # HTTP API поиска/статуса (FastAPI): main, routes/, services/
  indexer/     # инкрементальный индексатор: main, sync, indexing, store, state,
               # sources/ (git/YouTrack/Kiwi/web), extractors/ (PDF/Office)
  mcp/         # MCP-сервер (тонкий прокси к API)
  web/         # серверная часть веб-панели (auth, control, агрегация) — API-only
docker/        # Dockerfile'ы сервисов + закреплённые requirements
tests/         # pytest: чанкинг, секреты, lexical/RRF, фильтры, бюджет, HTTP-контракт
eval/          # golden set и замеры качества поиска
```

Запуск сервисов: `uvicorn rag.api.main:app` (API), `python -m rag.indexer`
(индексатор), `python -m rag.mcp` (MCP), `uvicorn rag.web.main:app` (панель).
Модуль lexical-канала — одна копия
(`rag/lexical.py`): до разделения на пакеты он дублировался в `api/` и `indexer/`
и согласованность проверялась сверкой md5; теперь расходимость невозможна
по построению.

## Источники

| Источник | Что индексируется | Коннектор |
|---|---|---|
| git | `your-org/qa-automation`, `your-org/app` | GitHub Contents API, клон в том `rag-repos` |
| YouTrack | задачи проекта `SHORTNAME` (`youtrack.example.com`) | REST, Bearer-токен (`rag/indexer/sources/youtrack.py`) |
| Kiwi TCMS | тест-кейсы QA (`tcms.example.com`) | JSON-RPC 2.0 (`rag/indexer/sources/kiwi.py`) |
| web | страницы белого списка `RAG_WEB_URLS` (обход только внутри хоста/префикса путей из списка) | trafilatura, Basic-auth, robots.txt (`rag/indexer/sources/web_pages.py`) |

Источник включается только если заданы его переменные из `.env` — иначе стек работает без него.
Секреты, `.env`, токены и бинарники не индексируются.

## Контракт

- Эмбеддинги: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384 измерения,
  ru/en/sr), FastEmbed + ONNX Runtime, CPU, `OMP_NUM_THREADS=1`, кэш модели — том `rag-embed-cache`.
  Альтернатива (`paraphrase-multilingual-mpnet-base-v2`, 768 измерений) сравнена в теневой
  коллекции: преимущество в пределах шума, при этом индексация в 2,7× медленнее — оставлена
  MiniLM-L12 (подробности и триггеры пересмотра — [`CHANGE-PLAN.md`](CHANGE-PLAN.md)).
- Identity чанка — `sha256` содержимого: upsert по нему, сироты вычищаются после успешного
  эмбеддинга, поэтому сбой цикла не теряет точки.
- Top-K по умолчанию 3; бюджет ответа — **2048 токена**, посчитанных реальным токенайзером
  (`tiktoken` `o200k_base`), а не символами.
- Доступ к API — заголовок `x-api-key`. Qdrant доступен только из сети `tamir-rag-net`.
- Индексатор не пересоздаёт коллекцию без `RAG_ALLOW_RECREATE=1`.

### Тело запроса `POST /search`

```json
{"query": "…", "top_k": 3, "max_tokens": 2048, "hybrid": true,
 "filters": {"repo": "…"} }
```

`filters` — вложенный объект (`{"repo": …}` или `{"source": …}`), не корень запроса.

### Ответ `/search`

```json
{"query": "…", "tokens": 512, "budget": 2048, "hybrid": true,
 "dense_hits": 24, "lexical_hits": 24, "merged": 28, "junk_dropped": 0,
 "hydrated": 3,
 "results": [{"rank": 1, "id": "…", "score": 0.016, "rrf": 0.016,
   "dense_rank": 1, "lex_rank": null, "lex_score": null, "path": "…",
   "repo": "…", "chunk": 0, "source": "git", "kind": "file", "title": "…",
   "text": "…", "commit": "…", "url": "…", "tokens": 88, "truncated": false}]}
```

Ключа `hits` нет. `tokens` у хита — число токенов в `text`; `tokens` верхнего уровня —
сумма по ответу, она никогда не превышает `budget`. `hydrated` — сколько хитов, найденных
только lexical-каналом, получили текст из dense-коллекции: в `code_lex` поля `text` нет,
и без дозаполнения такие хиты приходили с пустым фрагментом.

### Ответ `POST /status`

`{"collection", "points", "indexed", "embed_model", "embed_dim", "max_context_tokens",
"by_repo", "by_source", "lexical", "search", "sources"}`. Репо́зитории — в `by_repo`
(`{"owner/repo": 8080, …}`), источники — в `by_source` (`{"git": …, "youtrack": …,
"kiwi": …, "web": …}`). Ключа `repos` нет.

`sources` (TB-55, additive) — по каждому источнику (git-репозиторий или `имя:slug`)
время и результат последней попытки (`last_attempt_at`, `last_attempt_result`:
`ok`/`partial`/`error`, `null` пока цикл идёт), время последней **полностью** успешной
проверки (`last_success_at`; проверка без изменений — тоже успех; `null` до первого
успеха) и последние `documents`/`chunks`/`failed`. Если state индексатора недоступен —
`null` (отсутствующее измерение не ноль). Время — UTC ISO-8601.

### Транспорт MCP

`MCP_TRANSPORT=streamable-http` (дефолт, порт `MCP_PORT`) или `MCP_TRANSPORT=stdio` —
клиент запускает контейнер с `-i` и общается через stdin/stdout:

```json
{"command": "docker", "args": ["run", "-i", "--rm", "--env-file", ".env", "rag-mcp"]}
```

У POST-эндпоинтов RAG нет `GET /health` на `/mcp`: `GET /mcp` у StreamableHTTP-транспорта
законно отвечает `406 Not Acceptable`, а не `404`.

## Конфигурация

Все настройки — в `.env` (полный набор с комментариями — в [`.env.example`](.env.example)).
Ключевые переключатели качества поиска:

| Переменная | Дефолт | Назначение |
|---|---|---|
| `RAG_CHUNK_TOKENS` / `RAG_MIN_CHUNK_TOKENS` / `RAG_MAX_CHUNKS_PER_FILE` | 96 / 8 / 256 | таксономия чанков (`CHUNKER_VERSION` в её имени) |
| `RAG_MAX_CONTEXT_TOKENS` | 2048 | бюджет ответа, считается реальным токенайзером |
| `RAG_LEX_ENABLED` / `RAG_LEX_WEIGHT` / `RAG_LEX_LIMIT` | 1 / 2.0 / 128 | lexical-канал и его вес в RRF |
| `RAG_LEX_DEFAULT` | 1 | 0 — dense по умолчанию, гибрид только по `hybrid: true`; 1 — гибрид всегда |
| `RAG_RRF_K` / `RAG_RRF_K_DENSE` / `RAG_RRF_K_LEX` | 60 / 20 / 60 | сглаживание RRF; отдельные k для dense- и lex-рангов |
| `RAG_PATH_BONUS` / `RAG_PATH_BONUS_CAP` | 3.0 / 0 | бонус за совпадение терминов запроса с путём/заголовком; 0 — выключен; CAP=0 — без потолка (потолок > 0 ухудшает recall) |
| `RAG_PATH_BONUS_MIN_TERMS` / `RAG_PATH_BONUS_TITLE` | 1 / 1 | сколько терминов должно совпасть; учитывать ли заголовок карточки |
| `RAG_PATH_TOKENS` / `RAG_PATH_EXT_STOP` | 1 / 1 | разбор пути по `_`, `-`, `/`, `.` и camelCase (`rate limit` находит `rate_limit.py`) и отсев расширений/служебных сегментов из этих терминов |
| `RAG_SEARCH_FETCH_MULT` / `RAG_SEARCH_FETCH_MIN` | 8 / 128 | ширина dense-выборки перед RRF и дедупом (жёсткий потолок 256) |
| `RAG_JUNK_PATHS` | пусто | подстроки путей для отсева мусора; пусто = фильтр выключен |
| `MCP_TRANSPORT` / `MCP_PORT` / `RAG_API_URL` | `streamable-http` / 8081 / `http://api:8080` | транспорт MCP и адрес API |

Значения в таблице — рабочие: ранжирование подобрано офлайн-свипом и зафиксировано
живым прогоном против API (см. [`eval/README.md`](eval/README.md)). Ответ `/search`
возвращает поле `boost` — множитель ранжера, применённый к чанку (его нет, если он
равен 1.0), а `/status` — блок `search` с фактическими параметрами ранжирования.

Эти переменные читаются из `.env` через `env_file`, отдельной записи в
`docker-compose.yml` не требуется: достаточно дописать строку в `.env` и перезапустить
сервис.

## Чанкирование и lexical-канал

- Чанк — **96 токенов** (`RAG_CHUNK_TOKENS`), минимум 8, максимум 256 чанков на файл.
  Окно эмбеддинга у этой модели — 128 токенов: чанк длиннее окна теряет хвост, поэтому
  96, а не «сколько влезает в контекст».
- Границы режутся по структуре файла (для кода — по блокам), а не по символам.
- Если файл изменён (`sha256` не совпал) **или** версия чанкера в `state.json` отличается
  от `CHUNKER_VERSION` файла — файл перемалывается целиком. Это позволяет менять правила
  чанкования без ручных переустановок.
- Секреты вырезаются из текста до чанкования: значения заменяются на `[REDACTED]`, а файл
  остаётся в индексе. Раньше файл целиком выбрасывался по «похожести» содержимого на
  секрет — из индекса пропадали вполне рабочие исходники.
- Lexical-канал — **отдельная** sparse-коллекция `code_lex` с теми же id чанков: в
  Qdrant 1.16 нельзя добавить sparse-вектор в существующую коллекцию, а `prefetch`+`fusion`
  в одном запросе не работают. Слияние — RRF на стороне API, вес lexical-канала
  `RAG_LEX_WEIGHT`. BM25 считается на стороне индексатора, IDF — на стороне Qdrant
  (`modifier: "idf"`).

## Журнал событий и метрики (TB-55)

Наблюдаемость стек получает через append-only журнал событий (том `rag-events`,
JSONL по дням, ротация и удаление файлов старше `RAG_EVENTS_RETENTION_DAYS`,
по умолчанию 7 дней). Писатель у потока один — блокировок между контейнерами нет:

| Поток | Пишет | События |
|---|---|---|
| `api` | rag-api | `search` (на каждый вызов, включая нулевые выдачи и ошибки), `embed_search` (вызов MiniLM), `error` |
| `indexing` | rag-indexer | `doc_upsert` (только added/updated — неизменившиеся не попадают), `embed_index`, `run_progress`, `error` |

Правила журнала: ключи, токены и заголовки авторизации не пишутся никогда; текст
запроса хранится только как вырезанный от секретов и обрезанный превью (доступ к
полным текстам — отдельное право, журнал его не выдаёт); сбой записи события не
ломает сервис. `request_id`/`run_id` связывают ответ, события и серверный лог
(`run_id` печатается в логе индексатора на каждый цикл).

`GET /metrics` (за `x-api-key`) агрегирует журнал: по каждому периоду 1ч/сутки/
неделя — `count`, `error_rate`, `median_ms`, `p95_ms` запросов; отсутствующее
измерение — `null`, а не ноль. Плюс блок `indexer`: heartbeat-файл (живость:
пишется в начале и конце каждого цикла) и последний `run_progress`
(обработано/добавлено/изменено/пропущено/ошибок; `total: null`, если объём
работы заранее неизвестен — проценты не выдумываются).

Канал запроса маркируется заголовком `X-RAG-Channel` (`mcp`/`web`/`api`) и
попадает в каждое search-событие: MCP проставляет его сам.

## Control plane (TB-55)

Управление сервисами — через маленькие JSON-файлы на общем томе `rag-control`
(`RAG_CONTROL_DIR`): индексатор — poll-цикл без HTTP-эндпоинта, а API не должен
открывать привилегированный порт. Один писатель на файл — блокировки не нужны.

| Файл | Пишет | Читает | Содержание |
|---|---|---|---|
| `pause.json` | web | indexer | пауза/возобновление индексации: цикл пропускается, незавершённый — останавливается на сохранённой границе батча (прогресс сохранён, поиск работает по существующему индексу) |
| `trigger.json` | web | indexer | запуск синхронизации/полной переиндексации (`scope: all\|source`, `full`): state-запись источника сбрасывается, всё переиндексируется |
| `ack.json` | indexer | web | результат последней команды (`command_id`, `result`, `message`): повторный клик с тем же id никогда не выполняется дважды |
| `rerank.json` | web | api | запрошенный режим реранкера (`none\|blend\|ce`); переживает рестарт API, поверх env-дефолта |
| `audit.jsonl` | web | web | append-only аудит: инициатор, время, компонент, параметры, результат каждой команды |

Docker-операции (`start`/`stop`/`restart`/`status`) выполняет web-сервис через
docker.sock, но только по allow-list'у операций и сервисов (`rag/control.py`:
`ALLOWED_DOCKER_OPS`/`ALLOWED_SERVICES`) — «сырого» docker-вызова панель не
получает. Доступ к сокету равнозначен root на хосте, поэтому панель не
публикуется в открытый интернет (Tailscale/loopback, reverse proxy с auth).
Права проверяются на сервере: `x-api-key` RAG остаётся в `.env` веб-сервиса и
никогда не уходит в браузер.

`/status` additive-дополнён: `rerank_requested` (переключатель панели, `null`
если не задан) и `rerank_effective` (режим, реально используемый поиском
сейчас) — запрошенное и фактическое состояние видны отдельно.

## Веб-панель: серверная часть (TB-55)

Сервис `rag-web` (порт 8082) — только backend, фронтенд в этом репозитории
не живёт. Авторизация обязательна для панели и её API: сессии — подписанные
cookie (`RAG_WEB_SESSION_SECRET`, поворот секрета разлогинивает всех),
роли `view`/`manage`, отдельное право `sensitive` на полные тексты запросов
и детали ошибок в журнале (без него превью и сообщения заменяются на
`[redacted]`, форма ответов не меняется). Права проверяются на сервере для
каждого привилегированного запроса — фронтенду не доверяем.

`x-api-key` RAG читается веб-сервисом из `.env` и подставляется при прокси-
запросах к API (`/api/status`, `/api/metrics`, канал `X-RAG-Channel: web`);
в браузер он никогда не уходит. Docker-команды (`start`/`stop`/`restart`)
выполняются по allow-list'у из `rag/control.py` и попадают в аудит
(`GET /control/audit`). Пользователи — в `RAG_WEB_USERS` (JSON, хэш пароля
генерирует `python -m rag.web.tools <password>`); вход ограничителем
10 неудачных попыток за 5 минут на IP.

## Агенту

Как подключаться, какие тулзы использовать и какие ловушки у фильтров — в
[`docs/AGENTS.md`](docs/AGENTS.md). Файл написан для агента (Claude / Codex / любой
MCP-клиент) и рассчитан на то, что его положат к себе в проект как `AGENTS.md`.

## Тесты

```bash
pip install -e ".[dev]"
pytest
```

Тесты покрывают чистую логику: чанкинг и окно эмбеддингов, вырезание секретов,
lexical-канал (RRF, path bonus), фильтры запроса, токен-бюджет, HTTP-контракт
(ключи, валидация) — без Qdrant и модели. Интеграция с живым Qdrant и замеры
качества — в `eval/`.

## Изменение качества

`eval/gs_eval.py` — замер по golden set'у: `recall@1/3/5`, MRR, промахи, сравнение
dense и hybrid. Методика и правила составления набора — в [`eval/README.md`](eval/README.md).

```bash
RAG_API_KEY=... python3 eval/gs_eval.py
```

## Deploy

```bash
cp .env.example .env   # заполнить ключи
docker compose up -d --build
```

Проверка после деплоя:

```bash
curl -sS http://127.0.0.1:8080/health
curl -sS -X POST -H "x-api-key: $RAG_API_KEYS" http://127.0.0.1:8080/status
```

Подробный план развития и принятые решения — в [`CHANGE-PLAN.md`](CHANGE-PLAN.md).
