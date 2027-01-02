[← Документация](README.md)

# Архитектура

RAG — self-hosted поисковый сервис (retrieval-only): он индексирует код, задачи трекеров,
тест-кейсы, документацию, логи и веб-страницы и возвращает по запросу релевантные
фрагменты с адресом и ссылкой в исходную систему. Генеративной LLM внутри нет:
эмбеддинги строятся компактной моделью на CPU, а что делать с найденными фрагментами —
решает тот, кто запросил (человек или внешний агент).

Описание стека построено по коду: [`docker-compose.yml`](../docker-compose.yml),
пакет `rag/`, [`pyproject.toml`](../pyproject.toml), [`VERSION`](../VERSION).
История принятых решений и план развития — в [`CHANGE-PLAN.md`](../CHANGE-PLAN.md);
ниже описано только то, что реализовано.

## Принципы

- **Retrieval-only.** Никакой генерации: только фрагменты из источников, у каждого
  проверяемый адрес (репозиторий/файл/чанк или id задачи) и `url` в исходную систему.
  Ответ укладывается в бюджет токенов, посчитанный реальным токенайзером
  (tiktoken `o200k_base`, [`rag/config.py`](../rag/config.py), по умолчанию 2048).
- **CPU-only.** Эмбеддинги — FastEmbed/ONNX на CPU
  (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, 384 измерения,
  ru/en/sr; `EMBED_MODEL`/`EMBED_DIM`). GPU не требуется.
- **Self-hosted.** Всё разворачивается одной командой `docker compose` на своём
  сервере; образы сервисов публикуются в GHCR, есть tar/deb-пакеты и Helm chart
  ([`scripts/`](../scripts/), [`deploy/k8s/`](../deploy/k8s/)).
- **Конфигурация без кода.** Источники, качество поиска, ресурсы, пользователи панели —
  всё через `.env` (образец — [`.env.example`](../.env.example)); полный набор
  переменных — в [CONFIGURATION.md](CONFIGURATION.md).

## Компоненты стека

![Архитектура RAG](../assets/brand/rag-architecture.png)

По умолчанию поднимаются пять ролей (compose-проект `tamir-rag`, сеть
`tamir-rag-net`):

| Сервис | Образ / запуск | Порт | Лимиты | Назначение |
|---|---|---|---|---|
| `rag-qdrant` | `qdrant/qdrant:v1.16.0` | не публикуется (только внутри сети) | 0.8 CPU / 2048 MiB | векторная БД |
| `rag-indexer` | `docker/indexer.Dockerfile`, `python -m rag.indexer` | нет | 1.0 CPU / 4096 MiB | инкрементальная индексация источников |
| `rag-api` | `docker/api.Dockerfile`, `uvicorn rag.api.main:app` | `127.0.0.1:8080` | 0.5 CPU / 3584 MiB | REST API поиска и статуса |
| `rag-mcp` | `docker/mcp.Dockerfile`, `python -m rag.mcp` | `${RAG_BIND_IP:-127.0.0.1}:8081` | 0.2 CPU / 512 MiB | MCP-сервер (тонкий прокси к API) |
| `rag-web` | `docker/web.Dockerfile`, `uvicorn rag.web.main:app` | `${RAG_BIND_IP:-127.0.0.1}:8082` → контейнер :8080 | 0.2 CPU / 256 MiB | backend веб-панели |
| `rag-proxy` *(опциональный)* | `docker/proxy.Dockerfile`, `python -m rag.dockerproxy` | не публикуется (unix-сокет на томе `rag-proxy-sock`) | 0.1 CPU / 64 MiB | scoped-прокси docker-операций панели (RAG-74; compose-профиль `docker-proxy`, по умолчанию выключен) |

Суммарно по сервисам — **2.7 CPU и 10496 MiB (≈ 10.25 ГиБ)**. Это лимиты контейнеров
из [`docker-compose.yml`](../docker-compose.yml), а не фактическое потребление и не
жёсткий потолок: фактическое потребление зависит от нагрузки, лимиты настраиваются
(в допустимом диапазоне) через панель — см. [RESOURCES.md](RESOURCES.md).

```mermaid
flowchart TB
    subgraph src["Источники данных"]
        git["GitHub (RAG_REPOS)"]
        gl["GitLab"]
        yt["YouTrack (+ вложения)"]
        jira["Jira"]
        kiwi["Kiwi TCMS"]
        conf["Confluence"]
        logs["лог-файлы"]
        websrc["веб-страницы (белый список)"]
    end

    subgraph stack["Стек docker compose (сеть tamir-rag-net)"]
        indexer["rag-indexer<br/>poll-цикл, расписание"]
        api["rag-api<br/>:8080, x-api-key"]
        mcp["rag-mcp<br/>:8081, /mcp"]
        panel["rag-web<br/>backend панели :8082"]
        qdrant[("rag-qdrant v1.16.0<br/>:6333, только внутри сети")]
    end

    clients["Агенты и клиенты"]
    ctl[("том rag-control<br/>команды, ack, аудит")]
    ev[("том rag-events<br/>журнал событий JSONL")]
    repos[("том rag-repos<br/>клоны, state.json, graph.json")]

    git --> indexer
    gl --> indexer
    yt --> indexer
    jira --> indexer
    kiwi --> indexer
    conf --> indexer
    logs --> indexer
    websrc --> indexer

    indexer -->|"upsert точек"| qdrant
    indexer --> repos
    indexer --> ev
    api -->|"dense/sparse поиск"| qdrant
    api -.->|"graph.json (ro)"| repos
    api --> ev
    mcp -->|"POST /search, POST /status"| api
    panel -->|"GET /api/status, GET /api/metrics"| api
    panel -->|"пишет команды"| ctl
    ctl -->|"читает pause/trigger/rerank"| indexer
    ctl -.->|"читает rerank.json (ro)"| api
    panel -.->|"читает журнал (ro)"| ev

    clients --> mcp
    clients --> api
    clients --> panel
```

### Тома

| Том | Содержимое | Кто использует |
|---|---|---|
| `rag-qdrant-data` | хранилище Qdrant | `rag-qdrant` |
| `rag-embed-cache` | кэш моделей FastEmbed (`FASTEMBED_CACHE_PATH=/root/.cache/fastembed`) | indexer, api |
| `rag-repos` | клоны репозиториев, `state.json`, `claims/`, `graph.json` | indexer (rw), api (ro, freshness и граф) |
| `rag-events` | append-only журнал событий (JSONL по дням) и heartbeat | писатели: api, indexer; читатель: web (ro) |
| `rag-control` | JSON-файлы команд/ack и аудит control plane | писатель: web; читатели: indexer, api (ro) |
| `rag-proxy-sock` *(опциональный)* | unix-сокет scoped-прокси docker-операций (RAG-74) | профиль `docker-proxy`: proxy (слушает), web (подключается) |
| `rag-sqlite-data` *(опциональный)* | единый SQLite-файл индекса | закомментирован в compose; включается вместе с `RAG_VECTOR_BACKEND=sqlite` (один volume `/data` в indexer и api) |

Кроме того, api монтирует host-каталог `./rerank-model` (веса stage-2 реранкера,
вне git; этап выключен, пока не задан `RAG_RERANK`), а web монтирует
`/var/run/docker.sock` для allow-list'ных docker-операций (см. «Контрольная
плоскость»). В режиме прокси (RAG-74, фиче-флаг — по умолчанию выключен) сокет
web не достаётся: его держит scoped-прокси `rag-proxy` (compose-профиль
`docker-proxy`), а панель ходит к демону через unix-сокет на приватном томе
`rag-proxy-sock`; подробности и allow-list — [SECURITY.md](SECURITY.md).

## Потоки данных

### Индексация

Цикл индексатора (`rag/indexer/main.py` → `sync.py::sync_all` → `indexing.py`):
ожидание хранилища, загрузка модели эмбеддингов, затем poll-циклы с интервалом
`RAG_SYNC_INTERVAL_SEC` (fallback — `RAG_POLL_SECONDS`, по умолчанию 300 c) и
опциональным активным окном `RAG_SYNC_WINDOW` ("HH:MM-HH:MM", локальное время;
вне окна цикл не стартует, heartbeat сообщает `window-paused`).

Источники подключаются коннекторами (`rag/indexer/sources/`, реестр
`@register_source`): GitLab, YouTrack (+ вложения `youtrack_att.py`), Jira,
Kiwi TCMS (JSON-RPC), Confluence, лог-файлы, веб-страницы белого списка.
Источник включается переменными из `.env`; без них фабрика возвращает `None`
и источник не участвует в цикле. Git — встроенный источник: цикл ведёт
`sync.py` по списку `RAG_REPOS` (клон/pull через git), а его git-механика
(`gitops.py`) лежит в `rag/indexer/sources/` рядом с остальными коннекторами.
Документы (PDF/Office/ODF/RTF/EPUB/сканы и изображения) проходят через
экстракторы (`rag/indexer/extractors/`: `pdf.py`, `office.py`, stdlib-экстракторы
`odf.py`/`rtf.py`/`epub.py`, `images.py` и опциональный OCR —
`ocr.py` при заданном `RAG_OCR_URL`; эндпоинтом может служить внешний сервис
или встроенный локальный sidecar на Tesseract — `rag-ocr`, compose-профиль
`ocr`). Бэкенды заменяемых компонентов поиска
(эмбеддинги, реранкер, обработчики документов) создаются через реестр
провайдеров (`rag/providers/`): см. [PROVIDERS.md](PROVIDERS.md).

Порядок записи намеренный (`rag/indexer/indexing.py`): источник истины — sha256
содержимого; id чанка content-addressed (`uuid5(sha256(text))`) — повтор не
порождает дублей; сначала все эмбеддинги и upsert, и только потом удаление старых
чанков файла; сбой эмбеддинга оставляет файл в прежнем состоянии, следующий цикл
повторит. Инкрементальность, дедупликация по отпечатку нормализованного текста
(`RAG_DEDUP`), чанкинг (96 токенов, `RAG_CHUNKING=fixed|adaptive`), kb-теги
(`RAG_KB_MAP`), граф связей (`graph.json`) и зачистка сирот — в `sync.py`.
Состояние — `state.json` на томе `rag-repos` (в distributed-режиме —
`state.<worker_id>.json` и файлы клеймов `claims/`). События цикла (`doc_upsert`,
`embed_index`, `run_progress`, `error`, `doc_duplicate`) пишутся в поток `indexing`
журнала; итоги цикла уходят в webhooks/Telegram (`rag/notify.py`, по умолчанию
выключено). Опционально (`RAG_HISTORY_ENABLED`, по умолчанию выключена)
индексируется история git-коммитов и веток — в ту же коллекцию; дефолтный поиск
возвращает при этом только актуальное состояние источников. Подробности —
в [INDEXING.md](INDEXING.md) и [SOURCES.md](SOURCES.md).

```mermaid
flowchart LR
    src["источники<br/>(git, трекеры, TCMS, логи, web, REST API)"] --> conn["коннекторы<br/>rag/indexer/sources/"]
    conn --> extract["извлечение текста<br/>pdf / office / odf / rtf / epub / OCR (опционально)"]
    extract --> scrub["вырезание секретов<br/>rag/secrets.py"]
    scrub --> chunk["чанкинг (96 токенов)<br/>rag/chunking.py"]
    chunk --> embed["эмбеддинги<br/>FastEmbed/ONNX или внешний API (провайдер)"]
    embed --> store["запись в хранилище<br/>Qdrant: code + code_lex<br/>или SQLite: points + FTS5"]
    store --> state["state.json / claims<br/>graph.json, kb-теги"]
    state --> journal["события в rag-events<br/>(поток indexing)"]
    journal --> notify["webhooks / Telegram<br/>(опционально)"]
```

### Поиск

Пайплайн (`rag/api/services/search.py::run_search`): запрос проходит проверку
`x-api-key`, затем опциональный кэш идентичных запросов (`RAG_SEARCH_CACHE_TTL`,
выключен по умолчанию), детерминированное словарное расширение
(`RAG_QUERY_EXPANSION`, выключено), построение фильтров (`repo`, `source`,
`kind`, `kb`, `path_prefix`, allow-list `RAG_REPOS`). Далее два канала:

1. **dense** — косинус по вектору запроса в коллекции `code` (выборка с запасом:
   `RAG_SEARCH_FETCH_MULT`/`RAG_SEARCH_FETCH_MIN`);
2. **lexical** — BM25 по sparse-коллекции `code_lex` (включается, когда запрос
   просит гибрид или `RAG_LEX_DEFAULT=1`, и коллекция доступна).

Дальше — слияние **RRF** с отдельными константами `k` для каналов
(`RAG_RRF_K_DENSE`/`RAG_RRF_K_LEX`) и весом лексического (`RAG_LEX_WEIGHT`),
бонус за совпадение терминов запроса с путём/заголовком (`RAG_PATH_BONUS`),
стадия точного идентификатора (`RAG_EXACT_ID_BONUS`, по умолчанию 2.0:
запрос с голым идентификатором вида `TB-61` поднимает точное совпадение в топ),
гидратация текстов lexical-находок, бонус графа связей (`RAG_GRAPH_ENABLED`,
`graph.json`), опциональный реранкер stage-2 (`RAG_RERANK=none|blend|ce`; режим
разрешается на каждый запрос: файл control plane переопределяет env-дефолт),
отсев мусорных путей (`RAG_JUNK_PATHS`) и укладка в бюджет токенов
(`RAG_MAX_CONTEXT_TOKENS`). Каждый вызов даёт событие `search` в журнале
(`request_id` связывает ответ, журнал и серверный лог). Подробности и метрики
качества — в [SEARCH.md](SEARCH.md) и [API.md](API.md).

![Поисковый конвейер](../assets/brand/rag-search-pipeline.png)

```mermaid
flowchart LR
    rq["запрос + x-api-key"] --> cache{"кэш запросов,<br/>TTL > 0?"}
    cache -->|"да"| resp
    cache -->|"нет"| exp["расширение запроса<br/>словарь (опционально)"]
    exp --> filt["фильтры: repo, source,<br/>kind, kb, path_prefix"]
    filt --> dense["dense-канал<br/>векторный поиск (code)"]
    filt --> lex["lexical-канал<br/>BM25 (code_lex, опционально)"]
    dense --> rrf["слияние RRF"]
    lex --> rrf
    rrf --> pb["бонус пути/заголовка<br/>(RAG_PATH_BONUS)"]
    pb --> hydra["гидратация текстов<br/>lexical-находок"]
    hydra --> gb["бонус графа связей<br/>(graph.json, опционально)"]
    gb --> rerank["реранкер stage-2<br/>(none/blend/ce, опционально)"]
    rerank --> budget["бюджет токенов<br/>tiktoken o200k_base"]
    budget --> resp["результаты:<br/>текст, адрес, url, request_id"]
```

### Провайдеры поиска (внешние RAG-движки)

Тот же `POST /search` умеет маршрутизироваться не только во встроенный
конвейер, но и во внешние RAG-движки (или несколько сразу) и сливать
результаты. Это универсальный интерфейс провайдеров поиска — пакет
[`rag/retrieval/`](../rag/retrieval/): версионированный контракт, реестр
адаптеров (`local` — встроенный пайплайн, `http_json` — любой сторонний
JSON-over-HTTP движок), оркестратор (параллельный fan-out под одним общим
дедлайном, circuit breaker, ACL-гейт до исходящего вызова) и слияние
(кросс-провайдерная дедупликация + RRF по рангам). План провайдеров
конфигурируется (`RAG_RETRIEVAL_PROVIDERS` / файл панели) и применяется без
рестарта; без конфигурации поведение и форма ответа не меняются.
Подробности — [RETRIEVAL.md](RETRIEVAL.md).

## Контрольная плоскость

Управление сервисами — через маленькие JSON-файлы на общем томе `rag-control`
(`RAG_CONTROL_DIR`, по умолчанию `/control`), а не через HTTP: индексатор —
poll-цикл без HTTP-эндпоинта, а API не должен открывать привилегированный порт.
Один писатель на файл — блокировки не нужны (`rag/control.py`).

| Файл | Пишет | Читает | Содержание |
|---|---|---|---|
| `pause.json` | web | indexer | пауза/возобновление: цикл останавливается на сохранённой границе батча |
| `trigger.json` | web | indexer | запуск синхронизации/полной переиндексации (`command_id`, `scope`, `full`) |
| `ack.json` | indexer | web | результат последней команды; ack по `command_id` — повторный клик не выполняется дважды |
| `rerank.json` | web | api | запрошенный режим реранкера (`none`/`blend`/`ce`); переживает рестарт API |
| `resources.json` | web | web | выбранные лимиты CPU/RAM; пере-применяются при старте панели |
| `audit.jsonl` | web | web | append-only аудит: инициатор, время, команда, параметры, результат |

Docker-операции (`start`/`stop`/`restart`/`status`, применение лимитов через
`docker update`) выполняет web-сервис, но каждая операция проверяется по
allow-list'у (`rag/control.py`: `ALLOWED_DOCKER_OPS` × `ALLOWED_SERVICES` =
qdrant/indexer/api/mcp/web; исполнитель — `rag/web/dockerctl.py`, docker CLI с
таймаутом). «Сырого» docker-вызова панель не получает. По умолчанию вызовы идут
через docker.sock, смонтированный в web; при включённом прокси (RAG-74,
фиче-флаг — по умолчанию выключен) тот же CLI через `DOCKER_HOST` ходит в
scoped-прокси `rag-proxy` (`rag/dockerproxy.py`), который пропускает к демону
только allow-list'ные операции панели и остальное отвергает кодом 403 до
обращения к демону (fail-closed). Доступ к сокету равнозначен root на хосте,
поэтому панель не публикуется в открытый интернет. Подробности —
в [CONTROL.md](CONTROL.md) и [SECURITY.md](SECURITY.md).

## Хранилище

Оба сервиса (indexer и api) работают через фасад `VectorStore`
(`rag/store.py`): бэкенд выбирается переменной `RAG_VECTOR_BACKEND`.

**Qdrant (по умолчанию).** Коллекция dense — `code` (`RAG_COLLECTION`),
коллекция лексического канала — `code_lex` (`RAG_LEX_COLLECTION`, sparse-вектор
с именованным полем; отдельная коллекция выбрана, потому что Qdrant 1.16.0 не
позволяет добавить sparse-вектор в уже созданную коллекцию — см. комментарий в
`rag/lexical.py`). Точный клиент — `rag/qdrant.py` (stdlib only). Ключ
`QDRANT_API_KEY` передаётся заголовком `api-key`; Qdrant наружу не публикуется.
Несколько embedding-моделей (`RAG_EMBED_MODELS`, JSON-список) — это отдельная
коллекция на модель (`code_<name>` или явный ключ `collection`); индексатор
создаёт все запланированные коллекции при старте и пишет каждый чанк во все
них (один проход чанкизации, по проходу эмбеддинга на модель), а поиск
умеет выбрать модель или разойтись по нескольким со слиянием выдачи — см.
[INDEXING.md](INDEXING.md) и [SEARCH.md](SEARCH.md). История (коммиты/ветки)
живёт в коллекции дефолтной записи. Мультизапись несовместима с
tenant-изоляцией и openai-бэкендом (индексатор отказывается стартовать при
такой комбинации). Сравнение моделей не требует даунтайма стека.
Смена активного плана по blue-green-схеме реализована (`RAG_BLUEGREEN`):
имена коллекций из конфигурации — алиасы Qdrant, полная переиндексация
(`full: true`) строит новую физическую версию `<имя>__v<N>` и переключает
все алиасы одним атомарным батчем, откат (`action: "bg_rollback"`)
возвращает алиасы на предыдущую закоммиченную версию. Схема, ограничения
и миграция легаси-коллекции — в [INDEXING.md](INDEXING.md).

**SQLite (опциональный, `RAG_VECTOR_BACKEND=sqlite`).** Весь индекс — в одном
SQLite-файле (`RAG_VECTOR_SQLITE_PATH`, по умолчанию `/data/rag.sqlite`; indexer
и api должны монтировать один и тот же volume). Dense-поиск — brute-force косинус
на чистом Python (для тысяч чанков), lexical-канал — FTS5 (при отсутствии FTS5 в
сборке — fallback на токенное пересечение); отдельных sparse-коллекций нет,
Qdrant-специфичные операции (payload-индексы, snapshot, lex-зеркало) — no-op.
Ограничения детально — в [AGENTS.md](AGENTS.md) и [CONFIGURATION.md](CONFIGURATION.md).

## Безопасность как часть архитектуры

- **API-ключи.** `RAG_API_KEYS` (через запятую) / `RAG_API_KEY`; плейсхолдеры вида
  `change-me` отклоняются, без валидного ключа API не стартует
  (`not_configured`). `GET /health` — единственный эндпоинт без ключа;
  `POST /search`, `POST /status`, `GET /metrics`, `GET /metrics/prometheus` — за
  ключом (`x-api-key`); при включённой памяти агентов (`RAG_LESSONS_ENABLED`) —
  также семь путей `/lessons*`. Ключи не печатаются ни в ответах, ни в логах.
- **Именованные ключи со скоупами** (opt-in через `RAG_ACL_FILE`):
  именованные ключи с допусками по трём направлениям — kb/source/repo, и
  опциональным полем `rights` (права на операции памяти агентов:
  `read`/`write`/`confirm`/`revoke`; отсутствие поля = все права);
  env-ключи `RAG_API_KEYS`/`RAG_API_KEY` остаются legacy unscoped. Панель
  управляет ключами (`/control/acl/keys`), API перечитывает ACL-файл на лету
  по изменению mtime. Подробности — в [AGENTS.md](AGENTS.md)
  и [WEB-PANEL.md](WEB-PANEL.md).
- **Сессии панели.** Подписанные cookie (`RAG_WEB_SESSION_SECRET`; без секрета
  панель не стартует, поворот секрета разлогинивает всех). Хэш пароля —
  `python -m rag.web.tools <password>`, пользователи — `RAG_WEB_USERS` (JSON).
  Вход ограничен 10 неудачными попытками за 5 минут на IP.
- **Роли.** `view` (чтение) и `manage` (команды control plane, docker-операции,
  применение лимитов); отдельное право `sensitive` открывает полные тексты
  запросов и детали ошибок в журнале — без него они заменяются на `[redacted]`.
  Права проверяются на сервере для каждого запроса (`rag/web/auth.py`).
- **Пер-арендаторская изоляция и квоты** (opt-in, `RAG_TENANT_ISOLATION`):
  арендатор — база знаний (kb), каждому принадлежит своя пара коллекций
  Qdrant, запросы расходятся только по коллекциям principal'а; решение —
  [ADR-0001](adr/0001-per-tenant-index-isolation.md). Квоты (`rag/quotas.py`:
  `RAG_RATE_LIMIT_RPM`, `RAG_QUOTA_TOKENS_PER_DAY`, `RAG_TENANT_MAX_POINTS`)
  защищают от «шумного соседа». Подробности — в [CONFIGURATION.md](CONFIGURATION.md).
- **Бэкапы** (`python -m rag.backup`): снимок dense-коллекций
  tenant-плана (при выключенной изоляции — общей), опционально ACL-файл,
  `graph.json` и `state.json`; восстановление — с проверкой контрольных сумм
  до любых мутаций. Подробности — в [BACKUP-RESTORE.md](BACKUP-RESTORE.md).
- **Фильтрация секретов** (`rag/secrets.py`, четыре независимых механизма): файлы-
  хранилища секретов (`.env`, `id_rsa`, `*.pem` и т.п.) не индексируются вообще
  (`is_secret_path`); значения, похожие на ключи/пароли/DSN, заменяются на
  `[REDACTED]` до чанкования (`scrub_secrets`); известные секретные строки
  вырезаются из текстов, которые могут попасть в ответ или лог (`redact`);
  диагностические тексты (ошибки в логи, журнал, состояние, ack) проходят
  общий скраббер форматов и известных значений вызывающего сервиса
  (`scrub_diagnostic`, рекурсивно для вложенных структур — `scrub_structure`).
- **Сетевые границы.** API слушает только `127.0.0.1:8080` (доступ из LAN — через
  SSH-туннель или VPN); MCP и панель публикуются на адрес из `RAG_BIND_IP`
  (по умолчанию loopback); Qdrant не публикуется вовсе.
- **Журнал событий** никогда не пишет ключи, токены и заголовки авторизации;
  текст запроса хранится только как вырезанный от секретов обрезанный превью
  (`rag/events.py`); каждое строковое поле события санитизируется перед
  записью в JSONL, ошибки git теряют аргументы и сырой stderr (остаются
  операция, код возврата и очищенная причина).
- **docker.sock** равнозначен root на хосте (по умолчанию смонтирован в контейнер
  панели; в режиме прокси RAG-74 — только scoped-прокси `rag-proxy`) — панель
  держать вне публичного интернета (loopback/Tailscale, реверс-прокси с
  аутентификацией).

## Ограничения и масштабирование

- **Распределённая индексация** (`RAG_DISTRIBUTED=1`): несколько реплик
  `rag-indexer` на одном общем томе `rag-repos` обрабатывают дизъюнктные части
  источников файловыми клеймами с TTL (`RAG_CLAIM_TTL_SEC`, по умолчанию 900 c;
  идентичность — `RAG_WORKER_ID` или hostname). Каждая реплика ведёт свой
  `state.<id>.json` и heartbeat; `/status` объединяет свежесть всех воркеров.
  Известные ограничения (синхронный trigger выполняется всеми репликами,
  `/metrics` и панель читают только общий `heartbeat.json`) — в
  [AGENTS.md](AGENTS.md).
- **SQLite-бэкенд** — для тысяч чанков, не для сотен тысяч (brute-force dense);
  переключение только через env и перезапуск сервисов.
- **Кэш запросов и кэш графа** — в памяти процесса API: не разделяются между
  репликами и не переживают рестарт.
- **Граф связей** — только `source=git`, только статический синтаксис (импорты и
  пути в строках), без семантики и без LLM.
- **Веб-панель — только backend.** Графический веб-интерфейс панели и UI-ползунок
  лимитов ресурсов в репозитории не реализованы (см. README: «в репозитории
  реализованы серверная часть панели управления и её API»); `POST /resources` —
  API для будущего фронтенда. Описание API панели — [WEB-PANEL.md](WEB-PANEL.md).
- **Лимиты ресурсов** в compose — контракт конфигурации деплоя, а не измеренное
  потребление; фактические метрики — `GET /overview` панели и `GET /metrics`.

## Связанные документы

- [CONFIGURATION.md](CONFIGURATION.md) — все переменные окружения
- [API.md](API.md) — эндпоинты REST API
- [MCP.md](MCP.md) — подключение MCP-клиентов
- [INDEXING.md](INDEXING.md) · [SOURCES.md](SOURCES.md) — индексация и источники
- [SEARCH.md](SEARCH.md) — поисковый механизм и ранжирование
- [CONTROL.md](CONTROL.md) · [WEB-PANEL.md](WEB-PANEL.md) — управление и панель
- [MONITORING.md](MONITORING.md) — журнал событий, метрики, Grafana
- [RESOURCES.md](RESOURCES.md) — требования и лимиты ресурсов
- [AGENTS.md](AGENTS.md) — инструкция для ИИ-агентов · [FAQ.md](FAQ.md)
- [QUICKSTART.md](QUICKSTART.md) · [INSTALLATION.md](INSTALLATION.md) · [TROUBLESHOOTING.md](TROUBLESHOOTING.md)
- Корень репозитория: [`docker-compose.yml`](../docker-compose.yml),
  [`.env.example`](../.env.example), [`pyproject.toml`](../pyproject.toml),
  [`CONTRIBUTING.md`](../CONTRIBUTING.md), [`CHANGE-PLAN.md`](../CHANGE-PLAN.md)