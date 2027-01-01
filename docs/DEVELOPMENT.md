[← Документация](README.md)

# Разработка

Как устроен репозиторий RAG и как разрабатывать локально: структура каталогов,
установка зависимостей, тесты, запуск сервисов по отдельности, сборка образов.
Соглашения по вкладу — в [`CONTRIBUTING.md`](../CONTRIBUTING.md); план развития и
история решений — в [`CHANGE-PLAN.md`](../CHANGE-PLAN.md).

## Структура репозитория

Единый Python-пакет `rag/`: все сервисы делят один код, Docker-образы собираются
из корня репозитория (`docker-compose.yml`: `context: .`).

```
RAG/
├── rag/                     # единый Python-пакет (все сервисы)
│   ├── __init__.py          # __version__ (синхронен с VERSION, проверяет tests/test_version.py)
│   ├── config.py            # общие настройки всех сервисов (env читаются один раз при импорте)
│   ├── qdrant.py            # минимальный Qdrant-клиент (stdlib only) + QdrantError
│   ├── store.py             # фасад VectorStore: выбор бэкенда qdrant/sqlite (RAG_VECTOR_BACKEND)
│   ├── sqlite_store.py      # SQLite-бэкенд: brute-force cosine + FTS5 (план-пункт 47)
│   ├── lexical.py           # лексический канал: BM25-sparse, RRF, path bonus (одна копия для api и indexer)
│   ├── chunking.py          # чанкинг (fixed/adaptive, 96 токенов) + токенайзер бюджета
│   ├── secrets.py           # анти-утечка: is_secret_path / scrub_secrets / redact / scrub_diagnostic
│   ├── http_client.py       # общий исходящий HTTP-клиент (HttpPolicy: SSRF-валидация, ретраи, редиректы)
│   ├── kb.py                # базы знаний: парсинг RAG_KB_MAP, kb_for()
│   ├── graph.py             # граф связей файлов: extract_links / graph_bonus (чистая логика)
│   ├── events.py            # append-only журнал событий (JSONL, потоки api/indexing, heartbeat)
│   ├── control.py           # control plane: pause/trigger/ack/rerank/audit + docker allow-list
│   ├── notify.py            # исходящие уведомления: webhooks (HMAC) + Telegram
│   ├── query_expansion.py   # детерминированное словарное расширение запросов
│   ├── tuning.py            # офлайн-подбор параметров качества по golden set (CLI)
│   ├── acl.py               # именованные API-ключи со скоупами: разбор acl.json, принуждение скоупов
│   ├── quotas.py            # квоты и лимиты: RPM на principal, токенов в сутки, кап точек
│   ├── tenant.py            # изоляция индекса по арендаторам: имена коллекций, fan-out, гейт ключей
│   ├── backup.py            # снапшот/восстановление коллекций (python -m rag.backup snapshot|restore)
│   ├── providers/           # сменяемые компоненты поиска (реестр + протоколы)
│   │   ├── registry.py      # kind -> name -> фабрика (register_provider/create_provider)
│   │   ├── embeddings.py    # EmbeddingProvider: fastembed и OpenAI-совместимый API
│   │   ├── rerank.py        # RerankerProvider: адаптер cross-encoder
│   │   └── processors.py    # DocumentProcessor: встроенные экстракторы + кастомные хуки
│   ├── retrieval/           # универсальный интерфейс провайдеров поиска (внешние RAG-движки)
│   │   ├── contract.py      # версионированный контракт: ProviderRequest/Outcome, ошибки
│   │   ├── registry.py      # kind -> адаптер (register_retriever/create_retriever)
│   │   ├── config.py        # строгий парсер плана: control > env > default
│   │   ├── local.py         # адаптер "local": прямой вызов встроенного пайплайна
│   │   ├── http_json.py     # адаптер "http_json": универсальный JSON-over-HTTP движок
│   │   ├── merge.py         # слияние: кросс-провайдерная дедупликация + RRF по рангам
│   │   ├── orchestrator.py  # маршрутизация: fan-out под общим дедлайном, breaker, ACL-гейт
│   │   └── stats.py         # процесс-локальная статистика маршрутизации
│   ├── api/                 # REST API (FastAPI, :8080)
│   │   ├── main.py          # сборка приложения (routes: health, status, search, retrieval, documents, metrics)
│   │   ├── settings.py      # настройки поиска, реранкера, API-ключи
│   │   ├── deps.py          # process-wide синглтоны (хранилище, модель, реранкер)
│   │   ├── auth.py          # проверка x-api-key
│   │   ├── schemas.py       # модели запросов (SearchRequest и т.д.)
│   │   ├── routes/          # эндпоинты
│   │   └── services/        # пайплайн: search, budget, filters, freshness, lexical_channel,
│   │                        #   metrics, results, rerank, status
│   ├── indexer/             # индексатор (poll-цикл, python -m rag.indexer)
│   │   ├── main.py          # точка входа: ожидание хранилища, модель, цикл
│   │   ├── sync.py          # оркестрация цикла: репозитории, источники, sweep, reconcile
│   │   ├── indexing.py      # write path: документ → чанки → эмбеддинги → upsert → prune
│   │   ├── state.py         # state.json: свежесть, статистика, duplicate_of
│   │   ├── claims.py        # файловые клеймы distributed-режима (RAG_DISTRIBUTED)
│   │   ├── schedule.py      # расписание: интервал, активное окно (чистая логика)
│   │   ├── dedup.py         # дедупликация по отпечатку нормализованного текста
│   │   ├── models.py        # RAG_EMBED_MODELS: план коллекций model → collection + ModelPlan (entries × providers)
│   │   ├── store.py         # Qdrant-слой индексатора (ensure_collection, lex-зеркало)
│   │   ├── graph_store.py   # graph.json на томе репозиториев
│   │   ├── history.py       # индексация истории: коммиты и ветки в коллекцию дефолтной записи плана
│   │   ├── files.py         # чтение файлов и чанков
│   │   ├── backfill.py      # одноразовый backfill kb-тегов (python -m rag.indexer.backfill)
│   │   ├── sources/         # коннекторы: base, registry, gitops, gitlab, github,
│   │   │                    #   youtrack, youtrack_att, jira, kiwi, confluence,
│   │   │                    #   logs, local_files, notion, s3, slack, gdrive,
│   │   │                    #   web_pages, rest_api
│   │   └── extractors/      # извлечение текста: pdf, office, odf, rtf, epub, изображения (внешний OCR)
│   ├── mcp/                 # MCP-сервер (тонкий прокси к API, python -m rag.mcp)
│   │   ├── auth.py          # идентичность клиента: ContextVar + ClientKeyMiddleware
│   │   ├── server.py        # FastMCP: 20 tools (14 read-only + 6 agent memory), 2 resources, 2 prompts (RAG_MCP_TOOLS)
│   │   └── __main__.py      # transport: streamable-http (default) или stdio
│   ├── web/                 # backend веб-панели (uvicorn rag.web.main:app, :8082 наружу)
│   │   ├── main.py          # FastAPI: auth, events, overview, connection, resources, control
│   │   ├── auth.py          # сессии (подписанные cookie), роли view/manage, право sensitive
│   │   ├── acl_keys.py      # CRUD именованных ключей из панели
│   │   ├── settings.py      # RAG_WEB_USERS, имена контейнеров
│   │   ├── clients.py       # сниппеты конфигов клиентов (GET /connection)
│   │   ├── dockerctl.py     # docker CLI через сокет, allow-list, таймаут
│   │   ├── proxy.py         # прокси к RAG API (ключ остаётся серверным)
│   │   ├── resources.py     # лимиты CPU/RAM: диапазон, docker update, persistence
│   │   ├── events_view.py   # представления журнала (search/recent/errors)
│   │   ├── retrieval_view.py# план провайдеров поиска: GET/PUT /control/retrieval
│   │   └── tools.py         # генерация password_hash (python -m rag.web.tools <password>)
│   └── ocr/                 # локальный OCR-sidecar (python -m rag.ocr, compose-профиль ocr)
│       ├── server.py        # HTTP-обработчик и пайплайн tesseract/pdftoppm/dwebp (stdlib)
│       └── __main__.py      # точка входа: OCR_*-переменные окружения → run_server
├── tests/                   # pytest: автотесты (см. [TESTING.md](TESTING.md))
├── bench/                   # бенчмарки: bench_index.py, bench_search.py (режим --fake без стенда)
├── eval/                    # оценка качества retrieval: gs_eval.py, cmp_live.py, gs_diag.py
│                            #   (golden set приватный, в git не коммитится; см. eval/README.md)
├── sdk/
│   ├── python/              # SDK без зависимостей (rag_client.py, rag_lessons_collector.py,
│   │                        #   rag_mcp_client.py, rag_lessons_bridge.py; stdlib only)
│   └── typescript/          # SDK на fetch (rag-client.ts, Node 18+)
├── examples/                # примеры: plugins (src-layout-пакеты с entry points
│                            #   группы rag.plugins: echo-source, wiki-processor;
│                            #   гайд — docs/PLUGIN-SDK.md), rest-api (демо универсального
│                            #   REST-коннектора), retrieval-providers (txtai как внешний
│                            #   провайдер поиска), lesson-collector (ручной сценарий:
│                            #   встраивание коллектора в своего агента), agent-lessons
│                            #   (автосбор опыта из сессий CLI-агентов: хуки Claude Code /
│                            #   Codex / Gemini CLI, плагин OpenCode, CLI-агностичный мост)
├── scripts/                 # install.sh, install.ps1, backup.sh, restore.sh, package.sh (tar/deb)
├── docker/                  # Dockerfile'ы сервисов + закреплённые requirements
│                            #   (indexer.Dockerfile, api.Dockerfile, mcp.Dockerfile, web.Dockerfile,
│                            #    indexer-requirements.txt, indexer-web-requirements.txt,
│                            #    indexer-extractors-requirements.txt)
├── deploy/
│   ├── k8s/                 # Helm chart всего стека
│   └── grafana/             # дашборд rag-overview, promtail-config (Loki), README
├── docs/                    # документация (этот каталог)
├── assets/brand/            # логотип, иконка, схемы архитектуры и поискового конвейера
├── .github/workflows/ci.yml # CI
├── docker-compose.yml       # стек: qdrant, indexer, api, mcp, web
├── pyproject.toml           # пакет rag-stack, dev-extra, конфиг pytest
├── VERSION                  # версия стека (единственный источник истины)
└── .env.example             # образец конфигурации (копируется в .env)
```

## Локальная разработка

### Требования

- **Python ≥ 3.11** (`requires-python` в [`pyproject.toml`](../pyproject.toml);
  Docker-образы сервисов собираются на `python:3.12-slim`).
- Для запуска полного стека — Docker с Docker Compose.
- Для тестов живой экземпляр не нужен: тесты покрывают чистую логику без живого
  Qdrant и модели эмбеддингов.

### Установка зависимостей

Из корня репозитория (как в [`CONTRIBUTING.md`](../CONTRIBUTING.md)):

```bash
git clone https://github.com/Ascaronus/RAG.git
cd RAG
python -m venv .venv
.venv\Scripts\activate        # Windows; Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
```

Важно: runtime-зависимости сервисов закреплены (pin) в Dockerfile'ах
(`docker/*.Dockerfile`) и `docker/*-requirements.txt` — это источник истины для
деплоя. Extra `dev` в `pyproject.toml` покрывает только то, что нужно тестовому
набору из checkout исходников (`pytest`, `fastapi`, `httpx`, `tiktoken`). Для
локального запуска отдельных сервисов доустанавливайте их зависимости по
соответствующему requirements-файлу (например, `fastembed`/`tiktoken` для
индексатора и API, `mcp` для MCP-сервера).

### Запуск тестов

```bash
python -m pytest tests/        # или просто pytest: testpaths = ["tests"], addopts = "-q"
```

Живые проверки развёрнутого стенда — под маркером `live`
(`tests/test_e2e_live.py`): включаются переменной `RAG_LIVE_BASE_URL`
(опционально `RAG_LIVE_API_KEY`, `RAG_LIVE_QUERY`), без неё пропускаются и в CI
не выполняются:

```bash
RAG_LIVE_BASE_URL=http://127.0.0.1:8080 pytest -m live
```

Что покрывают тесты (группы файлов в `tests/`):

| Область | Файлы |
|---|---|
| версионирование | `test_version.py` (согласованность `VERSION` и `rag.__version__`) |
| HTTP-контракт API, e2e | `test_api.py`, `test_e2e_smoke.py` (in-process смоук поверх фейкового хранилища), `test_e2e_live.py` (маркер `live`) |
| чанкинг | `test_chunking.py`, `test_chunking_adaptive.py` |
| секреты | `test_secrets.py` |
| ACL: именованные ключи и скоупы | `test_acl.py` (разбор acl.json, хелперы скоупов), `test_acl_keys_web.py` (CRUD ключей из панели), `test_acl_store_reload.py` (горячая перезагрузка acl.json) |
| lexical/RRF/path bonus | `test_lexical.py` |
| точные идентификаторы | `test_exact_id.py` (буст точного идентификатора в ранжировании) |
| фильтры запроса | `test_filters.py` |
| бюджет токенов | `test_budget.py` |
| результаты/гидратация | `test_results.py` |
| хранилище | `test_store.py`, `test_sqlite_store.py` |
| бэкапы | `test_backup.py` (манифест sha256, fail-fast валидация восстановления) |
| control plane | `test_control.py`, `test_control_indexer.py`, `test_rerank_state.py` |
| журнал событий и метрики | `test_events.py`, `test_metrics.py` |
| свежесть индекса | `test_freshness_api.py`, `test_freshness_state.py` |
| веб-панель | `test_web.py`, `test_web_overview.py`, `test_web_connection.py`, `test_web_resources.py` |
| источники | `test_sources_ext.py`, `test_sources_youtrack.py`, `test_github.py`, `test_local_files.py`, `test_notion.py`, `test_s3.py`, `test_slack.py`, `test_gdrive.py` |
| универсальный REST-коннектор | `test_rest_api.py`, `test_http_client.py`, `test_sync_multi.py` |
| плагины и SDK | `test_plugins.py` (загрузчик entry points), `test_plugin_sdk.py` (версионирование контракта, `rag.sdk`, примеры из `examples/plugins/`) |
| распределённая индексация | `test_distributed.py` |
| изоляция по арендаторам | `test_tenant.py` (имена коллекций, fan-out, гейт ключей), `test_tenant_api.py` (слияние fan-out на границе API), `test_tenant_indexer.py` (маршрутизация write path по kb) |
| квоты и лимиты | `test_quotas.py` (RPM на principal, токенов в сутки, кап точек) |
| история коммитов | `test_history.py` (инкрементальный добор коммитов и веток, retention) |
| дедупликация | `test_dedup.py` |
| расписание | `test_schedule.py` |
| embedding-модели | `test_embed_models.py` |
| kb / граф / расширение запросов | `test_kb.py`, `test_graph.py`, `test_query_expansion.py` |
| кэш запросов | `test_search_cache.py` |
| уведомления | `test_notify.py` |
| MCP-сервер | `test_mcp_auth.py` (ключ клиента, ClientKeyMiddleware), `test_mcp_server.py` (проводка ключа клиента в API) |
| OCR | `test_ocr.py` |
| тюнинг и бенчмарки | `test_tuning.py`, `test_bench.py` |

Интеграция с живым Qdrant и замеры качества — в `eval/`
(`eval/gs_eval.py`: recall@1/3/5, MRR; методика — `eval/README.md`).
Подробности о тестировании — в [TESTING.md](TESTING.md).

### Запуск сервисов локально

Каждый сервис — отдельный модуль (см. комментарии в `rag/__init__.py` и
Dockerfile'ах). Перед запуском экспортируйте переменные из `.env`
(например, через `--env-file` или загрузчик вашей оболочки).

| Сервис | Команда | Ключевые переменные |
|---|---|---|
| REST API | `uvicorn rag.api.main:app --port 8080` | `RAG_API_KEYS` (без валидного ключа API не стартует: `not_configured`), `QDRANT_URL`, `QDRANT_API_KEY`, `RAG_VECTOR_BACKEND` |
| Индексатор | `python -m rag.indexer` | `RAG_REPOS`, `RAG_SYNC_INTERVAL_SEC`/`RAG_POLL_SECONDS`, `RAG_REPOS_DIR`, `EMBED_MODEL`/`EMBED_DIM`; ждёт хранилище до ~5 минут на старте |
| MCP-сервер | `python -m rag.mcp` | `MCP_TRANSPORT=streamable-http` (default) или `stdio`, `MCP_PORT=8081`, `RAG_API_URL`, `RAG_API_KEY`/`RAG_API_KEYS` |
| Веб-панель | `python -m rag.web` (dev-удобство: `RAG_WEB_HOST` default `127.0.0.1`, `RAG_WEB_PORT` default `8080`) или `uvicorn rag.web.main:app` | `RAG_WEB_SESSION_SECRET`, `RAG_WEB_USERS`, `RAG_API_URL`, `RAG_CONTROL_DIR`, `RAG_EVENTS_DIR`; docker-операции требуют docker CLI и сокет |

Служебные точки входа:

```bash
python -m rag.indexer.backfill [--dry-run]   # backfill kb-тегов
python -m rag.tuning --golden eval/golden-set.json --out tuning.json   # офлайн-тюнинг
python -m rag.web.tools <password>           # password_hash для RAG_WEB_USERS
python -m bench.bench_index --fake --files 200    # бенчмарк индексации (без стенда)
python -m bench.bench_search --fake --iterations 20  # бенчмарк латентности поиска
```

Полный стек локально: `docker compose up -d --build` (нужен `.env`; первая
индексация стартует сама). Быстрый запуск — [QUICKSTART.md](QUICKSTART.md),
установка — [INSTALLATION.md](INSTALLATION.md).

### Конфигурация для разработки

Скопируйте [`../.env.example`](../.env.example) в `.env` и заполните только
обязательное: `QDRANT_API_KEY`, `RAG_API_KEYS`, `RAG_REPOS` (для git-источника),
при приватных репозиториях — `GITHUB_TOKEN`. Остальному работают дефолты.
Значения можно менять без пересборки: правка `.env` + пересоздание контейнера
(`docker compose up -d --force-recreate <сервис>`). Полный справочник
переменных — [CONFIGURATION.md](CONFIGURATION.md).

Замечание: дефолты в коде (`rag/api/settings.py`, `rag/indexer/settings.py`) и
подобранные значения в `.env.example` местами различаются (например,
`RAG_LEX_DEFAULT`: в коде `0` — dense как базовый режим, в `.env.example` — `1` —
гибрид всегда; аналогично `RAG_LEX_WEIGHT`, `RAG_PATH_BONUS`, `RAG_LEX_LIMIT`).
`.env.example` содержит рабочие подобранные значения; дефолты кода — консервативный
fallback. Не смешивайте их при интерпретации поведения.

### Сборка Docker-образов

Контекст сборки — корень репозитория; Dockerfile'ы лежат в `docker/`:

```bash
docker compose build                    # все четыре образа (api, indexer, mcp, web)
# или по отдельности:
docker build -f docker/api.Dockerfile -t rag-api .
docker build -f docker/indexer.Dockerfile -t rag-indexer .
docker build -f docker/mcp.Dockerfile -t rag-mcp .
docker build -f docker/web.Dockerfile -t rag-web .
```

Особенности образов:

- `api.Dockerfile` — FastAPI/uvicorn/fastembed/tiktoken/onnxruntime закреплены
  pinned-версиями; кэш tiktoken прогревается на сборке; веса stage-2 реранкера
  скачиваются с закреплённого HF-репозитория best-effort (при сбобе этап остаётся
  выключенным).
- `indexer.Dockerfile` — три requirements-слоя (основной, web-коннектор,
  экстракторы PDF/Office), git; деградация экстракторов мягкая (skip + log).
- `mcp.Dockerfile` — только `mcp==1.13.1` + `pydantic==2.11.7` (лёгкий прокси).
- `web.Dockerfile` — статический docker CLI 27.4.1 (архитектурно-зависимый),
  fastapi/uvicorn/httpx; тяжёлых ML-зависимостей нет.

Пакеты для переноса — `scripts/package.sh`: `--format tar`
(`rag-<version>-linux.tar.gz`) и `--format deb` (`rag_<version>_all.deb`,
установка в `/opt/rag`); `.env` и секреты в пакеты не попадают никогда.
Установка на сервер — `scripts/install.sh` (Linux) / `scripts/install.ps1`
(Windows); бэкапы — `scripts/backup.sh` / `scripts/restore.sh`.
Kubernetes — Helm chart в [`deploy/k8s/`](../deploy/k8s/).

## Соглашения

- **Conventional Commits**: `feat(scope): ...`, `fix(scope): ...`,
  `docs(scope): ...`, `test(scope): ...` и т.д.
- **Язык**: код, комментарии в коде, имена файлов, ветки, заголовки коммитов и PR
  — на английском. Один PR — одна логическая задача.
- **Тесты** должны проходить: `python -m pytest tests/`.
- **Секреты** (токены, реальные пути инфраструктуры) не добавляются в код,
  документы и примеры конфигурации — только плейсхолдеры (`example.com`,
  `your-org/repo`).
- Версия стека меняется в `VERSION` (единственный источник истины);
  `tests/test_version.py` следит за согласованностью с `rag.__version__`.

Полные правила участия — в [`CONTRIBUTING.md`](../CONTRIBUTING.md);
безопасность — в [`SECURITY.md`](../SECURITY.md).

## Связанные документы

- [TESTING.md](TESTING.md) — автотесты, бенчмарки, оценка качества
- [CONFIGURATION.md](CONFIGURATION.md) — переменные окружения
- [API.md](API.md) · [MCP.md](MCP.md) — эндпоинты и подключение агентов
- [ARCHITECTURE.md](ARCHITECTURE.md) — компоненты и взаимодействие сервисов
- [AGENTS.md](AGENTS.md) — детали для ИИ-агентов · [FAQ.md](FAQ.md)
- [PLUGIN-SDK.md](PLUGIN-SDK.md) — Plugin SDK: сторонние пакеты через entry points
- Корень: [`CONTRIBUTING.md`](../CONTRIBUTING.md),
  [`CHANGE-PLAN.md`](../CHANGE-PLAN.md), [`pyproject.toml`](../pyproject.toml),
  [`../.env.example`](../.env.example), [`../docker-compose.yml`](../docker-compose.yml)