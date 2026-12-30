[← Документация](README.md)

# Быстрый старт

Пошаговый запуск RAG-стека с нуля: от клонирования репозитория до первого
поискового запроса. RAG — self-hosted поисковый сервис (retrieval-only, без
генеративной LLM): он индексирует подключённые источники и возвращает
релевантные фрагменты с адресами и ссылками, но не генерирует ответы.

Полный набор способов установки — в [INSTALLATION.md](INSTALLATION.md),
краткие ответы — в [FAQ.md](FAQ.md), описание всех переменных — в
[CONFIGURATION.md](CONFIGURATION.md).

## Требования

- Docker Engine с плагином compose v2 (`docker compose version`) либо
  Docker Desktop (Windows/macOS).
- Git (для клонирования репозитория).
- GPU не нужен: эмбеддинги считаются на CPU (FastEmbed + ONNX Runtime).
- Ресурсы: значения по умолчанию в [`docker-compose.yml`](../docker-compose.yml)
  — суммарно 2.7 CPU и 10496 MiB RAM по сервисам. Это контракт по умолчанию,
  а не жёсткий потолок: для небольшой установки лимиты можно уменьшить в
  `docker-compose.yml` — тогда стека хватит ~4 ГиБ свободной RAM.
  Подробности — в [RESOURCES.md](RESOURCES.md).
- Python на хосте не требуется: все сервисы работают в контейнерах.

## Шаг 1. Получите код

```bash
git clone https://github.com/Ascaronus/RAG.git
cd RAG
```

## Шаг 2. Создайте .env

```bash
cp .env.example .env
chmod 600 .env
```

`.env` не коммитится в git; права 600 закрывают файл от других пользователей
хоста. Заполните минимальный набор переменных — у всего остального рабочие
дефолты:

| Переменная | Зачем |
|---|---|
| `QDRANT_API_KEY` | длинная случайная строка — секрет векторной БД (совпадает с `QDRANT__service__api_key` в `docker-compose.yml`) |
| `RAG_API_KEYS` | ещё одна длинная случайная строка — ключи доступа к `POST /search`, `POST /status`, `GET /metrics` через заголовок `x-api-key`; несколько ключей — через запятую |
| `RAG_REPOS` | какие git-репозитории индексировать; формат `owner/repo`, через запятую (индексируется ветка по умолчанию) |
| `GITHUB_TOKEN` | только для приватных репозиториев; с публичными можно не задавать |

Пример фрагмента `.env` (значения — плейсхолдеры, подставьте свои):

```bash
QDRANT_API_KEY=your-secret
RAG_API_KEYS=your-secret
RAG_REPOS=example-org/example-repo
GITHUB_TOKEN=
```

Секреты можно не придумывать вручную: установочные скрипты
[`scripts/install.sh`](../scripts/install.sh) и
[`scripts/install.ps1`](../scripts/install.ps1) генерируют `QDRANT_API_KEY`,
`RAG_API_KEYS` и `RAG_WEB_SESSION_SECRET` автоматически — см.
[INSTALLATION.md](INSTALLATION.md).

Все остальные источники (трекеры и базы знаний, тест-менеджмент, файлы и
хранилища, мессенджеры, поиск и базы данных, веб-страницы, RSS, REST API)
выключены, пока не заданы их переменные: стек стартует и работает только с git.
Порядок добавления — в [SOURCES.md](SOURCES.md).

## Шаг 3. Запустите стек

```bash
docker compose up -d --build
```

Первая сборка занимает время: образы устанавливают зависимости и прогревают
BPE-файлы токенайзера, а индексатор при первом запуске скачивает модель
эмбеддингов (кэш модели лежит в томе `rag-embed-cache` и переживает
пересоздание контейнеров). Поднимаются пять сервисов:

| Сервис | Роль | Порт на хосте |
|---|---|---|
| `rag-qdrant` | векторная БД (коллекции `code` и `code_lex`) | не публикуется (только внутренняя сеть) |
| `rag-indexer` | инкрементальная индексация источников | нет |
| `rag-api` | REST API поиска и статуса | `127.0.0.1:8080` |
| `rag-mcp` | MCP-сервер для агентов | `${RAG_BIND_IP:-127.0.0.1}:8081` |
| `rag-web` | backend веб-панели | `${RAG_BIND_IP:-127.0.0.1}:8082` |

Первая индексация стартует сама (по умолчанию `RAG_SYNC_ON_START=1`), затем
циклы повторяются раз в 5 минут (`RAG_SYNC_INTERVAL_SEC`; если не задан —
legacy `RAG_POLL_SECONDS=300`).

## Шаг 4. Проверьте готовность API

`GET /health` — единственный эндпоинт без ключа:

```bash
curl -sS http://127.0.0.1:8080/health
```

Ответ при готовости:

```json
{"status": "ok", "qdrant": "ok", "lexical": true}
```

Если API отвечает `503` с текстом про qdrant — сервис не видит векторную БД;
смотрите [`TROUBLESHOOTING.md`](TROUBLESHOOTING.md).

## Шаг 5. Проверьте состояние индексации

`POST /status` — под ключом `x-api-key` (значение `RAG_API_KEYS` из `.env`):

```bash
read -rsp "Search API key: " RAG_KEY; echo
curl -sS -X POST -H "x-api-key: $RAG_KEY" http://127.0.0.1:8080/status
unset RAG_KEY
```

Фрагмент ответа (поля — по `rag/api/services/status.py`):

```json
{
  "collection": "code",
  "points": 1089,
  "indexed": true,
  "embed_model": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
  "embed_dim": 384,
  "embed_model_loaded": true,
  "max_context_tokens": 2048,
  "by_repo": {"example-org/example-repo": 825},
  "by_source": {"git": 825, "youtrack": 61, "kiwi": 203},
  "sources": {"git:example-org/example-repo": {"last_attempt_result": "ok"}}
}
```

На что смотреть:

- `points` — сколько точек (чанков) в индексе; растёт по мере индексации;
- `by_source` — какие источники вообще попали в индекс;
- `sources` — время и результат последней попытки по каждому источнику
  (`last_attempt_result`: `ok`, `partial`, `error`); `null` означает, что
  состояние индексатора не читается, а не ноль.

Полное описание ответа — в [API.md](API.md).

## Шаг 6. Первый поиск

`POST /search`, тоже под заголовком `x-api-key`. Поля запроса — по
`rag/api/schemas.py`: `query` (обязательное), `top_k` (по умолчанию 3,
ограничение 1..20), `max_tokens` (по умолчанию бюджет `RAG_MAX_CONTEXT_TOKENS`,
2048), `filters` (вложенный объект: `repo`, `source`, `kind`, `kb`,
`path_prefix`, `space`, `title`, `url`, `max_tokens`; history-фильтры —
`history`, `commit`, `branch`, `date_from`, `date_to`; окно обновления
внешних источников — `updated_from`, `updated_to`; подробности в
[API.md](API.md) и [AGENTS.md](AGENTS.md)), `hybrid` (по умолчанию берётся из
`RAG_LEX_DEFAULT`).

```bash
curl -sS -X POST http://127.0.0.1:8080/search \
  -H "x-api-key: $RAG_KEY" \
  -H "Content-Type: application/json" \
  -d '{"query": "rate limit middleware", "top_k": 3}'
```

(Если в шаге 5 вы выполнили `unset RAG_KEY`, задайте переменную заново:
`read -rsp "Search API key: " RAG_KEY; echo`.)

Запрос:

```json
{"query": "rate limit middleware", "top_k": 3}
```

Ответ (поля — по `rag/api/services/search.py`; пример сокращён):

```json
{
  "query": "rate limit middleware",
  "results": [
    {
      "rank": 1,
      "id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
      "score": 0.62,
      "rrf": 0.048,
      "dense_rank": 2,
      "lex_rank": 1,
      "lex_score": 4.31,
      "path": "api/middleware/rate_limit.py",
      "repo": "example-org/example-repo",
      "chunk": 3,
      "source": "git",
      "kind": "code",
      "title": "rate_limit",
      "text": "...",
      "commit": "9dc6207a1b2c3d4e5f60718293a4b5c6d7e8f901",
      "url": "https://github.com/example-org/example-repo/blob/9dc6207.../api/middleware/rate_limit.py",
      "tokens": 88
    }
  ],
  "tokens": 512,
  "budget": 2048,
  "hybrid": true,
  "dense_hits": 24,
  "lexical_hits": 18,
  "merged": 30,
  "junk_dropped": 0,
  "hydrated": 2,
  "rerank": {"mode": "none", "n": 0, "scored": 0, "error": null},
  "request_id": "a1b2c3d4e5f6"
}
```

Пояснения:

- `tokens` — сколько токенов реально уложено в ответ; всегда не больше
  `budget` (бюджет считается токенайзером tiktoken `o200k_base`, а не
  символами);
- `hybrid` — использовался ли лексический канал (BM25) вместе с dense;
- `request_id` связывает ответ с журналом событий и серверным логом —
  называйте его при инцидентах;
- фильтры передаются только вложенным объектом `filters`: `"repo"` верхнего
  уровня молча отбрасывается. Если на сервере задан allow-list `RAG_REPOS`,
  не добавляйте `repo` при запросах по внешним источникам (тикеты, тесты) —
  явный фильтр `repo` отбрасывает не-git точки. Подробности — в
  [SEARCH.md](SEARCH.md) и [AGENTS.md](AGENTS.md).

## Если первая индексация ещё идёт

- Первый цикл стартует сразу (`RAG_SYNC_ON_START=1`), но ждать мгновенного
  результата не стоит: на большом корпусе индексация занимает время (на
  измеренном стенде полный переиндекс ~1100 чанков при старом лимите 0.3 CPU
  шёл ~23 минуты; на лимите по умолчанию сейчас заметно быстрее). Следите за
  `points` и `sources` в `POST /status` — они должны расти/обновляться.
- Поиск работает уже с частично проиндексированным корпусом: пустая выдача в
  первые минуты — нормальное состояние, а не ошибка.
- Ход индексации виден в журнале событий (поток `indexing`, том `rag-events`)
  и на дашборде панели; подробности — в [INDEXING.md](INDEXING.md) и
  [MONITORING.md](MONITORING.md).
- Не меняйте `EMBED_MODEL`/`EMBED_DIM` во время первой индексации: смена
  модели требует полной переиндексации (см. [CONFIGURATION.md](CONFIGURATION.md)).

## Веб-панель (необязательно, но полезно)

Backend панели поднят на `http://127.0.0.1:8082`. Учётная запись создаётся
вручную после первого запуска (установочные скрипты аккаунты не заводят):

```bash
docker compose exec web python -m rag.web.tools '<password>'
```

Напечатанный `pbkdf2_sha256`-хэш вставьте в `RAG_WEB_USERS` в `.env` (JSON —
в одинарных кавычках), затем перезапустите панель: `docker compose up -d web`.
Роли, права и остальные возможности панели — в [WEB-PANEL.md](WEB-PANEL.md).

## Дальше

- [INSTALLATION.md](INSTALLATION.md) — все способы установки, обновление,
  образы из GHCR.
- [FAQ.md](FAQ.md) — короткие ответы на частые вопросы.
- [API.md](API.md) и [MCP.md](MCP.md) — подключение клиентов и агентов.
- [TROUBLESHOOTING.md](TROUBLESHOOTING.md) — если что-то не работает.
- [BACKUP-RESTORE.md](BACKUP-RESTORE.md) — резервные копии стека.
