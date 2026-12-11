[← Документация](README.md)

# Управление сервисами (Control Plane)

Как веб-панель управляет индексацией и сервисами RAG: файловый канал команд,
пауза/возобновление индексации, переиндексация, переключение реранкера, лимиты
CPU/RAM и docker-операции по allow-list. Каталог эндпоинтов панели — в
[WEB-PANEL.md](WEB-PANEL.md); здесь — механизм и семантика команд.

## Зачем control plane, а не HTTP

Индексатор — poll-цикл без HTTP-сервера: у него нет эндпоинта управления,
который можно было бы дёрнуть по сети. REST API не должен открывать
привилегированный порт для команд. При этом сервисы уже делят docker-том,
поэтому команды передаются как маленькие JSON-файлы на томе `rag-control`
(`RAG_CONTROL_DIR`, по умолчанию `/control`): панель — писатель команд,
индексатор и API — читатели. Один писатель на файл — блокировки не нужны
(см. [`rag/control.py`](../rag/control.py)).

```mermaid
flowchart LR
    web[web (rag-web)] -->|pause.json trigger.json rerank.json resources.json audit.jsonl| vol[(том rag-control)]
    vol -->|читает| idx[indexer (rag-indexer)]
    vol -->|читает| api[api (rag-api)]
    idx -->|ack.json| vol
    web -->|docker CLI через /var/run/docker.sock| dock[(docker host)]
```

## Файлы командного тома

Каталог: `RAG_CONTROL_DIR` (дефолт `/control`); запись атомарная — сначала
`*.json.tmp`, затем `replace()` (читатель никогда не видит половину файла).

| Файл | Пишет | Читает | Содержание |
|---|---|---|---|
| `pause.json` | web | indexer | `{"paused": bool, "requested_at", "requested_by", "command_id"}` |
| `trigger.json` | web | indexer | `{"command_id", "scope": "all"\|"source", "source": null\|"owner/repo"\|"name:slug", "full": bool, "requested_at", "requested_by"}` |
| `ack.json` | indexer | web | `{"command_id", "result", "message", "finished_at"}` — результат последней обработанной команды |
| `rerank.json` | web | api | `{"mode": "none"\|"blend"\|"ce", "requested_at", "requested_by", "command_id"}` |
| `resources.json` | web | web | сохранённые лимиты CPU/RAM: `{"services": {"<имя>": {"cpus", "memory_mb", "updated_at", "by"}}}` |
| `audit.jsonl` | web | web | append-only аудит команд (см. ниже) |

В `docker-compose.yml` том смонтирован так: `web` — на запись, `indexer` — на
запись (пишет `ack.json` и удаляет обработанный `trigger.json`), `api` —
read-only (`rag-control:/control:ro`).

## Идемпотентность по command_id

Каждой команде панель присваивает `command_id` вида `cmd-<12 hex>`
(`control.new_command_id()`). Индексатор перед выполнением сверяет id с
последним подтверждённым в `ack.json` (`control.is_duplicate()`): команда с уже
подтверждённым id повторно не выполняется — двойной клик или перезапуск
панели безопасны. После обработки `trigger.json` удаляется
(`control.clear_trigger()`), а результат пишется в `ack.json`
(`control.write_ack()`): `result` — `ok` | `partial` | `error`, `message`
обрезается до 300 символов.

## Обработка pending-команд индексатором

Цикл индексатора (`sync_all` в [`rag/indexer/sync.py`](../rag/indexer/sync.py)):

1. Перед циклом проверяется пауза (`control.is_paused()`): если включена —
   цикл пропускается, heartbeat получает `phase: "paused"`.
2. Вызывается `_consume_trigger()`: если есть необработанный `trigger.json` —
   он выполняется вместо штатного цикла (scope `all` — все источники,
   `source` — один источник по ключу `owner/repo` или `name:slug`; при
   `full: true` запись state источника сбрасывается и всё переиндексируется
   заново). Если пауза включилась уже в ходе команды, индексатор ack'ует
   `partial` («paused mid-command; issue a new trigger after resume») и не
   теряет команду.
3. В штатном цикле пауза перепроверяется между репозиториями и между
   источниками.

### Пауза: что именно происходит

Пауза — это не «заморозка процесса»: индексатор — poll-цикл, paused-цикл
останавливается на сохранённой границе батча (между файлами/источниками):

- прогресс сохраняется: state.json обновлён, источник помечается как
  `partial` («paused mid-cycle»);
- поиск продолжает работать по существующему индексу;
- pending-команды синхронизации ждут возобновления.

Пауза имеет приоритет над окном индексации (`RAG_SYNC_WINDOW`): heartbeat
во время простоя по окну несёт поле `paused`, а `sync_all` пропускает
paused-циклы независимо от окна (см. [`rag/indexer/main.py`](../rag/indexer/main.py)).

## Типы команд

### Pause/resume индексации

`POST /control/pause` с `{"paused": true|false}` (роль `manage`). Панель
пишет `pause.json` и аудирует операцию (`pause` / `resume`). Индексатор
подхватывает флаг на ближайшей проверке (см. выше).

### Синхронизация и полная переиндексация

`POST /control/sync` с `{"scope": "all"|"source", "source": ..., "full": bool}`
(роль `manage`). Поля проверяются (`scope=source` требует ключ источника;
иначе `400`). `full: true` — полная переиндексация: запись state источника
сбрасывается, все файлы переэмбеддируются заново; обычный trigger переиспользует
state и перепроверяет только изменения. Ответ панели содержит `command_id`;
результат — в `ack.json` и `GET /control/state`.

### Переключение реранкера

`POST /control/rerank` с `{"mode": "none"|"blend"|"ce"}` (роль `manage`).
Режимы — `control.RERANK_MODES`. Включение (`mode != "none"`) разрешено только
когда файлы модели присутствуют в контейнере API: панель проверяет это через
`/status` REST API (`rerank_model_available`); иначе `409`. Недоступность API
(`502`) проходит наружу — без проверки включение недопустимо.

API разрешает эффективный режим на каждом запросе: файл `rerank.json` важнее
env-дефолта `RAG_RERANK`, когда он валиден (`control.resolve_rerank_mode()`).
Файл переживает рестарты API — «запрошенное состояние» хранится постоянно,
а фактическое состояние модели (загружена ли, ошибки) отражается в `/status`.

### Лимиты CPU/RAM (docker update)

`POST /resources` с `{"service", "cpus", "memory_mb"}` (роль `manage`; хотя бы
одно из полей). Панель выполняет `docker update --cpus <N> --memory <M>m
<container>` — лимиты меняются без рестарта контейнера. Выбор сохраняется в
`resources.json` на control-томе; поскольку `docker update` не переживает
пересоздание контейнера, панель повторно применяет сохранённые лимиты при
каждом старте (`resources.reapply_selected()` в lifespan-хуке).

Диапазон значений (`rag/web/resources.py::ALLOWED_RANGE`): `cpus` 0.1–4.0,
`memory_mb` 128–8192; вне диапазона — `422`. Рекомендованные значения по
сервисам и общий ресурсный контракт — в [RESOURCES.md](RESOURCES.md).

### Docker-операции

`POST /control/docker` с `{"op", "service"}` (роль `manage`). Исполнитель —
[`rag/web/dockerctl.py`](../rag/web/dockerctl.py): статус читается через
`docker inspect`, действия вызывают docker CLI из контейнера (таймаут 30 с,
`DOCKER_TIMEOUT`). Каждая операция проверяется по allow-list до выполнения.

## Allow-list и безопасность

```python
ALLOWED_DOCKER_OPS = frozenset({"start", "stop", "restart", "status"})
ALLOWED_SERVICES = frozenset({"qdrant", "indexer", "api", "mcp", "web"})
```

Проверка — `control.validate_docker_op(op, service)`; операция или сервис вне
списков отклоняются (`400` с причиной). «Сырого» docker-вызова панель не
получает никогда.

Доступ к docker-сокету равнозначен root на хосте (сокет
`/var/run/docker.sock` смонтирован в контейнер `rag-web`). Поэтому панель
нельзя публиковать в открытый интернет: только loopback/Tailscale или
реверс-прокси с аутентификацией (см. комментарии в
[`../docker-compose.yml`](../docker-compose.yml) и
[SECURITY.md](../SECURITY.md)). Дополнительно вход в панель ограничен
троттлингом: 10 неудачных попыток за 5 минут на IP.

## Аудит команд

Каждая управляющая операция дописывается в `audit.jsonl` (append-only,
`control.audit()`; сбой записи не роняет команду — пробел виден в журнале
сервиса). Поля записи: `ts` (UTC ISO-8601), `component` (`web` или `control`),
`operation` (`pause`, `resume`, `sync`, `rerank`, `docker_start`,
`docker_stop`, `docker_restart`, `docker_status`, `resources_apply`),
`params`, `initiator` (логин пользователя), `command_id`, `result`
(`ok` | `error` | `partial` | `rejected`). Чтение — `GET /control/audit`
(роль `manage`, параметр `limit`, по умолчанию 200, oldest-first).

## Heartbeat и наблюдение за состоянием

Индексатор пишет сигнал живости в `{RAG_EVENTS_DIR}/heartbeat.json` (том
`rag-events`, атомарная перезапись; в distributed-режиме — отдельный файл
`heartbeat.{WORKER_ID}.json` на каждого реплику). Поля: `ts`, `cycle`,
`phase`, `run_id`, а также контекстные поля.

Фазы heartbeat:

| phase | Когда пишется | Доп. поля |
|---|---|---|
| `sync` | старт цикла индексации | `run_id` |
| `idle` | конец цикла (до сна) | `run_id`, `paused`, `sleep_seconds` |
| `window-paused` | вне окна `RAG_SYNC_WINDOW` | `window`, `paused`, `sleep_seconds` |
| `paused` | цикл пропущен из-за паузы control plane | `run_id` |

`run_id` (`run-<12 hex>`) печатается в лог индексатора и связывает записи
журнала ошибок с серверным логом. Heartbeat виден:

- в `GET /overview` панели — блок `indexer` (`paused` + heartbeat);
- в `GET /metrics` REST API — секция `indexer` (`heartbeat`, `last_run`), а
  также как метрика Prometheus `rag_indexer_last_heartbeat_unix_seconds`.

Подробности журнала событий, метрик и Grafana — в [MONITORING.md](MONITORING.md).

## Связь с веб-панелью

Каталог эндпоинтов панели (сессии, прокси к API, журнал, `/overview`,
`/connection`, `/resources`, `/control/*`) — в [WEB-PANEL.md](WEB-PANEL.md).
Здесь важны две роли: `view` — только чтение состояния
(`GET /control/state`), `manage` — все управляющие команды. Состояние
управления в одном ответе:

```json
{
  "paused": false,
  "ack": {"command_id": "cmd-<ID>", "result": "ok", "message": "", "finished_at": "..."},
  "pending_trigger": null,
  "rerank_requested": null,
  "services": [{"service": "qdrant", "container": "rag-qdrant", "status": "running"}]
}
```

## Связанные документы

- [WEB-PANEL.md](WEB-PANEL.md) — каталог API панели, роли и права
- [RESOURCES.md](RESOURCES.md) — лимиты CPU/RAM и рекомендации
- [MONITORING.md](MONITORING.md) — журнал событий, метрики, heartbeat
- [INDEXING.md](INDEXING.md) — цикл индексации и расписание
- [API.md](API.md) — `/status`, `/search`, `/metrics` REST API
- [TROUBLESHOOTING.md](TROUBLESHOOTING.md) — диагностика типовых проблем
- [SECURITY.md](../SECURITY.md) — политика безопасности проекта
- Корень: [`../docker-compose.yml`](../docker-compose.yml),
  [`../.env.example`](../.env.example) (`RAG_CONTROL_DIR`),
  [`../rag/control.py`](../rag/control.py),
  [`../rag/web/dockerctl.py`](../rag/web/dockerctl.py)