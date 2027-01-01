[← Документация](README.md)

# Мониторинг

Наблюдаемость RAG-стека: журнал событий, метрики, здоровье сервисов,
Prometheus/Grafana и исходящие уведомления об индексации.

RAG не имеет генеративной модели — «мониторинг» здесь это в первую очередь
наблюдение за поиском (трафик, латентность, ошибки) и за индексацией (живость,
прогресс циклов, сбои доставки уведомлений).

Связанные документы: [API](API.md), [Веб-панель](WEB-PANEL.md),
[Управление сервисами](CONTROL.md), [Индексация](INDEXING.md),
[Системные ресурсы](RESOURCES.md), [Решение проблем](TROUBLESHOOTING.md),
[FAQ](FAQ.md).

## Обзор наблюдаемости

| слой | что даёт | где смотреть |
|---|---|---|
| Журнал событий | append-only JSONL: поиски, upsert'ы, прогресс циклов, ошибки | том `rag-events`, эндпоинты панели, файлы |
| Метрики | агрегация журнала: count, error rate, median/p95/p99, токены, cache hits | `GET /metrics`, `GET /metrics/prometheus` |
| Здоровье | готовность API и Qdrant, состояние коллекции | `GET /health`, `POST /status` |
| Живость индексатора | heartbeat-файл с фазой цикла | `heartbeat.json` на томе `rag-events`, раздел `indexer` в `/metrics` |
| Уведомления | анонс каждого цикла индексации наружу | webhooks, Telegram ([`rag/notify.py`](../rag/notify.py)) |

## Журнал событий

Реализация — [`rag/events.py`](../rag/events.py). Append-only JSONL на общем
томе `rag-events` (монтируется в `indexer` и `api` как `/events`, в `web` —
только на чтение). Почему JSONL, а не SQLite: у каждого сервиса свой файл
потока (один писатель на файл — нет cross-container блокировок), панель читает
файлы последовательно, файлы переживают перезапуск контейнеров в пределах
retention.

### Раскладка и ротация

- каталог — `RAG_EVENTS_DIR` (по умолчанию `/events`);
- файлы по дням: `{stream}-{YYYYMMDD}.jsonl` (UTC), например
  `api-20261211.jsonl`, `indexing-20261211.jsonl`;
- ротация по дате; файлы старше `RAG_EVENTS_RETENTION_DAYS` (по умолчанию
  **7** дней) удаляются writer'ом (`prune_old` вызывается индексатором при
  старте);
- heartbeat — отдельный файл `heartbeat.json` (атомарная перезапись), не в
  потоке событий: ключи состояния без `:` вычищаются как удалённые
  репозитории, поэтому heartbeat в state.json не кладут.

### Потоки и события

Два потока (по имени сервиса-писателя; состав зафиксирован в
[`rag/events.py`](../rag/events.py) `STREAMS` — `api` и `indexing`):

**`api`** (пишет `rag-api`):

| тип | когда | поля (основные) |
|---|---|---|
| `search` | каждый вызов `/search` (включая нулевые результаты и ошибки) | `request_id`, `channel`, `principal`, `query_preview`, `filters`, `duration_ms`, `results`, `hybrid`, `first_source`, `first_url`, `tokens`, `cached`, `ok`, `error` |
| `embed_search` | вызов эмбеддинга запроса | `request_id`, `channel`, `query_preview`, `model`, `duration_ms`, `ok`, `error` |
| `retrieval_route` | маршрутизация многорежимного поиска: по одному событию на провайдера (включая исключённых до вызова) | `request_id`, `provider`, `status` (`ok`/`empty`/`error`/`skipped`), `reason` (`acl`/`breaker`, если исключён до вызова), `failure_kind` (категория сбоя: `config`/`blocked`/`dns`/`network`/`timeout`/`status`/`size`/`protocol`/`deadline`/`parse`/`acl`/`breaker`/`internal`), `elapsed_ms`, `hits`. Текст запроса и адреса не пишутся |
| `lesson_save` / `lesson_search` / `lesson_update` / `lesson_confirm` / `lesson_invalidate` / `lesson_contradictions` / `lesson_reuse` | операции памяти агентов `/lessons*` (при включённой `RAG_LESSONS_ENABLED`), включая отклонённые (право/валидация/конфликт) | `request_id`, `channel`, `principal`, `ok`, `error`, `duration_ms` и поля операции: `lesson_save` — `lesson_id`, `status`, `revision`, `created`, `duplicate`, `possible_duplicates` (число); `lesson_search` — `query_preview`, `results`, `tokens`, `hybrid`; `lesson_contradictions` — `items`, `total` (только счётчики, содержимое записей); `lesson_reuse` — `lesson_id`, `outcome`, `found`, `agent` (после скрабки: паттерны секретных форматов плюс маскировка известных значений, ≤ 300 символов) и `note_preview` (превью заметки после скрабки); остальные — `lesson_id`, `status`, `revision`, `found`. Содержимое уроков не пишется, запрос — только обрезанное превью (`events.preview`) |
| `error` | ошибки уровня API (например, недоступен Qdrant в `/status`); для памяти — деградировавшие, но успешные операции (`lessons_point_sync`, `lessons_collection`, `lessons_startup`, `lessons_dense`) | `component`, `operation`, `source`, `message` (до 300 символов, секреты вырезаны), `request_id`, `principal` |
| `acl_reload_error` | ошибка горячей перезагрузки ACL-файла `RAG_ACL_FILE`: api остаётся на прежнем store | `component` (`api`), `operation` (`acl_reload`), `message` (путь файла и текст валидации, секреты вырезаны), `request_id` (`null`) |

Поле `principal` — **имя** principal'а API-ключа (не секрет); есть у
событий `search`, `error` и всех `lesson_*`, так что `request_id` привязан к
ключу, сделавшему вызов
(реализация — `rag/api/services/search.py`, `rag/api/services/lessons.py`;
`None`, если событие вне зоны аутентифицированного запроса).

**`indexing`** (пишет `rag-indexer`):

| тип | когда | поля (основные) |
|---|---|---|
| `doc_upsert` | запись одного документа: `op` = `added` (новый путь) или `updated` (замена); неизменённые документы не журналируются | `run_id`, `op`, `source`, `path`, `chunks`, `title`, `url` |
| `doc_duplicate` | дедупликация: нормализованный текст уже проиндексирован под другим `(key, path)` | `run_id`, `source`, `path`, `duplicate_of` |
| `embed_index` | вызов эмбеддинга при индексации | `run_id`, `source`, `path`, `chunks`, `model`, `duration_ms`, `ok`, `error` |
| `run_progress` | прогресс цикла (батчи по 25 файлов; `total` = null, если объём работы заранее неизвестен) | `run_id`, `phase`, `processed`, `added`, `updated`, `skipped`, `errors`, `total` |
| `error` | сбои циклов/источников/операций | `component`, `operation`, `source`, `message`, `run_id` |
| `notify_error` | сбой доставки webhook/telegram | `channel`, `url` (секреты вырезаны), `error` |

`run_id` (`run-<12 hex>`) выдаётся на каждый цикл индексации, печатается в лог
контейнера и попадает в события — по нему записи журнала связываются с серверным
логом. `request_id` (`12 hex`) — на каждый поисковый запрос.

Поле `channel` событий потока `api` — откуда пришёл вызов; значения: `api` (REST
API), `web` (веб-панель), `mcp` (MCP-сервер, вызов с ключом клиента), `mcp-anon`
(MCP-вызов без ключа клиента, обслуженный сервисным ключом).
Канал передаёт вызывающая сторона заголовком `X-RAG-Channel` (недоверенная
метка: перед записью в журнал усекается до короткого токена; по умолчанию —
`api`).

### Жёсткие правила журнала

- никогда не пишутся ключи, токены, заголовки авторизации и полные тексты
  документов; текст запроса хранится только как **зачищенный (scrubbed) и
  обрезанный preview** (до 120 символов, `PREVIEW_CHARS`; секреты заменяются
  до обрезки);
- каждое строковое поле события (`message`, `error`, `url`, вложенные
  значения — оба потока, `api` и `indexing`) проходит санитизацию перед
  записью в JSONL (`rag/secrets.py::scrub_structure`): распознаются
  форматы секретов (URL с учётами, DSN, Bearer/Basic, заголовки,
  query-параметры), поэтому утечка не зависит от того, какое поле пишет
  сервис; тексты ошибок в `state.json` и `ack.json` санитизируются тем же
  скраббером (подробности — [SECURITY.md](SECURITY.md));
- сбой записи события не ломает сервис: IO-ошибки печатаются в stderr и
  проглатываются;
- отсутствующее измерение не сообщается как ноль: читатели возвращают `null`/
  пустой список, если потока/файла нет.

### Как читать журнал

- **через панель** (порт 8082): `GET /events/search`, `GET /events/recent`
  (недавние добавления/обновления), `GET /events/errors` — подробности и про
  право `sensitive` — в [WEB-PANEL.md](WEB-PANEL.md);
- **напрямую из файлов тома**:

```bash
docker volume inspect tamir-rag_rag-events   # путь тома на хосте
# или из контейнера:
docker exec rag-indexer tail -n 20 /events/indexing-$(date -u +%Y%m%d).jsonl
```

- битая последняя строка (обрыв записи при крэше) при чтении пропускается.

## Метрики API

Оба эндпоинта требуют заголовок `x-api-key` (как остальной API); реализация —
[`rag/api/routes/metrics.py`](../rag/api/routes/metrics.py) и
[`rag/api/services/metrics.py`](../rag/api/services/metrics.py). Метрики —
агрегация журнала событий, а не отдельный счётчик.

### `GET /metrics` — JSON

```json
{
  "search": {
    "generated_at": "2026-12-11T09:00:00Z",
    "1h":  {"count": 42, "error_rate": 0.0238, "median_ms": 118.4, "p95_ms": 310.2,
            "p99_ms": 402.7, "tokens_delivered": 51200, "tokens_avg": 1219.0,
            "cached_hits": 3},
    "24h": { "…": "…" },
    "7d":  { "…": "…" }
  },
  "indexer": {
    "heartbeat": {"ts": "…", "cycle": 123, "phase": "idle", "run_id": "run-…", "sleep_seconds": 300},
    "last_run":  {"type": "run_progress", "processed": 10, "added": 2, "updated": 1,
                  "skipped": 7, "errors": 0, "total": 10, "duration_ms": 8421}
  }
}
```

- периоды — `1h` / `24h` / `7d` (`PERIODS_SECONDS`);
- `error_rate` — доля событий `search` с `ok: false`; `median_ms`/`p95_ms`/
  `p99_ms` — перцентили `duration_ms` (nearest-rank);
- `tokens_delivered`/`tokens_avg` — токены контекста, фактически выданные
  клиентам; `cached_hits` — выдачи из кэша поиска;
- **нет измерений — нет нулей**: при отсутствии выборок rate и перцентили
  `null` (а `count: 0` — честный ноль: запросов не было);
- раздел `indexer` — heartbeat (живость) и последнее событие `run_progress`.

### `GET /metrics/prometheus` — формат Prometheus

Те же числа в text exposition format (`text/plain; version=0.0.4`). Это
**гейджи с окном, а не счётчики**: источник — журнал событий, который обрезается
по retention, монотонно растущий счётчик был бы неправдой. Имена метрик:

| Метрика | Тип | Смысл |
|---|---|---|
| `rag_search_requests_total{period}` | gauge | число поисковых запросов в окне |
| `rag_search_errors_total{period}` | gauge | число ошибок поиска в окне |
| `rag_search_duration_ms{period,quantile}` | gauge | перцентили латентности (`quantile="0.5"` / `"0.95"` / `"0.99"`) |
| `rag_search_tokens_delivered{period}` | gauge | доставленные токены контекста |
| `rag_search_tokens_avg{period}` | gauge | средний размер контекста на запрос |
| `rag_search_cache_hits_total{period}` | gauge | попадания кэша поиска |
| `rag_indexer_last_heartbeat_unix_seconds` | gauge | unix-время последнего heartbeat индексатора |
| `rag_indexer_last_run_{processed,added,updated,skipped,errors}` | gauge | показатели последнего прогона индексатора |
| `rag_indexer_last_run_duration_ms` | gauge | длительность синхронизации источника терминального события `run_progress` (у журналов до появления поля гейджа нет: отсутствие измерения — не ноль) |

## Prometheus и Grafana

В [`deploy/grafana/`](../deploy/grafana/) лежат готовые артефакты
интеграции (подробности и сниппеты — в
[`deploy/grafana/README.md`](../deploy/grafana/README.md)):

- `dashboards/rag-overview.json` — дашборд Grafana «RAG overview»: Searches
  (24h), Error rate (24h), p95 latency (24h), Cache hits (24h), Tokens
  delivered (24h), Indexer heartbeat age, латентность p50/p95 и токены (окно
  1h), Indexer last run, панели журнала событий из Loki;
- `promtail-config.yml` — конфиг promtail для сбора JSONL-журнала в Loki;
- в README — пример scrape-конфигурации Prometheus и правила алертов
  (`RagIndexerStale`, `RagSearchErrorRate`).

Нюанс подключения: `GET /metrics/prometheus` требует `x-api-key`, а scrape-конфиг
Prometheus из коробки умеет слать только `Authorization`/`Basic`/OAuth2 —
прямой скрейп получит 401. Рабочие варианты (из README): reverse proxy
внутренней сети, подставляющий заголовок, либо node_exporter `textfile`
collector. Пороги алерта «индексатор молчит» учитывайте паузу control plane и
окно активности: в эти моменты тишина — норма, heartbeat продолжает писаться с
`phase=window-paused`. Установка и ресурсы стека — [INSTALLATION.md](INSTALLATION.md),
[RESOURCES.md](RESOURCES.md).

## Loki

**Готового Loki-стека в репозитории нет.** В
[`../docker-compose.yml`](../docker-compose.yml) нет сервисов Loki, promtail или
Grafana — они не входят в поставку. Репозиторий даёт артефакты для
самостоятельного подключения:

- конфиг promtail (`deploy/grafana/promtail-config.yml`) — tail'ит
  `/events/*-*.jsonl` тома `rag-events` в Loki (`http://loki:3100/...`),
  вытаскивая `type`/`component`/`operation` в labels; путь тома в `__path__`
  нужно поправить под свой хост;
- пример добавления сервисов `loki` + `promtail` к существующему compose-стеку —
  в [`deploy/grafana/README.md`](../deploy/grafana/README.md);
- журнал событий можно собирать и Loki-side из JSONL-томов или Docker logs —
  это за пределами репозитория.

Итог: журнал событий можно отдать в Loki через promtail (конфиг в репозитории),
но сам стек Loki/Grafana разворачивается отдельно — в поставку docker-compose
он не входит.

## Уведомления об индексации

Реализация — [`rag/notify.py`](../rag/notify.py). После каждого цикла
индексации результат анонсируется наружу (`notify.notify_cycle` в
[`rag/indexer/main.py`](../rag/indexer/main.py)): **один анонс на цикл**. Оба
канала выключены по умолчанию (пустая переменная = no-op); сбой доставки
индексацию не роняет — ошибки попадают в журнал как `notify_error` на потоке
`indexing`.

### Webhooks

- `RAG_WEBHOOK_URLS` — список URL через запятую; на каждый цикл — один POST на
  каждый URL, тело:

```json
{"event": "sync.completed", "ts": "2026-12-11T09:00:00Z", "duration_sec": 12.3, "documents": 42, "duplicates": 1}
```

  (`sync.error` — с полем `error`; статистика цикла spread'ится на верхний
  уровень);
- `RAG_WEBHOOK_SECRET` — если задан, тело подписывается HMAC-SHA256 и
  отправляется заголовком `X-RAG-Signature: sha256=<hex>`; проверяйте подпись
  по сырому телу запроса;
- `RAG_WEBHOOK_TIMEOUT_SEC` — таймаут запроса (по умолчанию **10** с);
- `RAG_WEBHOOK_RETRIES` — дополнительные попытки после первой (по умолчанию
  **2**, т.е. до 3 попыток на URL), backoff ~0.5 с × номер попытки.

### Telegram

- включается только когда заданы **обе** переменные:
  `RAG_TELEGRAM_BOT_TOKEN` + `RAG_TELEGRAM_CHAT_ID`;
- один `sendMessage` на цикл: успех — счётчики и длительность
  (`RAG indexer: sync cycle completed`), сбой — короткая сводка ошибки;
  текст обрезается до лимита Bot API — **4096** символов;
- таймаут берётся из `RAG_WEBHOOK_TIMEOUT_SEC`; токен бота никогда не
  логируется (в журнал уходит фиксированный плейсхолдер URL).

### Устойчивость

Ошибки соединения, не-2xx и таймауты не прерывают индексатор: доставка
журналируется (`notify_error`: канал, URL с вырезанными учётами, ошибка до
300 символов) и проглатывается. Учётные данные в URL (`user:pass@`) вырезаются до
записи в журнал. Короткий пример с вопросами — в [FAQ.md](FAQ.md).

## Здоровье и состояние

- **`GET /health`** — единственный эндпоинт без `x-api-key` (для readiness
  probes): проверяет доступность коллекции Qdrant и возвращает
  `{"status": "ok", "qdrant": "ok", "lexical": <bool>}`; при недоступности —
  `503` с замаскированным detail. Формат — в [API.md](API.md);
- **`POST /status`** (под `x-api-key`) — статистика коллекции (`points`,
  `indexed`, модель и размерность эмбеддингов), фасеты `by_repo`/`by_source`,
  состояние lexical-канала, поисковые настройки, блок `sources` — freshness
  каждого источника из состояния индексатора, и секция `retrieval` —
  развёрнутый план провайдеров поиска (источник, default-выборка, лимиты
  маршрутизации, состояние breaker по провайдерам; read-only и дешёвая,
  сбой конфигурации деградирует в пустую секцию). Полный отчёт —
  `GET /retrieval/providers`. Формат — в [API.md](API.md);
- **heartbeat индексатора** — сигнал живости для `/status` и `/metrics`:
  файл `heartbeat.json` (одиночный режим) или `heartbeat.{WORKER_ID}.json`
  (distributed) на томе `rag-events`. Пишется в начале и конце цикла, а также
  чанками во время долгого сна вне окна активности. Фазы: `sync` (цикл идёт),
  `idle` (между циклами), `window-paused` (вне окна, есть `sleep_seconds`),
  `paused` (пауза control plane). Управление паузой/триггерами —
  [CONTROL.md](CONTROL.md).

## Безопасность и секреты

- текст запроса в журнале — только scrubbed preview (секреты заменяются до
  обрезки, полные тексты не хранятся); доступ к полным текстам — отдельное
  право, журнал его не выдаёт;
- файлы-секреты (`is_secret_path`) не индексируются вообще; значения,
  похожие на секреты, в индексируемых текстах заменяются на `[REDACTED]` до
  чанкинга;
- OCR API key и telegram bot token никогда не попадают ни в логи, ни в журнал;
  URL webhook'ов журналируются с вырезанными учётами;
- в панели право `sensitive` (отдельное от `view`/`manage`, по умолчанию
  false) открывает полные query preview и тексты ошибок в просмотре журнала;
  без него поля заменяются на `"[redacted]"`. Подробности —
  [WEB-PANEL.md](WEB-PANEL.md).

## См. также

- [API.md](API.md) — форматы `/health`, `/status`, `/metrics`
- [RETRIEVAL.md](RETRIEVAL.md) — журнал `retrieval_route` и реестр провайдеров поиска
- [WEB-PANEL.md](WEB-PANEL.md) — просмотр журнала в панели, право `sensitive`
- [CONTROL.md](CONTROL.md) — пауза и триггеры (влияют на фазы heartbeat)
- [INDEXING.md](INDEXING.md) — что пишется в журнал индексации, расписание циклов
- [RESOURCES.md](RESOURCES.md) — лимиты и наблюдение за потреблением
- [TROUBLESHOOTING.md](TROUBLESHOOTING.md) — диагностика по журналу и heartbeat
- [FAQ.md](FAQ.md) — краткие ответы про уведомления и мониторинг