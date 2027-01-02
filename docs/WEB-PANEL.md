[← Документация](README.md)

# Веб-панель (backend)

Справочник серверной части панели управления RAG: API, аутентификация, роли,
управление сервисами. Источник истины — код в `rag/web/` (`main.py`, `auth.py`,
`settings.py`, `resources.py`, `clients.py`, `dockerctl.py`, `events_view.py`,
`proxy.py`, `tools.py`) и `rag/control.py`.

## Назначение и текущий статус

Реализована **серверная часть (backend)** панели и её API: сессии, обзор
состояния стека, журнал событий, управление индексацией, реранкером, ресурсами и
docker-сервисами, готовые сниппеты подключения клиентов.

**Графический фронтенд в репозиторий не входит**: в `rag-web` живёт только
FastAPI-приложение (`rag/web/main.py`). Все описанные эндпоинты — это API,
которое может использовать любой UI или скрипт; все права проверяются на
сервере, фронтенд не считается доверенным.

## Развёртывание

Сервис `web` в [docker-compose.yml](../docker-compose.yml):

- контейнер `rag-web`, внутри слушает порт 8080, на хост публикуется как
  `${RAG_BIND_IP:-127.0.0.1}:8082:8080` — по умолчанию только loopback;
  `RAG_BIND_IP` может указывать, например, на Tailscale-адрес хоста;
- `env_file: .env`, плюс `RAG_API_URL: http://api:8080` — панель ходит в REST API
  только по внутренней docker-сети;
- тома: `rag-control` (панель — единственный писатель команд и аудита),
  `rag-events` (read-only: просмотр журнала и heartbeat индексатора),
  `rag-proxy-sock` (unix-сокет scoped-прокси), `/var/run/docker.sock`
  (docker-операции; в режиме прокси — мёртвое монтирование, см. ниже);
- лимиты ресурсов: 0.2 CPU / 256 MiB (контракт в комментариях compose-файла).

**Docker-операции и scoped-прокси (RAG-74, фиче-флаг — по умолчанию выключен).**
По умолчанию `rag-web` монтирует host `/var/run/docker.sock` и вызывает docker
CLI напрямую. Режим прокси включается при установке тремя строками в `.env`
(`COMPOSE_PROFILES=docker-proxy`,
`RAG_DOCKER_PROXY_URL=unix:///run/docker-proxy/docker.sock`,
`RAG_WEB_DOCKER_SOCK=/dev/null`): контейнер `rag-proxy` становится единственным
держателем сокета и пропускает к демону только allow-list'ные операции панели
(inspect/stats/df, start/stop/restart, лимиты, фиксированный `rag.backup`
exec в `rag-api`), всё остальное — 403 (fail-closed); у панели сокета не
остаётся. Операции панели при этом не меняются: те же эндпоинты, ответы и
авторизация. Подробно — [SECURITY.md](SECURITY.md).

**Требование защищённости.** Доступ к `/var/run/docker.sock` равнозначен root на
хосте (в режиме прокси сокет держит `rag-proxy` — принцип тот же). Панель нельзя
публиковать в открытый интернет: только loopback/Tailscale или реверс-прокси с
аутентификацией. Модель безопасности — [SECURITY.md](SECURITY.md).

Запуск вне compose (локальная разработка): `uvicorn rag.web.main:app`
(порт внутри контейнера — 8080). Без `RAG_WEB_SESSION_SECRET` приложение не
стартует.

## Аутентификация и сессии

Модель — `rag/web/auth.py`:

- Сессия — подписанная cookie `rag_web_session`:
  `base64url(payload).base64url(hmac_sha256(payload))`, где payload —
  `{"u": user, "r": role, "s": sensitive, "e": exp_epoch}`. Серверного хранилища
  сессий нет: отзыв — поворотом `RAG_WEB_SESSION_SECRET` (разлогинивает всех)
  или истечением срока.
- Cookie ставится с `httponly`, `samesite=strict`, `path=/`; флаг `Secure`
  включается `RAG_WEB_COOKIE_SECURE` (нужно за TLS-реверс-прокси).
- `RAG_WEB_SESSION_SECRET` — обязателен: без него модуль настроек падает при
  импорте (`RuntimeError: not_configured`), панель не стартует.
- TTL сессии — `RAG_WEB_SESSION_TTL_HOURS` (по умолчанию 12, минимум 1).
- Пользователь, удалённый из `RAG_WEB_USERS`, теряет доступ сразу:
  `current_user` сверяет имя из cookie с текущим конфигом, а не доверяет cookie.
- Право `sensitive` всегда читается из текущего конфига, а не из cookie.
- Пароли проверяются за константное время (PBKDF2-HMAC-SHA256, 200 000 итераций).
- Троттлинг входа: 10 неудачных попыток за 5 минут на IP → `429`
  (`rag/web/main.py::_throttle`). Проверка выполняется и для несуществующего
  пользователя, чтобы время ответа не выдавало наличие учётной записи.

## Пользователи

Пользователи задаются JSON-картой в `RAG_WEB_USERS` (переменная окружения):

```
RAG_WEB_USERS='{"admin": {"password_hash": "pbkdf2_sha256$200000$<SALT_HEX>$<HASH_HEX>", "role": "manage", "sensitive": true}}'
```

- `role` — `view` или `manage` (по умолчанию `view`);
- `sensitive` — отдельное право (по умолчанию `false`), см. ниже;
- хэш пароля генерируется утилитой `rag/web/tools.py`:

```bash
python -m rag.web.tools <PASSWORD>
# печатает: pbkdf2_sha256$200000$<SALT_HEX>$<HASH_HEX>
```

Хэш в git, логи и панель не попадает; в примерах ниже — только плейсхолдеры.
JSON в `.env` берите в одинарные кавычки: compose интерполирует `$` в значениях
env-файла, и `$` в хэше будет съеден. Пример карты — в
[.env.example](../.env.example).

### Пользователи в панели (`users.json`)

Пользователей можно заводить и менять прямо из панели: они лежат в `users.json`
на control-томе (формат version 1):

```json
{
  "version": 1,
  "users": [
    {"name": "operator", "password_hash": "pbkdf2_sha256$200000$<SALT>$<HASH>",
     "roles": ["manage"], "enabled": true, "updated_at": "2026-12-21T10:00:00Z"}
  ]
}
```

- `roles` — непустой набор из `view`, `manage`, `sensitive`: роль `manage`
  даёт управляющие действия, `sensitive` — отдельное право из таблицы выше;
- `enabled: false` — пользователь не проходит вход, а его активная сессия
  сразу теряет доступ (как при удалении имени из `RAG_WEB_USERS`);
- слияние с env: пользователи `RAG_WEB_USERS` и `users.json` объединяются;
  при пересечении имён приоритет у env-пользователя (env — bootstrap/legacy),
  среди дублей внутри файла действует первое вхождение;
- env-пользователя через панель нельзя ни обновить, ни удалить (`409`):
  его карта живёт в `.env` — правьте `.env` и перезапускайте панель;
- защита от lockout: последнего активного пользователя с ролью `manage`
  нельзя отключить, удалить или снять с него `manage` (`409`);
- пароль при создании/смене — не менее 10 символов; хэшируются тем же
  PBKDF2-HMAC-SHA256, что и env-карта (`rag/web/auth.py`); хэши и пароли
  никогда не возвращаются в ответах и не попадают в аудит;
- горячая перезагрузка: файл перечитывается по stat (TTL 5 секунд); битый файл
  при старте панели — fail-fast (приложение не стартует), при горячей
  перезагрузке — прежнее хранилище, warning в лог и запись `users_reload_error`
  в audit-журнале;
- CRUD аудируется операциями `user_create`, `user_update`, `user_delete`
  (в `params` только имя и роли).

## Роли и права

Проверка — `rag/web/auth.py` (`require_user`, `require_manage`) и
`rag/web/events_view.py`:

| Право | Что даёт |
|---|---|
| Аутентификация (любая валидная сессия) | Чтение: `/overview`, `/api/status`, `/api/metrics`, `/events/*`, `/connection`, `/resources`, `/control/state`, `/control/progress`, `/control/processors`, `GET /control/schedule`, `GET /control/sources`, `GET /control/mcp-tools`, `GET /control/models`, `GET /control/retrieval`, `GET /control/backups`, `/auth/me` |
| Роль `manage` | Управляющие действия: `/control/pause`, `/control/sync`, `/control/rerank`, `/control/docker`, `/control/audit`, `POST /resources`, `/control/users*`, `PUT /control/schedule`, `PUT /control/sources`, `PUT /control/mcp-tools`, `PUT /control/models`, `PUT /control/retrieval`, `POST /control/backups`, `POST /control/backups/{name}/restore` |
| Право `sensitive` (отдельное, не роль) | Полные превью запросов и детали ошибок в журнале событий; полные значения API-ключей и ключ в curl-сниппетах на `/connection` |

Механика:

- Нет/просрочена/неподписана сессия → `401` (`authentication required`).
- Не-`manage` на управляющем эндпоинте → `403` (`manage role required`).
- Без `sensitive` поля `query_preview`, `error`, `message` в журнале заменяются
  на `"[redacted]"` — форма ответа не меняется, фронтенду не нужно ветвиться
  (`rag/web/events_view.py`).
- Каждый запрос проверяется на сервере заново; права из cookie не доверяются.

## Каталог API панели

Полный список роутеров — `rag/web/main.py`. Колонка «Роль»: `—` без аутентификации,
`user` — любая валидная сессия, `manage` — роль `manage`.

| Метод | Путь | Роль | Назначение |
|---|---|---|---|
| `GET` | `/health` | — | Живость backend: `{"status": "ok", "version": "..."}` |
| `POST` | `/auth/login` | — | Вход; ставит сессионную cookie; троттлинг 10/5 мин на IP |
| `POST` | `/auth/logout` | — | Удаляет cookie сессии |
| `GET` | `/auth/me` | user | Текущий пользователь: `{"user", "role", "sensitive"}` |
| `GET` | `/api/status` | user | Прокси `POST /status` к REST API (ключ сервер-side) |
| `GET` | `/api/metrics` | user | Прокси `GET /metrics` к REST API |
| `GET` | `/events/search` | user | События `search` журнала: `limit` (1..1000, по умолчанию 100), `since` |
| `GET` | `/events/recent` | user | Последние добавления/обновления документов (`doc_upsert`): `limit` (по умолчанию 50) |
| `GET` | `/events/errors` | user | Ошибки обоих потоков журнала: `limit` (по умолчанию 100) |
| `GET` | `/overview` | user | Один polling-запрос: сервисы, статистика, диск, индексатор, модели |
| `GET` | `/connection` | user | Эндпоинты + готовые сниппеты клиентов (ключи — с учётом `sensitive`) |
| `GET` | `/resources` | user | Лимиты/потребление/рекомендации по сервисам + сохранённый выбор |
| `POST` | `/resources` | manage | Применить и зафиксировать лимиты CPU/RAM (`docker update`) |
| `GET` | `/control/state` | user | Пауза, последний ack, ожидающий trigger, запрошенный режим реранкера, статусы сервисов |
| `POST` | `/control/pause` | manage | Пауза/возобновление индексации |
| `POST` | `/control/sync` | manage | Запуск синхронизации, в том числе полной переиндексации |
| `POST` | `/control/rerank` | manage | Переключить режим реранкера |
| `POST` | `/control/docker` | manage | Docker-операции по allow-list |
| `GET` | `/control/audit` | manage | Аудит-лог (`limit`, по умолчанию 200) |
| `GET` | `/control/acl/keys` | manage | API-ключи из `acl.json`; значения маскируются, полные только при праве `sensitive` |
| `POST` | `/control/acl/keys` | manage | Создать ключ только со скоупами; секрет генерирует панель и отдаётся в ответе один раз |
| `PUT` | `/control/acl/keys/{name}` | manage | Сменить скоупы ключа; минимум один скоуп должен остаться |
| `DELETE` | `/control/acl/keys/{name}` | manage | Отозвать ключ (удалить запись из `acl.json`) |
| `POST` | `/control/acl/keys/{name}/rotate` | manage | Ротация секрета ключа: имя и скоупы сохраняются, новый секрет отдаётся в ответе один раз |
| `GET` | `/control/users` | manage | Пользователи панели (слияние env + `users.json`) без хэшей |
| `POST` | `/control/users` | manage | Создать пользователя: пароль (не менее 10 символов), `roles`, `enabled` |
| `PUT` | `/control/users/{name}` | manage | Частично обновить пользователя: пароль, `roles`, `enabled` |
| `DELETE` | `/control/users/{name}` | manage | Удалить пользователя из `users.json` |
| `GET` | `/control/schedule` | user | Расписание индексации: по каждому полю `{value, source}` |
| `PUT` | `/control/schedule` | manage | Частично обновить `schedule.json` |
| `GET` | `/control/sources` | user | Источники реестра: `enabled` + freshness из `/status` |
| `PUT` | `/control/sources` | manage | Задать отключённые источники (`sources.json`) |
| `GET` | `/control/mcp-tools` | user | Фактический набор MCP tools + источник (control/env/all) |
| `PUT` | `/control/mcp-tools` | manage | Задать набор (`mcp_tools.json`) или сброс `{"all": true}` |
| `GET` | `/control/models` | user | План моделей эмбеддингов + источник (control/env/default), фактический план из `/status`, каталог известных моделей |
| `PUT` | `/control/models` | manage | Задать план (`models.json`) или сброс `{"all": true}`; применение — рестарт индексатора + полная переиндексация |
| `GET` | `/control/retrieval` | user | План провайдеров поиска + источник (control/env/default), каталог адаптеров, фактический план из `/status` |
| `PUT` | `/control/retrieval` | manage | Задать план (`retrieval_providers.json`) или сброс `{"all": true}`; применение — без рестарта |
| `GET` | `/control/backups` | user | Бандлы резервных копий (чтение `manifest.json`) |
| `POST` | `/control/backups` | manage | Снять снапшот-бандл через контейнер api |
| `POST` | `/control/backups/{name}/restore` | manage | Восстановить бандл (обязателен `{"confirm": true}`) |
| `GET` | `/control/progress` | user | Heartbeat, пауза, активная команда, события `run_progress` |
| `GET` | `/control/processors` | user | Процессоры документов, встроенные экстракторы, статус OCR |

### Сессии

```bash
# вход (cookie складываем в файл)
curl -sS -X POST http://127.0.0.1:8082/auth/login \
  -H 'Content-Type: application/json' \
  -d '{"username": "admin", "password": "<PASSWORD>"}' \
  -c cookies.txt
```

```json
{"user": "admin", "role": "manage", "sensitive": true}
```

Ошибка: `401` (`invalid username or password`); `429` при превышении троттлинга.
Выход: `POST /auth/logout` → `{"ok": true}`. Текущий пользователь:
`GET /auth/me` с cookie → `{"user": "...", "role": "...", "sensitive": ...}`.

### Прокси к REST API

`GET /api/status` и `GET /api/metrics` ходят в REST API с серверным ключом
(первый ключ из `RAG_API_KEYS` в отсортированном порядке, `rag/web/settings.py`)
и меткой `X-RAG-Channel: web`. Ключ в браузер не передаётся, сессионная cookie
в API не пересылается (`rag/web/proxy.py`). Ошибки: `502`, если API недоступен;
иначе код и `detail` API проходят наружу (API сам маскирует свои ошибки).

### Журнал событий

Пример элемента `GET /events/search` (новые сверху; поля `query_preview`/`error`
без права `sensitive` — `"[redacted]"`):

```json
[
  {
    "ts": "2026-12-10T22:05:11Z",
    "request_id": "<REQUEST_ID>",
    "channel": "api",
    "query_preview": "<PREVIEW>",
    "filters": {"source": "git"},
    "duration_ms": 143.2,
    "results": 3,
    "hybrid": false,
    "first_source": "git",
    "first_url": "<URL>",
    "ok": true,
    "error": null
  }
]
```

`GET /events/recent` — поля `ts`, `run_id`, `op`, `source`, `path`, `chunks`,
`title`, `url` (title/url — идентификаторы отображения, видны и без `sensitive`).
`GET /events/errors` — поля `ts`, `component`, `operation`, `source`, `message`,
`request_id`, `run_id`.

### Обзор

`GET /overview` собирает за один запрос (`rag/web/main.py::overview`):

```json
{
  "services": [
    {"service": "qdrant", "container": "rag-qdrant", "status": "running"}
  ],
  "stats": {
    "rag-api": {"cpu_percent": "0.5%", "mem_usage": "312MiB / 3.5GiB", "mem_percent": "8.7%"}
  },
  "disk": [
    {"type": "Images", "total": "5", "active": "3", "size": "2.1GB", "reclaimable": "0B"}
  ],
  "indexer": {"paused": false, "heartbeat": null},
  "model": {
    "embed_model": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
    "embed_loaded": true,
    "rerank_requested": null,
    "rerank_effective": "none",
    "rerank_model_available": false,
    "rerank_model_loaded": false,
    "rerank_last_error": null
  }
}
```

- `services` — `docker inspect` всех пяти контейнеров (`running`/`exited`/.../`unknown`);
- `stats` — `docker stats --no-stream` только по запущенным контейнерам;
- `disk` — `docker system df` хоста;
- `indexer.heartbeat` — heartbeat индексатора из журнала событий (`null`, если его нет);
- `model` — данные через `/status` API; `null`, если API недоступен (отсутствующее
  измерение — не сбой).

### Подключение клиентов

`GET /connection` (`rag/web/clients.py`) отдаёт сетевые параметры и готовые
сниппеты. База ссылок — `RAG_PUBLIC_URL`, иначе `http://<RAG_BIND_IP>`
(по умолчанию `127.0.0.1`). Пример для пользователя без `sensitive`:

```json
{
  "endpoints": {
    "api": {"url": "http://127.0.0.1:8080", "auth": "x-api-key header", "scope": "loopback-only"},
    "mcp": {"url": "http://127.0.0.1:8081/mcp", "transport": "streamable-http"},
    "web": {"url": "http://127.0.0.1:8082"},
    "qdrant": {"internal": true, "scope": "docker network only"}
  },
  "network": {"bind_ip": "127.0.0.1", "api_port": 8080, "mcp_port": 8081, "web_port": 8082},
  "api_keys": [{"index": 0, "preview": "abcd...wxyz", "value": null}],
  "snippets": {
    "opencode": {"mcp": {"rag": {"type": "remote", "url": "http://127.0.0.1:8081/mcp", "enabled": true}}},
    "mcp_generic": {"mcpServers": {"rag": {"type": "streamable-http", "url": "http://127.0.0.1:8081/mcp"}}},
    "curl_search": "curl -sS -X POST -H 'x-api-key: <KEY>' -H 'Content-Type: application/json' -d '{\"query\": \"...\", \"top_k\": 3}' http://127.0.0.1:8080/search",
    "curl_status": "curl -sS -X POST -H 'x-api-key: <KEY>' http://127.0.0.1:8080/status"
  }
}
```

Маскирование ключей: превью — `first4...last4` (для ключей длиннее 8, иначе
`****`); полное значение (`api_keys[].value`) и реальный ключ в curl-сниппетах
только у пользователей с правом `sensitive`, остальные получают `null` и
плейсхолдер `<KEY>`. `QDRANT_API_KEY` не раскрывается никогда. Порт MCP берётся
из `MCP_PORT` (по умолчанию 8081). Сниппеты для агентов — также в
[MCP.md](MCP.md) и [integrations.md](integrations.md).

### Ресурсы

`GET /resources` — по каждому сервису (`qdrant`, `indexer`, `api`, `mcp`, `web`):
текущие лимиты (`docker inspect`), фактическое потребление (`docker stats`,
best-effort), рекомендуемые значения из контракта docker-compose и статус
допустимости: `ok` | `unlimited` | `below_min` | `critical` | `missing`. Плюс
`allowed_range` (cpus 0.1..4.0, memory_mb 128..8192), суммы `totals` и сохранённый
выбор `selected` (control-том, `resources.json`).

`POST /resources` (роль `manage`) применяет выбор через `docker update` без
рестарта и фиксирует его в `resources.json`; при каждом старте панели выбор
применяется заново (`docker update` не переживает пересоздание контейнера):

```bash
curl -sS -X POST http://127.0.0.1:8082/resources \
  -H 'Content-Type: application/json' -b cookies.txt \
  -d '{"service": "api", "cpus": 0.5, "memory_mb": 3584}'
```

```json
{"ok": true, "service": "api", "applied": {"cpus": 0.5, "memory_mb": 3584}, "selected": {"api": {"cpus": 0.5, "memory_mb": 3584, "updated_at": "2026-12-10T22:20:00Z", "by": "admin"}}}
```

Коды ошибок: `404` — неизвестный сервис; `422` — не задан ни `cpus`, ни
`memory_mb`, либо значение вне диапазона; `502` — сбой `docker update`. Диапазоны и
рекомендации по сервисам подробно — в [RESOURCES.md](RESOURCES.md).

### Управление индексацией и сервисами

Все управляющие эндпоинты — роль `manage`, каждая команда аудируется
(`rag/control.py::audit`).

**Пауза/возобновление индексации** — `POST /control/pause`:

```bash
curl -sS -X POST http://127.0.0.1:8082/control/pause \
  -H 'Content-Type: application/json' -b cookies.txt \
  -d '{"paused": true}'
```

```json
{"paused": true, "requested_at": "2026-12-10T22:21:00Z", "requested_by": "admin", "command_id": "cmd-<ID>"}
```

Индексатор останавливается на сохранённой границе батча: прогресс сохранён,
поиск продолжает работать по существующему индексу.

**Синхронизация / полная переиндексация** — `POST /control/sync`:

```bash
curl -sS -X POST http://127.0.0.1:8082/control/sync \
  -H 'Content-Type: application/json' -b cookies.txt \
  -d '{"scope": "source", "source": "youtrack:TAM", "full": false}'
```

Поля: `scope` — `all` | `source` (обязателен `source`: `owner/repo` или
`name:slug`); `full` — полная переиндексация со сбросом state. Ответ — та же
структура, что у pause, с `command_id`. Ошибка валидации — `400`.

**Реранкер** — `POST /control/rerank`:

```bash
curl -sS -X POST http://127.0.0.1:8082/control/rerank \
  -H 'Content-Type: application/json' -b cookies.txt \
  -d '{"mode": "blend"}'
```

Режимы — `none` | `blend` | `ce` (иначе `400`). Включение (`mode != "none"`)
разрешено только при наличии файлов модели в контейнере API (проверка через
`/status`); иначе `409` (`reranker model files are not present in the API
container`). `502` от API проходит наружу: без проверки включение недопустимо.
Режим переживает рестарт API (control-том), фактическое состояние модели —
в `/status` REST API.

**Docker-операции** — `POST /control/docker`:

```bash
curl -sS -X POST http://127.0.0.1:8082/control/docker \
  -H 'Content-Type: application/json' -b cookies.txt \
  -d '{"op": "restart", "service": "indexer"}'
```

```json
{"ok": true, "op": "restart", "service": "indexer", "detail": "ok"}
```

Allow-list (`rag/control.py`): операции `start` | `stop` | `restart` | `status`;
сервисы `qdrant` | `indexer` | `api` | `mcp` | `web` (контейнеры `rag-*`).
«Сырой» docker-вызов панель не получает; любая вне allow-list — `400`.

**Состояние управления** — `GET /control/state` (роль `user`):

```json
{
  "paused": false,
  "ack": {"command_id": "cmd-<ID>", "result": "ok", "message": "", "finished_at": "2026-12-10T22:22:00Z"},
  "pending_trigger": null,
  "rerank_requested": null,
  "services": [{"service": "qdrant", "container": "rag-qdrant", "status": "running"}]
}
```

**Аудит** — `GET /control/audit?limit=200` (роль `manage`): append-only
журнал control-команд (поле `limit`, oldest-first):

```json
[
  {"ts": "2026-12-10T22:21:00Z", "component": "web", "operation": "pause",
   "params": {"paused": true}, "initiator": "admin", "command_id": "cmd-<ID>", "result": "ok"}
]
```

## Control plane

Файловый канал команд между панелью и сервисами (`rag/control.py`): индексатор —
poll-цикл без HTTP-эндпоинта, а API не должен открывать привилегированный порт,
поэтому команды передаются как маленькие JSON-файлы на томе `rag-control`
(`RAG_CONTROL_DIR`, по умолчанию `/control`). Один писатель на файл — блокировки
не нужны.

| Файл | Пишет | Читает | Содержание |
|---|---|---|---|
| `pause.json` | web | indexer | Пауза/возобновление: `{"paused", "requested_at", "requested_by", "command_id"}` |
| `trigger.json` | web | indexer | Команда синхронизации: `{"command_id", "scope", "source", "full", ...}` |
| `ack.json` | indexer | web | Результат последней команды: `{"command_id", "result", "message", "finished_at"}` |
| `rerank.json` | web | api | Запрошенный режим реранкера: `{"mode", ...}`; переживает рестарты API |
| `resources.json` | web | web | Сохранённые лимиты CPU/RAM (переживает рестарт панели) |
| `users.json` | web | web | Пользователи панели: `{"version", "users": [...]}` |
| `schedule.json` | web | indexer | Расписание индексации: `{"version", "interval_sec"?, "window"?, "sync_on_start"?, ...}` |
| `sources.json` | web | indexer | Отключённые источники: `{"version", "disabled": [...], ...}` |
| `mcp_tools.json` | web | mcp | Набор MCP tools: `{"version", "tools": [...], ...}` |
| `audit.jsonl` | web | web | Append-only аудит: инициатор, время, команда, параметры, результат |

Идемпотентность: индексатор ack'ует команды по `command_id` — повторный trigger с
уже подтверждённым id не выполняется (двойной клик безопасен). Формат и
подробности управления — в [CONTROL.md](CONTROL.md).

## Ключи и права (API-ключи со скоупами)

Управление именованными API-ключами со скоупами `kb`/`source`/`repo` прямо из
панели. Поставка backend-only: серверные эндпоинты готовы, а графическая часть
раздела (вёрстка) не входит в поставку и остаётся объёмом задачи веб-панели.
Механизм скоупов и принуждение к выдаче описаны в [AGENTS.md](AGENTS.md);
здесь именно управление ключами из панели.

### Эндпоинты

| Метод | Путь | Роль | Назначение |
|---|---|---|---|
| `GET` | `/control/acl/keys` | manage | Список ключей из `acl.json`; значения маскируются |
| `POST` | `/control/acl/keys` | manage | Создать ключ только со скоупами; секрет генерирует панель |
| `PUT` | `/control/acl/keys/{name}` | manage | Сменить скоупы ключа; минимум один скоуп должен остаться |
| `DELETE` | `/control/acl/keys/{name}` | manage | Отозвать ключ (удалить запись) |
| `POST` | `/control/acl/keys/{name}/rotate` | manage | Ротация секрета: имя и скоупы сохраняются, новый секрет — в ответе один раз |

Все пять эндпоинтов требуют роль `manage`. Отдельное право `sensitive` не
открывает доступ к ним, а влияет только на отображение значений ключей (см.
ниже).

### Хранилище и формат

Ключи лежат в `acl.json` на control-томе `rag-control`: в контейнере это
`/control/acl.json`, путь задаётся переменной окружения `RAG_ACL_FILE`. Панель
(web) единственный пишет файл, REST API его только читает (том api
монтируется read-only). Формат version 1:

```json
{
  "version": 1,
  "keys": [
    {"name": "team-a", "key": "<secret>", "kb": ["team-a"], "source": ["git"]},
    {"name": "reader", "key": "<secret>", "source": ["youtrack"]}
  ]
}
```

Запись может содержать и опциональное поле `rights` — список из
`read`/`write`/`confirm`/`revoke`, права на операции памяти агентов
([ADR-0004](adr/0004-agent-memory-lessons.md)); отсутствие поля = все права.
Панель `rights` не отображает и не редактирует: ключи, созданные через
панель, создаются без этого поля (полный доступ), а смена скоупов и ротация
секрета сохраняют `rights` существующей записи как есть (запись копируется
целиком). Управление `rights` — прямая правка `acl.json` (валидация та же:
неизвестное имя права — ошибка конфигурации).

Запись атомарная (`rag/acl.py::save_acl_file`: временный файл и `replace`,
бэкап `.bak`, валидация через `parse_acl_file` до записи). Если `RAG_ACL_FILE`
не задан, управление ключами недоступно: эндпоинты отвечают `503` с понятным
сообщением.

### Секреты и маскирование

Секрет нового ключа генерирует панель (`secrets.token_urlsafe(32)`) и отдаёт
только один раз, в ответе на `POST`; значение секрета от клиента не
принимается. В списках значения маскируются как `first4...last4` (для ключей
короче 8 символов это `****`); полное значение возвращается только пользователю
с правом `sensitive` (так же, как ключи на `/connection`). Секреты не попадают
ни в audit-журнал, ни в журнал событий.

### Аудит control-операций

Каждое изменение ключа пишется в audit-журнал (`rag/control.py::audit`) под
операциями `acl_key_create`, `acl_key_update`, `acl_key_delete`. В `params`
попадают только `name` и списки скоупов, без секретов; неудачная попытка тоже
аудируется (с `result: "error"`).

### Горячая перезагрузка без рестарта

REST API перечитывает `RAG_ACL_FILE` по изменению mtime (TTL 5 секунд,
`rag/api/deps.py::get_acl_store`): правки панели вступают в силу без перезапуска
api. Ошибка чтения или парсинга не роняет api: остаётся предыдущий store, а
событие `acl_reload_error` уходит в журнал.

### Коды ошибок

`400` не задан ни один скоуп (создание) или сняты все скоупы (обновление); `404`
ключ не найден; `409` дубль имени; `503` пустой `RAG_ACL_FILE`.

## Управление конфигурацией из панели

Расписание, источники, набор MCP tools и пользователи панели хранятся не в
`.env`, а в control-файлах на томе `rag-control`: панель — единственный писатель,
потребители (indexer, mcp) перечитывают файлы по stat с TTL 5 секунд. Приоритет
значений — control-файл > переменная окружения > дефолт кода; отсутствие поля в
файле означает откат к env/дефолту. Битый файл не роняет потребителя: остаётся
предыдущее поведение (env/дефолт), а ошибка уходит в лог сервиса
(`users_reload_error` — в audit-журнал панели).

### Расписание индексации

`GET /control/schedule` (чтение) отдаёт фактическую конфигурацию по каждому
полю с источником значения:

```json
{
  "interval_sec": {"value": 900, "source": "control"},
  "window": {"value": "22:00-06:00", "source": "control"},
  "sync_on_start": {"value": true, "source": "env"},
  "updated": {"updated_at": "2026-12-21T10:00:00Z", "updated_by": "admin"}
}
```

`source` — `control` (значение из `schedule.json`), `env` (переменные
`RAG_SYNC_INTERVAL_SEC`/`RAG_POLL_SECONDS`, `RAG_SYNC_WINDOW`,
`RAG_SYNC_ON_START`) или `default` (дефолт кода: 300 / пусто / true).
`PUT /control/schedule` (роль `manage`) принимает частичное обновление заданными
полями: `interval_sec` (целое > 0), `window` (`HH:MM-HH:MM`, валидация той же
арифметикой, что и у индексатора), `sync_on_start` (bool); невалидный формат —
`400`. Явный `null` удаляет поле из файла (откат к env). Индексатор подхватывает
изменения с ближайшей итерацией цикла; операция аудируется как `schedule_update`.

### Источники данных

`GET /control/sources` (чтение) перечисляет все зарегистрированные коннекторы
реестра (`rag/indexer/sources/`) с флагом `enabled` и freshness из секции
`sources` REST API `/status` (последняя попытка/успех, документы, чанки,
ошибки); если API недоступен — `freshness_available: false` и `null`-freshness
(отсутствующее измерение не ноль).

`PUT /control/sources` (роль `manage`) принимает `{"disabled": [имена]}`: имена
сверяются с реестром (неизвестное — `400`); отключённые источники пропускаются
циклом индексации с логом `[sources] disabled: ...`, при этом уже проиндексированные
данные источника сохраняются и переиндексация после включения остаётся
инкрементальной. Команда синхронизации по отключённому источнику ack'уется
ошибкой `source ... disabled by control configuration`, не падая.
Добавление нового ТИПА коннектора — это код (`@register_source`) и деплой;
панель управляет включением/отключением уже зарегистрированных источников.
Операция аудируется как `sources_update`.

### Набор MCP tools

`GET /control/mcp-tools` (чтение) отдаёт фактический набор инструментов и
источник: `control` (файл `mcp_tools.json`), `env` (`RAG_MCP_TOOLS`) или `all`
(все инструменты), плюс полный список известных имён.

`PUT /control/mcp-tools` (роль `manage`) принимает `{"tools": [имена]}` —
непустое подмножество известных имён (иное — `400`) — или `{"all": true}` для
сброса: control-файл удаляется и снова действует env-база. MCP-сервер перечитывает
файл на `tools/list` (TTL 5 секунд) и отклоняет вызов отключённого инструмента
ошибкой `tool disabled by control configuration`; неизвестные имена внутри файла
игнорируются с warning (fail-safe). Операция аудируется как `mcp_tools_update`.

### План моделей эмбеддингов

`GET /control/models` (чтение) отдаёт:

- `models` — заявленный план (список записей `{"name", "model", "dim",
  "default"?, "collection"?}`) и `source`, откуда он: `control`
  (`models.json` на control-томе), `env` (`RAG_EMBED_MODELS`) или `default`
  (одна модель `EMBED_MODEL`/`EMBED_DIM`);
- `known` — каталог известных проекту моделей
  (`rag/model_catalog.py`: minilm/MiniLM-L12 384, mpnet 768,
  e5-large 1024) как quick-pick меню. Это удобство-справка, а не исчерпывающий
  список: можно указать любую fastembed-модель;
- `effective` / `effective_available` — фактический план, который сейчас
  выполняет REST API (секция `embed_models` `/status`: записи с числом точек
  в коллекциях), или `null`/`false`, если API недоступен. Расхождение
  `models` и `effective` означает, что заявленный план ещё не применён.

`PUT /control/models` (роль `manage`) принимает `{"models": [...]}` — план
проверяется ТЕМИ ЖЕ строгими правилами, что и на старте индексатора
(`parse_embed_models`: форма записей, имена/размерности/коллекции, уникальность,
не более одного `default`; ошибка — `400` с сообщением валидатора) — или
`{"all": true}` для сброса: файл удаляется и снова действует env-база. Приоритет
единый: control-файл > `RAG_EMBED_MODELS` > дефолт; битый файл не роняет
потребителя (indexer откатывается на env).

ВАЖНО: индексатор строит провайдеры из плана ОДИН РАЗ при старте, поэтому
применение смены плана требует перезапуска контейнера `indexer` и полной
переиндексации (control-триггер `full: true`; при `RAG_BLUEGREEN=1` пересборка
идёт blue-green-циклом, поиск не останавливается). Операция аудируется как
`models_update`. Подробности формата и правил — в [CONTROL.md](CONTROL.md) и
[INDEXING.md](INDEXING.md) (раздел «Несколько моделей»).

### План провайдеров поиска

`GET /control/retrieval` (чтение) отдаёт:

- `providers` / `defaults` — заявленный план провайдеров поиска (записи
  `{"name", "kind", "enabled"?, "config"}` и default-выборка с лимитами
  маршрутизации) и `source`, откуда он: `control`
  (`retrieval_providers.json` на control-томе), `env`
  (`RAG_RETRIEVAL_PROVIDERS`) или `default` (только встроенный пайплайн);
- `kinds` — каталог зарегистрированных адаптеров (`local`, `http_json`) как
  меню для формы;
- `effective` / `effective_available` — фактический план, которым сейчас
  маршрутизирует REST API (секция `retrieval` `/status`: разрешение плана,
  состояние breaker по провайдерам), или `null`/`false`, если API недоступен.
  Расхождение `providers` и `effective` означает, что заявленный план ещё не
  применён.

`PUT /control/retrieval` (роль `manage`) принимает `{"providers": [...],
"defaults": {...}}` — план проверяется ТЕМИ ЖЕ строгими правилами, что и на
каждом поиске API (`parse_retrieval_plan`: форма записей, имена, ревизия
контракта, веса, default-выборка; ошибка — `400` с сообщением валидатора) —
или `{"all": true}` для сброса: файл удаляется и снова действует env-база.
Приоритет единый: control-файл > `RAG_RETRIEVAL_PROVIDERS` > дефолт; битый
файл откатывается к env-базе. В отличие от плана моделей, смена применяется
БЕЗ рестарта: API перечитывает control-файл через короткий TTL-кэш.
Операция аудируется как `retrieval_update`. Секреты в план никогда не
попадают: токен провайдера указывается именем env-переменной (`token_env`).
Полный контракт — [RETRIEVAL.md](RETRIEVAL.md).

### Резервные копии

Бандлы snapshot/restore (`rag.backup`) хранятся на отдельном томе `rag-backups`:
контейнер api монтирует его на запись и выполняет `python -m rag.backup`,
панель — read-only (чтение манифестов и запуск команд через docker exec).

- `GET /control/backups` — список бандлов из `manifest.json`: `name`,
  `created_at`, `size_bytes`, `collections`, `with_acl`, `has_graph`, `has_state`;
- `POST /control/backups` (`manage`, тело `{"with_acl": bool}` по умолчанию
  `false`) — имя бандла генерирует сервер (UTC-timestamp), argv команды фиксирован
  (`docker exec <api> python -m rag.backup snapshot --out /backups/<name>`);
  ответ — сводка манифеста и имя;
- `POST /control/backups/{name}/restore` (`manage`) — тело обязательно
  `{"confirm": true}` (иначе `400`); имя проверяется по маске `[A-Za-z0-9._-]+`
  (path traversal — `400`), отсутствие манифеста — `404`, сбой docker — `502`.

Рекомендованный порядок восстановления: пауза индексации → restore → снять
паузу и запустить синхронизацию. Значения ключей никогда не печатаются и не
попадают в манифест. Операции аудируются как `backup_create`/`backup_restore`.
Подробности формата бандла — в [BACKUP-RESTORE.md](BACKUP-RESTORE.md).

### Прогресс и наблюдение

`GET /control/progress` (чтение) — аддитивная сводка состояния индексации:
heartbeat (`age_sec`, `alive`, `last_run`), флаг паузы, активная команда
(`trigger.json`, если ещё не ack'нута) и последние десять событий `run_progress`
из журнала индексации. Отдельной очереди задач нет: индексатор — poll-цикл,
«очередь» — это отложенные команды синхронизации в control-томе.

### Обработчики документов

`GET /control/processors` (чтение) — только чтение-срез: зарегистрированные
процессоры провайдеров (`rag/providers/processors.py`) с их расширениями и
доступностью, расширения кастомных обработчиков, список встроенных экстракторов
(`rag/indexer/extractors`) и статус OCR (`RAG_OCR_URL` задан — `configured:
true`). Значения ключей никогда не возвращаются.

## Безопасность

- `x-api-key` REST API живёт только сервер-side: панель читает его из `.env` и
  подставляет в прокси-запросы; в браузер он не уходит, сессионная cookie в API
  не пересылается.
- В `/connection` ключи маскируются: превью и `<KEY>`-плейсхолдеры для всех,
  кроме пользователей с правом `sensitive`; `QDRANT_API_KEY` не раскрывается.
- Журнал событий сам по себе хранит только обрезанные превью запросов; право
  `sensitive` управляет только слоем отображения панели.
- Docker-операции — строго по allow-list; в режиме прокси (RAG-74, флаг)
  сокет демона держит только `rag-proxy` и пропускает лишь этот набор
  операций (fail-closed). Доступ к docker.sock равнозначен root, поэтому
  панель держится вне публичного интернета (loopback/Tailscale или
  реверс-прокси с аутентификацией).
- Вход ограничен троттлингом (10 неудачных попыток за 5 минут на IP); сессии
  подписаны HMAC-SHA256, отзыв — поворотом секрета или удалением пользователя
  из `RAG_WEB_USERS`.
- Политика безопасности проекта — [SECURITY.md](../SECURITY.md).

## Связанные документы

- [API.md](API.md) — REST API, к которому ходит панель.
- [RETRIEVAL.md](RETRIEVAL.md) — провайдеры поиска: план, `/control/retrieval`.
- [CONTROL.md](CONTROL.md) — control plane и управление сервисами.
- [MONITORING.md](MONITORING.md) — журнал событий, метрики, Grafana.
- [RESOURCES.md](RESOURCES.md) — требования и рекомендации по ресурсам.
- [MCP.md](MCP.md), [integrations.md](integrations.md) — подключение клиентов;
  сниппеты отдаёт `GET /connection`.
- [TROUBLESHOOTING.md](TROUBLESHOOTING.md), [FAQ.md](FAQ.md) — диагностика.
- [INSTALLATION.md](INSTALLATION.md), [QUICKSTART.md](QUICKSTART.md) — запуск стека;
  [CONFIGURATION.md](CONFIGURATION.md) — переменные окружения панели.