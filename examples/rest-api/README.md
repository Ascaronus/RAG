# Примеры универсального REST-коннектора (источник `rest-api`)

Каталог показывает, как подключать произвольные REST API как источники данных
без написания Python-кода под каждого поставщика: декларативная JSON-конфигурация,
mock-сервер для локальной проверки и рабочий пример конфигурации.

## Состав

```
examples/rest-api/
├── mock_server.py        # mock REST API (только stdlib): 4 эндпоинта,
│                         # все способы пагинации и два способа авторизации
├── config.example.json   # готовая конфигурация: mock-источник (4 эндпоинта)
│                         # + выключенный шаблон публичного API
└── README.md
```

Mock-сервер поднимает четыре эндпоинта с детерминированными данными (25 записей
на family) и покрывает весь контракт коннектора:

| Эндпоинт | Авторизация | Пагинация | Особенности |
|---|---|---|---|
| `GET /api/items` | Bearer token | page (`page`/`limit`) | вложенные записи в `{"items": [...]}` |
| `POST /api/search` | API key (заголовок `X-API-Key` или query `api_key`) | offset (`offset`/`limit`) | фиксированное JSON-тело обязательно |
| `GET /api/events` | без | cursor (`cursor` → `nextCursor`) | ETag / `If-None-Match` → 304 |
| `GET /api/pages` | без | next-link (поле `next_link` и заголовок `Link`) | относительные ссылки |

Токены в mock-сервере — заведомо фейковые демо-значения (`mock-bearer-token-do-not-use`,
`mock-api-key-do-not-use`); их можно безопасно держать в публичном репозитории.

## Быстрый старт (локальная проверка без Qdrant)

1. Запустите mock-сервер:

   ```bash
   python examples/rest-api/mock_server.py --port 8099
   ```

2. Укажите коннектору демо-секреты (значения — из вывода mock-сервера) и путь
   к конфигурации:

   ```bash
   export MOCK_API_BEARER_TOKEN=mock-bearer-token-do-not-use
   export MOCK_API_KEY_VALUE=mock-api-key-do-not-use
   export RAG_REST_SOURCES=$PWD/examples/rest-api/config.example.json
   ```

3. Выполните безопасный тест подключения (ограниченная выборка, отчёт
   маскирует секреты; запускать там, где лежит файл конфигурации):

   ```bash
   python -m rag.indexer.sources.rest_api --config examples/rest-api/config.example.json
   # один экземпляр, несколько записей в отчёте:
   python -m rag.indexer.sources.rest_api --config examples/rest-api/config.example.json \
       --instance mock-local --sample 3
   ```

   Ожидаемо: все четыре эндпоинта отчитаются успешно, exit-код 0.

## Полная индексация (docker compose)

1. Смонтируйте каталог примеров в контейнер индексатора (или положите свой
   конфиг в том `rag-repos`-томе, который уже смонтирован как `/repos`):

   ```yaml
   # docker-compose.yml, сервис indexer, раздел volumes:
   #   - ./examples/rest-api:/rest-api-example:ro
   ```

2. В `.env` укажите:

   ```
   RAG_REST_SOURCES=/rest-api-example/config.example.json
   MOCK_API_BEARER_TOKEN=mock-bearer-token-do-not-use
   MOCK_API_KEY_VALUE=mock-api-key-do-not-use
   ```

3. Пересоздайте индексатор: `docker compose up -d indexer`.

Mock-сервер должен быть доступен из контейнера индексатора: на хосте —
`127.0.0.1:8099` при `network_mode: host` (Linux) или `host.docker.internal`
(Docker Desktop, при необходимости добавьте
`extra_hosts: ["host.docker.internal:host-gateway"]` и поправьте `base_url`);
в изолированной demo-сети — запустите mock-сервер контейнером
`python:3.12-slim` с `python /demo/mock_server.py --host 0.0.0.0` и укажите
его имя/адрес в `base_url` и `allowed_hosts`.

После цикла индексации документы видны в секции `sources` ответа `POST /status`
(ключ источника — `rest-api:mock-local`) и находятся фильтром
`{"filters": {"source": "rest-api"}}` в `POST /search` (в MCP — параметр
`source="rest-api"` у `search_code`/`search`).

## Замечания по конфигурации

- **Политики — на подключение.** Блок `policy` в `defaults` задаёт правила
  исходящих запросов по умолчанию, а `policy` внутри экземпляра переопределяет
  их только для этого экземпляра (частичное слияние). Пример с `allow_http: true`
  и `allowed_hosts: ["127.0.0.1"]` нужен исключительно для локального mock —
  в production используйте HTTPS (по умолчанию) и явный allowlist внутренних
  адресов; metadata-адреса заблокированы всегда.
- **Секреты — только через имена переменных окружения.** Конфигурация содержит
  только имена (`token_env`, `key_env`, `user_env`, `pass_env`); значения
  читаются из окружения индексатора (работает и Docker-secrets:
  `MOCK_API_BEARER_TOKEN_FILE=/run/secrets/...`). Значения никогда не попадают
  в логи, ошибки, метаданные документов и ответы поиска.
- **Расписание.** `interval_sec` у экземпляра — отдельный интервал синхронизации
  (0 — каждый цикл индексатора); экземпляры индексируются независимо, у каждого
  свой ключ состояния `rest-api:<id>`, свой статус в `/status` и свои области
  доступа через `RAG_KB_MAP` (пара `("rest-api", "<id>")` → knowledge base).
- **Безопасный тест подключения** (`python -m rag.indexer.sources.rest_api`)
  использует тот же клиент, что и синхронизация: SSRF-проверки, таймауты и
  лимиты применяются; отчёт берёт только первую страницу и не более `--sample`
  записей на эндпоинт. Запускать на сервере, где лежит конфигурация (доступ
  к файлу конфигурации = доступ администратора).
- **Шаблон публичного API.** Экземпляр `public-api-demo` выключен
  (`enabled: false`): скопируйте его, замените `base_url`, пути, карту полей
  и имена переменных окружения на параметры нужного API — и включите.
  Полный справочник настроек — в [docs/CONFIGURATION.md](../../docs/CONFIGURATION.md),
  контракт коннектора — в [docs/CONNECTORS.md](../../docs/CONNECTORS.md).
