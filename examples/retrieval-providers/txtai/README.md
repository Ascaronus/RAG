# Пример: сторонний движок txtai как провайдер поиска

Каталог показывает, как подключить настоящий сторонний RAG-движок
[txtai](https://github.com/neuml/txtai) (лицензия Apache-2.0, нативный REST
API) как провайдера поиска через универсальный адаптер `http_json`: отдельный
контейнер с собственным индексом, без копирования нашего индекса — одна
запись в плане провайдеров и одна переменная окружения с токеном.

## Состав

```
examples/retrieval-providers/txtai/
├── config.yml            # конфигурация txtai: индекс эмбеддингов + content storage
├── compose.snippet.yml   # фрагмент docker compose: сервис txtai (профиль "retrieval")
├── seed.py               # засев демо-корпуса (только stdlib, токен из env)
├── config.example.json   # план провайдеров поиска (RAG_RETRIEVAL_PROVIDERS)
└── README.md
```

## Как это работает

Адаптер `http_json` маппит единый запрос `POST /search` на эндпоинт движка и
ответ движка — на единую схему хита. Для txtai маппинг тривиальный:

| Единый запрос | txtai |
|---|---|
| `GET {base_url}/search?query=...&limit=N` | `GET /search?query=...&limit=N` |
| ответ — список | ответ целиком является списком (`results_path: ""`) |
| поля `id` / `text` / `score` | поля `id` / `text` / `score` |
| `Authorization: Bearer <token>` | сверка SHA-256-дайджеста с `TOKEN` на сервере |

**Важно про `content: true`.** Без content storage txtai возвращает из
`/search` только `id`/`score` — и адаптер отбросит такие хиты: правило
доказательства требует, чтобы хит нёс текстовый фрагмент. В `config.yml`
включён `embeddings.content: true` (sqlite-хранилище содержимого) — каждый
результат приходит словарём с `id`, `text` и `score`. Это обязательное
свойство конфигурации, а не оптимизация.

**Важно про `TOKEN`.** Сервер txtai ждёт в переменной окружения `TOKEN`
SHA-256-дайджест (hex) от токена, а клиенты шлют открытый токен в
заголовке `Authorization: Bearer <token>`; сервер хеширует полученное
значение и сравнивает дайджесты. Открытый токен на сервере не хранится.

## Быстрый старт

### 1. Подготовьте токен

Выберите демо-токен (в примере — заведомо фейковое значение) и получите его
SHA-256-дайджест:

```bash
export TXTAI_RETRIEVAL_TOKEN=txtai-demo-token-do-not-use
python -c "import hashlib, os; print(hashlib.sha256(os.environ['TXTAI_RETRIEVAL_TOKEN'].encode()).hexdigest())"
```

Добавьте в `.env` две строки (первая — для контейнера txtai, вторая — для
контейнера API, который читает токен по имени из `token_env` плана):

```
TXTAI_TOKEN_SHA256=<дайджест из вывода выше>
TXTAI_RETRIEVAL_TOKEN=txtai-demo-token-do-not-use
```

### 2. Поднимите txtai

Сервис opt-in: поднимается профилем `retrieval` (как sidecar `ocr`), порты не
публикуются — только внутренняя сеть compose. Фрагмент можно применить
файлом переопределений или скопировать сервис в корневой `docker-compose.yml`:

```bash
docker compose -f docker-compose.yml \
  -f examples/retrieval-providers/txtai/compose.snippet.yml \
  --profile retrieval up -d txtai
```

Первый запуск скачивает модель эмбеддингов (несколько сотен МБ) в том
`rag-txtai-models` — healthcheck станет зелёным только после инициализации
(uvicorn открывает порт после загрузки модели). Повторные запуски используют
кэш модели и том индекса `rag-txtai-data`.

### 3. Засейте корпус

Корпус — шесть коротких заметок (встроенных в `seed.py`, на английском и
русском). Скрипт отправляет их через `POST /add`, строит индекс `GET /index`
(перестроение — повторный запуск идемпотентен) и сверяет `GET /count`.
Токен скрипт читает из `TXTAI_RETRIEVAL_TOKEN` (если shell новый —
экспортируйте его заново, шаг 1):

```bash
docker compose -f docker-compose.yml \
  -f examples/retrieval-providers/txtai/compose.snippet.yml \
  --profile retrieval exec -T -e TXTAI_RETRIEVAL_TOKEN txtai \
  python - < examples/retrieval-providers/txtai/seed.py
```

Ожидаемо: `seeded 6 documents; index count: 6`.

### 4. Включите провайдера в плане

План — `config.example.json`: встроенный `local` плюс `txtai` через адаптер
`http_json`. Передайте его API инлайн-строкой в `RAG_RETRIEVAL_PROVIDERS`
(добавьте в `.env` одной строкой, либо декларируйте через панель —
control-файл `retrieval_providers.json` имеет приоритет над env):

```
RAG_RETRIEVAL_PROVIDERS={"version":1,"defaults":{"providers":["local","txtai"]},"providers":[{"name":"local","kind":"local"},{"name":"txtai","kind":"http_json","enabled":true,"config":{"base_url":"http://rag-txtai:8000","search_path":"/search","method":"GET","query_param":"query","limit_param":"limit","results_path":"","fields":{"id":"id","text":"text","score":"score","url":""},"auth":{"type":"bearer","token_env":"TXTAI_RETRIEVAL_TOKEN"},"policy":{"allow_http":true,"allowed_hosts":["rag-txtai"],"max_attempts":2}}}]}
```

Пересоздайте API, чтобы он увидел переменные: `docker compose up -d api`
(с теми же `-f`-флагами, если они использовались).

### 5. Проверьте

Реестр провайдеров (зонд доступности — `?check=1`):

```bash
curl -sS -H "x-api-key: <API_KEY>" \
  "http://127.0.0.1:8080/retrieval/providers?check=1"
```

Живой поиск через оба провайдера:

```bash
curl -sS -X POST http://127.0.0.1:8080/search \
  -H "x-api-key: <API_KEY>" -H 'Content-Type: application/json' \
  -d '{"query": "как устроен реранкинг", "providers": ["local", "txtai"], "top_k": 5}'
```

Ожидаемо: в ответе секция `providers` (маршрутизация), у хитов — поля
`provider` и `sources`; txtai-хиты несут фрагменты засеянного корпуса
(запрос намеренно на русском — модель мультиязычная). Полный контракт
ответа — в [docs/RETRIEVAL.md](../../../docs/RETRIEVAL.md).

## Замечания по конфигурации

- **`content: true` обязателен.** Без него `/search` txtai возвращает только
  id/score, и каждый хит отбрасывается правилом «хит обязан нести текстовый
  фрагмент» (ответ без фрагментов — не доказательство).
- **Токен — только через имя переменной.** План содержит `token_env`,
  никогда значение; значение читается в окружении API и живёт лишь в списке
  секретов HTTP-клиента (сообщения об ошибках очищаются). В контейнере txtai
  лежит только SHA-256-дайджест.
- **`allow_http` и `allowed_hosts`.** Разрешения plain-HTTP и явный
  allow-list внутренних адресов нужны для обращения к движку внутри сети
  compose; metadata-адреса блокируются всегда, DNS пиннится, редиректы
  ограничены политикой. Для внешнего движка за пределами доверенной сети
  используйте HTTPS и уберите `allow_http`.
- **Здоровье провайдера.** Без `health_path` провайдер считается здоровым
  без зонда. Для настоящего зонда добавьте в `config` провайдера
  `"health_path": "/count"` — адаптер шлёт зонд с тем же bearer-заголовком,
  и txtai ответит 200.
- **Кэш модели.** Модель скачивается при первом старте в `HF_HOME`
  (`/models` в фрагменте, том `rag-txtai-models`). В документации txtai
  старых версий встречается `TRANSFORMERS_CACHE` — в стеке txtai 9.x
  (transformers 5.x) это легаси-имя, работает `HF_HOME`.
- **Ресурсы.** Сервис добавляет к суммарному бюджету проекта ~1 CPU и
  ~2 GiB RAM, пока профиль `retrieval` включён; лимиты — в фрагменте.
- **Засев: `/index` против `/upsert`.** `seed.py` использует `GET /index` —
  индекс перестраивается из засланной партии (идемпотентно). Для дополнения
  существующего индекса без перестроения используйте `GET /upsert`.
- **Смена плана без рестарта.** План читается на каждый поиск через
  короткий TTL-кэш; control-файл панели приоритетнее env, битый файл
  откатывается к env-базе.

## Безопасность

- Токены в примере — заведомо фейковые демо-значения
  (`txtai-demo-token-do-not-use`); их можно безопасно держать в публичном
  репозитории. Для реального развёртывания используйте длинный случайный токен.
- У сервиса нет опубликованных портов: доступ только из внутренней сети
  compose; отладка с хоста — через `docker compose exec` или временный
  проброс порта.
- **ACL-гейт.** Внешний провайдер без `enforces_acl` не опрашивается для
  scoped-принципалов и при tenant-изоляции (исключение происходит до
  исходящего вызова). Демо-сценарий с обычным API-ключом это ограничение не
  затрагивает; для мультитентантного развёртывания движок должен сам
  применять область доступа или провайдер надо исключить из плана.
- Полная схема адаптера и правила маршрутизации —
  [docs/RETRIEVAL.md](../../../docs/RETRIEVAL.md), переменные окружения —
  [docs/CONFIGURATION.md](../../../docs/CONFIGURATION.md).
