[← Документация](README.md)

# MCP: протокол, инструменты, подключение клиентов

RAG предоставляет ИИ-клиентам (агентам) по протоколу
[MCP](https://modelcontextprotocol.io) (Model Context Protocol) 11 read-only
инструментов, два ресурса (`rag://status`, `rag://sources`) и два промпта.
Сервер — тонкий прокси к REST API (`rag/mcp/server.py`): он не хранит данных
и не генерирует ответы, а пересылает запросы к `/search` и `/status`.

Режим **retrieval-only**: в ответе — только релевантные фрагменты с
атрибуцией источника, без генерации. Что генерировать по найденному — решает
модель клиента.

Инструкция по работе с MCP для агентов (порядок действий, ловушки фильтров) —
в [AGENTS.md](AGENTS.md). Здесь — протокол, сигнатуры инструментов и
подключение клиентов.

## Транспорт

Сервер поддерживает два транспорта (`rag/mcp/server.py`, переменная
`MCP_TRANSPORT`):

| Транспорт | Значение | Как работает |
|---|---|---|
| **streamable-http** (default) | `MCP_TRANSPORT=streamable-http` | Сервер слушает HTTP-эндпоинт `/mcp` на порту `MCP_PORT` (default `8081`). Клиент подключается по URL. |
| **stdio** | `MCP_TRANSPORT=stdio` | Клиент сам спавнит процесс (`python -m rag.mcp`) и общается через stdin/stdout. Ничего наружу не публикуется; API доступен процессу по сети через `RAG_API_URL`. |

Запуск в docker-compose: сервис `mcp` ([`../docker-compose.yml`](../docker-compose.yml))
публикует порт как `${RAG_BIND_IP:-127.0.0.1}:8081:8081` — по умолчанию только
loopback хоста.

Для stdio вне docker-сети важно: `RAG_API_URL` по умолчанию — `http://api:8080`
(DNS-имя внутри compose-сети `tamir-rag-net`). Локальному процессу нужно явно
указать адрес API, до которого он достает, например `http://127.0.0.1:8080`.

## Аутентификация

MCP-сервер передаёт в REST API **ключ самого клиента**,
а не первый env-ключ. Сервер ключ не валидирует — это делает API: ключ
резолвится в principal, и его скоупы (`kb`/`source`/`repo`, фаза 1, см.
[CONFIGURATION.md](CONFIGURATION.md)) принуждаются тем же механизмом. Поэтому
скоупованный ключ работает по MCP ровно так же, как по REST.

Как клиент предъявляет ключ:

- **streamable-http** — заголовок `Authorization: Bearer <key>` (или
  `X-API-Key: <key>`) на запросах сессии. Идентичность привязывается при
  подключении (`initialize`): сервер запоминает ключ сессии, и все вызовы
  инструментов в ней идут под ним.
- **stdio** — переменная `RAG_MCP_API_KEY` в окружении клиента (процесс
  принадлежит клиенту, ключ читается из его окружения и не покидает его
  машину).

Если клиент не прислал ключ:

- `RAG_MCP_REQUIRE_KEY` пусто (дефолт) — запрос обслуживается сервисным ключом
  (первым env-ключом `RAG_API_KEYS`) и помечается в журнале каналом `mcp-anon`;
- `RAG_MCP_REQUIRE_KEY=on` — запрос без ключа отклоняется с HTTP 401, а stdio
  без `RAG_MCP_API_KEY` не стартует (fail-fast).

Сервер помечает запросы заголовком `X-RAG-Channel`: `mcp` — пришёл ключ
клиента, `mcp-anon` — обслужено сервисным ключом. Источник виден в журнале
событий API (`mcp | mcp-anon | web | api`).

Переменные (блок «MCP» в [`.env.example`](../.env.example)):

| Переменная | Значение по умолчанию (код) | Назначение |
|---|---|---|
| `MCP_TRANSPORT` | `streamable-http` | Транспорт сервера |
| `MCP_PORT` | `8081` | Порт streamable-http |
| `RAG_API_URL` | `http://api:8080` | Адрес REST API (внутри compose-сети) |
| `RAG_API_TIMEOUT` | `60` (код; в `.env.example` — `20`) | Таймаут запросов к API, секунды |
| `RAG_API_KEYS` | — | Список ключей API; первый — сервисный ключ-фолбэк для клиентов без ключа |
| `RAG_MCP_REQUIRE_KEY` | пусто (выкл.) | `on` — отклонять MCP-запросы без ключа клиента (401); stdio без `RAG_MCP_API_KEY` не стартует |
| `RAG_MCP_API_KEY` | пусто | Ключ клиента для stdio; в окружении streamable-http-сервиса — ключ-фолбэк для сессий, чей клиент ключ не прислал |
| `RAG_MCP_TOOLS` | пусто (все tools) | Набор инструментов: пусто/`all` — все 11; список имён через запятую — только они; неизвестное имя — сервер отказывается стартовать. Ресурсы и промпты не фильтруются |

## Инструменты

Сервер экспонирует 11 read-only инструментов; состав подключаемого набора
настраивается переменной `RAG_MCP_TOOLS` (см. ниже). Точные сигнатуры — из
`rag/mcp/server.py`.

| Инструмент | Назначение |
|---|---|
| `search_code` | поиск по проиндексированным источникам с фильтрами `repo`/`source`/`kb` |
| `search` | универсальный поиск: полный набор фильтров API (`source`, `kind`, `repo`, `kb`, `path_prefix`, `history`) |
| `search_issues` | карточки задач и дефектов: пресет `kind="issue"` |
| `search_test_cases` | карточки тест-кейсов: пресет `kind="testcase"` |
| `search_documents` | документы и страницы: пресет `kind=["document", "page"]` |
| `search_logs` | журналы: пресет `source="logs"` |
| `list_repos` | что проиндексировано: коллекция, число чанков по источникам и репозиториям |
| `list_sources` | источники: число чанков по source и свежесть по каждому источнику |
| `list_knowledge_bases` | базы знаний (facets `kb`): имена и число чанков |
| `get_index_status` | состояние индекса: коллекция, размер, модель, история, lexical-канал |
| `get_source_status` | свежесть индексатора по источникам (фильтр подстрокой) |

### `search_code`

```python
search_code(query: str, repo: str = "", source: str = "", kb: str = "",
            limit: int = 3, max_tokens: int = 2048, hybrid: bool = False,
            model: str = "", models: str = "") -> str
```

Поиск по проиндексированным источникам. Параметры:

- `query` — запрос естественным языком;
- `repo` — точное имя репозитория из `list_repos` (для трекеров — их хост);
- `source` — `git | gitlab | github | youtrack | jira | kiwi | confluence | logs | local | notion | s3 | slack | gdrive | web`
  (в индексе также присутствует `youtrack-att` — вложения задач YouTrack);
- `kb` — имя базы знаний (настраивается `RAG_KB_MAP` на сервере); пустая
  строка — поиск по всем базам знаний;
- `limit` — сколько документов вернуть (Top-K, default `3`); сервер зажимает
  значение в диапазон 1–20 (`top_k = max(1, min(limit, 20))`);
- `max_tokens` — бюджет контекста;
- `hybrid` — `true` добавляет лексический канал (BM25) поверх векторного;
- `model` — имя запланированной модели эмбеддингов (`list_repos` показывает
  план): маршрутизирует поиск в коллекцию этой модели;
- `models` — список запланированных имён моделей через запятую: запрос
  расходится по всем, фрагменты сливаются.

Фильтры `repo`, `source`, `kb` сервер сам складывает во вложенный объект
`filters` запроса к API (фильтры верхнего уровня pydantic молча отбрасывает —
подробно о ловушках в [AGENTS.md](AGENTS.md)).

Возвращаемые данные — текстовая строка с фрагментами, разделёнными пустыми
строками. Каждый фрагмент:

1. заголовок `### <repo>  <путь|id>` со списком метаданных: `source`, `kind`,
   `chunk N`, `score=X.XXX`, `tokens=N`;
2. заголовок документа (если есть);
3. ссылка `url` либо `commit <sha>`;
4. текст фрагмента;
5. пометка `[fragment truncated by token budget]`, если фрагмент обрезан.

В конце — строка `[context: <tokens> tokens of budget <budget>; hybrid=<bool>]`.
Если ничего не найдено, возвращается текст вида
`Nothing found. Sources scanned: dense=N, lexical=N. Refine the query or remove the filter.`
Ошибки API поднимаются как исключения с HTTP-кодом и деталями — тихий пустой
ответ не возвращается намеренно.

### `search` — универсальный

```python
search(query: str, source: str = "", kind: str = "", repo: str = "",
       kb: str = "", path_prefix: str = "", history: str = "",
       limit: int = 3, max_tokens: int = 2048, hybrid: bool = False,
       model: str = "", models: str = "") -> str
```

Тот же поиск, что и `search_code`, но с полным набором фильтров API:

- `kind` — тип карточки (`issue`, `testcase`, `pull_request`, `function`,
  `document`, `page`, `message`, …);
- `path_prefix` — сопоставление по подстроке поля `path` (`match(text)`, не
  строгий префикс: `tests/e2e` найдёт и `src/tests/e2e/...`);
- `history` — `""` (дефолт — API-значение `current`, только актуальное
  состояние), `"history"` (только точки истории), `"all"` (и те, и другие);
  любые другие значения считаются неустановленными и ключ не отправляется;
- `model` / `models` — выбор модели эмбеддингов, семантика как у `search_code`.

Во вложенный `filters` попадают только непустые (после strip) значения;
форма ответа идентична `search_code`.

### Пресеты поиска

Специализированные инструменты с зашитым фильтром — агенту не нужно вручную
собирать `filters`:

```python
search_issues(query: str, source: str = "", limit: int = 3,
              max_tokens: int = 2048, hybrid: bool = False) -> str
search_test_cases(query: str, source: str = "", limit: int = 3,
                  max_tokens: int = 2048, hybrid: bool = False) -> str
search_documents(query: str, source: str = "", limit: int = 3,
                 max_tokens: int = 2048, hybrid: bool = False) -> str
search_logs(query: str, limit: int = 3, max_tokens: int = 2048,
            hybrid: bool = False) -> str
```

| Инструмент | Зашитый фильтр (всегда) | Дополнительно |
|---|---|---|
| `search_issues` | `kind="issue"` | `source` (добавляется, если непустой), `limit`, `max_tokens`, `hybrid` |
| `search_test_cases` | `kind="testcase"` | то же |
| `search_documents` | `kind=["document", "page"]` | то же |
| `search_logs` | `source="logs"` | `limit`, `max_tokens`, `hybrid` (параметра `source` нет) |

Форма ответа — как у `search_code`.

### Инструменты состояния

#### `list_repos`

```python
list_repos() -> str
```

Что проиндексировано (запрашивает `POST /status` API). Возвращает строки:

- `Collection: <имя>, chunks: <N>` — коллекция и общее число чанков;
- `Model: <модель> (<N>d), context budget: <N> tokens`;
- при плане из более чем одной модели — блок `Embed models:` со строками
  `<имя> -> <коллекция>` и пометкой `(default)`;
- `By sources: git=N, youtrack=N, ...` — счётчики по источникам;
- по одной строке на репозиторий/slug: `<имя>: <N> chunks` (по убыванию).

Если индекс пуст — строка `Index empty.`

#### `list_sources`

```python
list_sources() -> str
```

Источники и их свежесть (секции `by_source` и `sources` ответа `/status`):

- `By sources: git=N, youtrack=N, ...` — число чанков на источник;
- `Freshness:` — по одной строке на источник (ключ — git-slug или
  `name:slug`): результат последней попытки (`ok`/`partial`/`error`), время
  последней попытки и последнего полного успеха, число документов и чанков,
  число ошибок; при наличии — текст последней ошибки. Пропущенные значения
  печатаются как `?`: отсутствие измерения — не ноль;
- если секция `null` или отсутствует — честное сообщение
  (`By sources: unavailable (facet failed).` /
  `Freshness: unavailable (indexer state not readable).`).

#### `list_knowledge_bases`

```python
list_knowledge_bases() -> str
```

Базы знаний (facets `kb` ответа `/status`): строка `Knowledge bases: <N>` и
по одной строке на базу — `<имя>: <N> chunks` (по убыванию числа чанков).
Сбой facets (`by_kb` равен `null` или отсутствует) —
`Knowledge bases: unavailable (facet failed).`; пустой набор —
`No knowledge bases indexed (RAG_KB_MAP is not configured).`

#### `get_index_status`

```python
get_index_status() -> str
```

Полное состояние индекса (текстовые строки): коллекция; число точек; флаг
готовности коллекции (`Indexed`); модель эмбеддингов с размерностью и флагом
загрузки (`Embed model: <имя> (<N>d, loaded=<bool>)`); бюджет контекста;
история (`History: enabled=<bool>, points=<N>`); сводка плана эмбеддингов
(`Embed models: default=<имя>, entries=<N>[, collections: ...]`);
lexical-канал (`Lexical: enabled=<bool>, points=<N>`).

#### `get_source_status`

```python
get_source_status(source: str = "") -> str
```

Записи свежести секции `/status.sources` в том же формате, что и блок
`Freshness:` у `list_sources`. Непустой `source` оставляет только ключи,
содержащие эту подстроку (регистронезависимо); при отсутствии совпадений
возвращается сообщение со списком доступных ключей. `sources` равен `null` —
`Source status: unavailable (indexer state not readable).`

## Настройка набора инструментов: RAG_MCP_TOOLS

Переменная `RAG_MCP_TOOLS` выбирает, какие инструменты регистрирует сервер.
Значение читается один раз при старте процесса (импорт модуля
`rag/mcp/server.py`), поэтому любое изменение требует перезапуска:

- пусто, пробелы или `all` — регистрируются все 11 инструментов (дефолт);
- список имён через запятую — регистрируются только они
  (`tools/list` отражает набор): элементы обрезаются от пробелов, пустые
  отбрасываются, дубликаты схлопываются с сохранением первого вхождения;
- неизвестное имя — **отказ старта** (fail-fast): процесс завершается с
  сообщением, в котором перечислены неизвестные имена и полный список
  допустимых. Для stdio это намеренно роняет запуск клиента — опечатка в
  конфигурации не должна тихо давать урезанный набор;
- ресурсы и промпты регистрируются **всегда**, `RAG_MCP_TOOLS` на них не
  влияет.

Пример: `RAG_MCP_TOOLS=search_code, search_issues` — сервер отдаёт только
эти два инструмента.

## Ресурсы

Два статических ресурса — состояние индекса без вызова инструмента
(клиент читает их как обычный ресурс MCP):

| URI | Имя | Содержимое |
|---|---|---|
| `rag://status` | Index status | текстовый рендер состояния индекса (тот же, что `get_index_status`) |
| `rag://sources` | Indexed sources | рендер источников и свежести (тот же, что `list_sources`) |

Поведение при ошибке API: исключение **пропагируется** — клиент получает
ошибку чтения ресурса (MCP error с текстом `Error reading resource <uri>: ...`
и сообщением API), а не пустой успех. Это согласуется с философией
инструментов: тихий пустой ответ хуже ошибки.

## Промпты

Два готовых сценария работы агента с индексом (`prompts/get`):

| Промпт | Параметры | Ведёт агента по шагам |
|---|---|---|
| `investigate_issue` | `issue_ref` — ссылка/идентификатор задачи | начать с `search_issues(query=<issue_ref>)`, идти по URL выдачи, для связанного кода — `search` с фильтрами, `hybrid=True` для точных идентификаторов |
| `explore_repo` | `repo` — имя репозитория | `list_repos` для обзора, `search` с `repo=<repo>`, `hybrid=True` для точных терминов |

Каждый промпт возвращает короткую текстовую инструкцию (≤ 10 строк) с
упоминанием инструментов по именам.

## Отложенные возможности

Два инструмента намеренно не реализованы в этой версии — им требуется новая
REST-поверхность, которой пока нет:

- `get_document` — гарантированное извлечение полного документа по id/пути
  (нужен endpoint, который отдаёт документ целиком, а не чанк; сейчас API
  возвращает только фрагменты в бюджете токенов);
- `get_related` — связанные документы (механизм графа связей
  (`graph.json`) внутренний: строится индексатором только для git-репозиториев
  и не выставляется наружу как API-поверхность).

До появления этих endpoint'ов агенты пользуются `search` с `path_prefix` и
`repo`-фильтром: полный файл читается в репозитории по `url`/`repo`+`path`
из выдачи.

## Аннотации инструментов

Все 11 инструментов объявляют четыре стандартные аннотации MCP (Model
Context Protocol); клиент получает их в ответе `tools/list`:

| Аннотация | Значение | Что означает для клиента |
|---|---|---|
| `readOnlyHint` | `true` | Инструмент только читает индекс, ничего не изменяет и не удаляет; безопасен для вызова без подтверждения |
| `destructiveHint` | `false` | Побочных эффектов нет |
| `idempotentHint` | `true` | Повторные вызовы не дают новых эффектов; ретраи безопасны |
| `openWorldHint` | `false` | Домен взаимодействия закрыт: только внутренний индекс RAG, внешние сервисы не затрагиваются |

Зачем это клиенту: аннотации позволяют автоматически решать, можно ли вызывать
инструмент без подтверждения пользователя (read-only инструменты безопасны для
автозапуска), планировать ретраи (идемпотентность) и понимать границы
взаимодействия (закрытый домен — только внутренний индекс).

Значения соответствуют фактическому поведению обработчиков (`rag/mcp/server.py`):
инструменты — тонкий прокси к REST API (`/search`, `/status`), которые являются
операциями чтения: только чтение, без side-эффектов, без обращения к внешним
сущностям. Состояние индекса меняет только индексатор, а не инструменты.

Аннотации объявлены штатным механизмом SDK (`ToolAnnotations`) и не влияют на
сигнатуры инструментов и форматы ответов.

## Подключение клиентов

Адрес MCP-эндпоинта (streamable-http): `http://127.0.0.1:8081/mcp`
(или адрес из `RAG_BIND_IP`/`RAG_PUBLIC_URL`, если порт опубликован не на
loopback). При `RAG_MCP_REQUIRE_KEY=on` клиент предъявляет свой ключ
(см. «Аутентификация» выше); при выключенном флаге аутентификация клиенту
не нужна.

### Универсальный MCP-клиент (Claude, Cursor и другие)

Формат `mcpServers` с transport `streamable-http` — тот же, который панель
отдаёт в сниппете `mcp_generic` (см. `rag/web/clients.py`). Файл конфигурации
зависит от клиента: Claude Desktop — `claude_desktop_config.json`, Cursor —
`.cursor/mcp.json`:

```json
{
  "mcpServers": {
    "rag": {
      "type": "streamable-http",
      "url": "http://127.0.0.1:8081/mcp"
    }
  }
}
```

### OpenCode

Сниппет `opencode` из панели (`rag/web/clients.py`):

```json
{
  "mcp": {
    "rag": {
      "type": "remote",
      "url": "http://127.0.0.1:8081/mcp",
      "enabled": true
    }
  }
}
```

### stdio (клиент спавнит процесс)

Для клиентов без поддержки streamable-http либо когда порт публиковать не
хочется. Процесс запускается из корня репозитория (чтобы пакет `rag`
импортировался), `RAG_API_URL` указывает на достижимый REST API, а ключ
клиента передаётся через `RAG_MCP_API_KEY`:

```json
{
  "mcpServers": {
    "rag": {
      "command": "python",
      "args": ["-m", "rag.mcp"],
      "env": {
        "MCP_TRANSPORT": "stdio",
        "RAG_API_URL": "http://127.0.0.1:8080",
        "RAG_MCP_API_KEY": "<KEY>"
      }
    }
  }
}
```

`<KEY>` — ключ RAG API клиента (плейсхолдер, не реальный ключ): это может быть
скоупованный ключ из ACL-файла (`RAG_ACL_FILE`) или ключ из
`RAG_API_KEYS` вашего `.env` (legacy, полный доступ). При
`RAG_MCP_REQUIRE_KEY=on` переменная `RAG_MCP_API_KEY` обязательна — иначе
сервер не стартует. Альтернатива — запустить тот же сервер из контейнерного
образа сервиса `mcp` (`docker run -i --rm --env-file .env -e MCP_TRANSPORT=stdio ...`);
контейнер в этом случае сам ходит в API по сети, ничего не публикуя.

### Готовые сниппеты из панели

Панель (`rag-web`, порт 8082) отдаёт готовые конфиг-сниппеты для opencode,
универсального MCP-клиента и curl на `GET /connection` — см.
[WEB-PANEL.md](WEB-PANEL.md). Полные значения ключей панель показывает только
пользователям с правом `sensitive`, остальным — маскированное превью и
плейсхолдер `<KEY>`.

## Адреса и диагностика

- MCP-эндпоинт: `http://127.0.0.1:8081/mcp` (POST-only).
- `GET /mcp` отвечает **406 — это норма**: у streamable HTTP нет
  GET-эндпоинта. Проверка живости MCP-слоя — `GET /health` у REST API
  (порт 8080). Подробности — в [FAQ.md](FAQ.md) и
  [TROUBLESHOOTING.md](TROUBLESHOOTING.md).
- Если MCP-сервер не может достучаться до API, инструмент вернёт ошибку с
  текстом `API <url> unavailable` и подсказкой проверить `RAG_API_URL`.

## SDK

Для сценариев без MCP — минимальные HTTP-клиенты REST API
([`../sdk/`](../sdk/)):

Python (`sdk/python`, одна зависимость отсутствует — только stdlib):

```python
from rag_client import RagClient

client = RagClient("http://127.0.0.1:8080", api_key="<KEY>")
resp = client.search("как устроен индексатор?", top_k=5)
for hit in resp["results"]:
    print(hit["rank"], hit["repo"], hit["path"], hit["score"])
```

TypeScript (`sdk/typescript`, ноль зависимостей, нативный `fetch`):

```ts
import { RagClient } from "@rag/client";

const client = new RagClient("http://127.0.0.1:8080", "<KEY>");
const resp = await client.search("как устроен индексатор?", { topK: 5 });
```

Оба SDK — это REST API (порт 8080), а не MCP. Схемы интеграций с внешними
LLM-сервисами (Ollama, LM Studio, OpenAI-compatible) — в
[integrations.md](integrations.md).

## Безопасность

- MCP публикуется на адрес из `RAG_BIND_IP`; если переменная пуста — только
  loopback хоста (`127.0.0.1`). Не выставляйте эндпоинт в интернет: для
  внешнего доступа — SSH-туннель, VPN (Tailscale) или reverse proxy с
  аутентификацией.
- Сервисный ключ API живёт только в `.env` (права 600) и в журнал не
  попадает. Ключ клиента предъявляется самим клиентом; сервер его не хранит и
  в журнал не пишет. Ротация сервисного ключа — заменить `RAG_API_KEYS` и
  перезапустить сервисы.
- Для доступа к стенду извне панель и сниппеты используют `RAG_PUBLIC_URL`,
  если она задана (см. [`.env.example`](../.env.example)).

## Связанные документы

- [API.md](API.md) — REST API: альтернатива MCP без MCP-слоя (`/search`,
  `/status` и поля запросов, не покрытые инструментами MCP: фильтры
  `commit`/`branch`/дат, control-эндпоинты).
- [integrations.md](integrations.md) — интеграции с Ollama, LM Studio и
  OpenAI-compatible API.
- [AGENTS.md](AGENTS.md) — как агентам пользоваться инструментами: порядок
  запросов, ловушки фильтров, `kb`.
- [SOURCES.md](SOURCES.md) — что именно индексируется и как подключаются
  источники.
- [WEB-PANEL.md](WEB-PANEL.md) — сниппеты подключения на `GET /connection`.
- [FAQ.md](FAQ.md), [TROUBLESHOOTING.md](TROUBLESHOOTING.md) — ответ 406 на
  `GET /mcp` и диагностика.
- [CONFIGURATION.md](CONFIGURATION.md) — все переменные окружения стека.