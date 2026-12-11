[← Документация](README.md)

# MCP: протокол, инструменты, подключение клиентов

RAG предоставляет ИИ-клиентам (агентам) два инструмента поиска по протоколу
[MCP](https://modelcontextprotocol.io) (Model Context Protocol). Сервер —
тонкий прокси к REST API (`rag/mcp/server.py`): он не хранит данных и не
генерирует ответы, а пересылает запросы к `/search` и `/status`.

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

Ключ API нужен только связке «MCP-сервер → REST API», а не клиенту:

- сервер читает `RAG_API_KEY` либо первый ключ из списка `RAG_API_KEYS`
  (через запятую) из `.env` и подставляет его в заголовок `X-API-Key`
  запросов к API;
- клиент MCP подключается **без ключа** — ключ остаётся на сервере и клиенту
  не передаётся;
- сервер помечает запросы заголовком `X-RAG-Channel: mcp` — источник виден в
  журнале событий API (`mcp | web | api`).

Переменные (блок «MCP» в [`.env.example`](../.env.example)):

| Переменная | Значение по умолчанию (код) | Назначение |
|---|---|---|
| `MCP_TRANSPORT` | `streamable-http` | Транспорт сервера |
| `MCP_PORT` | `8081` | Порт streamable-http |
| `RAG_API_URL` | `http://api:8080` | Адрес REST API (внутри compose-сети) |
| `RAG_API_TIMEOUT` | `60` (код; в `.env.example` — `20`) | Таймаут запросов к API, секунды |
| `RAG_API_KEYS` | — | Список ключей API; MCP берёт первый |

## Инструменты

Точные сигнатуры — из `rag/mcp/server.py`.

### `search_code`

```python
search_code(query: str, repo: str = "", source: str = "", kb: str = "",
            limit: int = 3, max_tokens: int = 2048, hybrid: bool = False) -> str
```

Поиск по проиндексированным источникам. Параметры:

- `query` — запрос естественным языком;
- `repo` — точное имя репозитория из `list_repos` (для трекеров — их хост);
- `source` — `git | gitlab | youtrack | jira | kiwi | confluence | logs | web`
  (в индексе также присутствует `youtrack-att` — вложения задач YouTrack);
- `kb` — имя базы знаний (настраивается `RAG_KB_MAP` на сервере); пустая
  строка — поиск по всем базам знаний;
- `limit` — сколько документов вернуть (Top-K, default `3`); сервер зажимает
  значение в диапазон 1–20 (`top_k = max(1, min(limit, 20))`);
- `max_tokens` — бюджет контекста;
- `hybrid` — `true` добавляет лексический канал (BM25) поверх векторного.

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

### `list_repos`

```python
list_repos() -> str
```

Что проиндексировано (запрашивает `POST /status` API). Возвращает строки:

- `Collection: <имя>, chunks: <N>` — коллекция и общее число чанков;
- `Model: <модель> (<N>d), context budget: <N> tokens`;
- `By sources: git=N, youtrack=N, ...` — счётчики по источникам;
- по одной строке на репозиторий/slug: `<имя>: <N> chunks` (по убыванию).

Если индекс пуст — строка `Index empty.`

## Подключение клиентов

Адрес MCP-эндпоинта (streamable-http): `http://127.0.0.1:8081/mcp`
(или адрес из `RAG_BIND_IP`/`RAG_PUBLIC_URL`, если порт опубликован не на
loopback). Аутентификация клиенту не нужна.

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
импортировался), `RAG_API_URL` указывает на достижимый REST API:

```json
{
  "mcpServers": {
    "rag": {
      "command": "python",
      "args": ["-m", "rag.mcp"],
      "env": {
        "MCP_TRANSPORT": "stdio",
        "RAG_API_URL": "http://127.0.0.1:8080",
        "RAG_API_KEYS": "<KEY>"
      }
    }
  }
}
```

`<KEY>` — значение из `RAG_API_KEYS` вашего `.env` (плейсхолдер, не реальный
ключ). Вместо `RAG_API_KEYS` можно передать один ключ в `RAG_API_KEY`.
Альтернатива — запустить тот же сервер из контейнерного образа сервиса `mcp`
(`docker run -i --rm --env-file .env -e MCP_TRANSPORT=stdio ...`); контейнер
в этом случае сам ходит в API по сети, ничего не публикуя.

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
- Ключи API живут только в `.env` (права 600) и никогда не уходят клиенту и
  в журнал. Ротация — заменить `RAG_API_KEYS` и перезапустить сервисы.
- Для доступа к стенду извне панель и сниппеты используют `RAG_PUBLIC_URL`,
  если она задана (см. [`.env.example`](../.env.example)).

## Связанные документы

- [API.md](API.md) — REST API: альтернатива MCP без MCP-слоя (`/search`,
  `/status`, фильтры `path_prefix`/`kind`, недоступные через `search_code`).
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