[← Документация](README.md)

# Интеграции: 21 способ подключить RAG к ИИ-инструментам

RAG — **retrieval-only**: внутри нет LLM, только поиск по проиндексированным
репозиториям, документам и связанным источникам. Поэтому «интеграция с LLM»
здесь означает одно из двух:

1. **Нативный MCP-клиент** (OpenCode, Claude Code, Cursor, Codex и др.)
   подключается к MCP-серверу RAG по streamable HTTP и вызывает поиск
   инструментом — модель сама формулирует запросы и может искать несколько раз
   за задачу.
2. **Внешняя LLM через REST** (классический RAG-паттерн: вопрос → `/search` →
   контекст в промпт → генерация). Подходит для Ollama, LM Studio, любого
   OpenAI-compatible API/шлюза и платформ автоматизации.

Это руководство покрывает **21 интеграцию**: 11 MCP-клиентов (ИИ-агенты и
среды разработки), 4 среды моделей (локальные и облачные) и 6 фреймворков
оркестрации. Для каждой указаны способ подключения, готовый конфиг, статус
проверки, ограничения и диагностика. Автоматизированная проверка —
[`scripts/verify-integrations.py`](../scripts/verify-integrations.py).

> В конфигах ниже используются плейсхолдеры: `<host>` — адрес сервера с RAG
> (локально — `127.0.0.1`), `<server>` — имя сервера, `<key>` — ваш ключ API
> из `RAG_API_KEYS`. REST API по умолчанию доступен на
> `http://127.0.0.1:8080`, MCP-эндпоинт — на
> `http://127.0.0.1:8081/mcp` (или `http://<host>:8081/mcp`, если сервер
> опубликован через `RAG_BIND_IP`).

## Архитектура

Режим REST (внешний LLM использует RAG как источник контекста):

```
[LLM-приложение] --(1) POST /search {query}--> [RAG API]
                  <--(2) results (text, path, repo, score)--
[LLM-приложение] --(3) prompt + context ------> [Ollama / LM Studio / OpenAI-compatible]
                  <--(4) ответ------------------
```

Режим MCP (нативный клиент):

```
[MCP-клиент: агент/IDE/CLI] --(1) initialize + tools/list--> [RAG MCP: /mcp]
                             --(2) tools/call search_code -->
                             <--(3) результаты поиска-------
[модель клиента] <-(4) контекст в диалоге агента
```

Все вызовы REST API — с заголовком `x-api-key` (ключ живёт на сервере, в
браузер никогда не уходит). Ответ поиска: массив `results`, у каждого хита —
`text`, `path`, `repo`, `title`, `url`, `score`, `rank`, `source`, `kind`,
`tokens`.

MCP-сервер (порт `8081`, streamable HTTP, endpoint `/mcp`) предоставляет
**20 инструментов**: 14 поиска и состояния (`search`, `search_code`,
`search_documents`, `search_issues`, `search_logs`, `search_test_cases`,
`get_document`, `get_related`, `list_documents`, `list_repos`, `list_sources`,
`list_knowledge_bases`, `get_index_status`, `get_source_status`) и 6 памяти
агентов (`save_lesson`, `search_lessons`, `update_lesson`, `confirm_lesson`,
`invalidate_lesson`, `report_lesson_feedback`; работают при включённой на API
`RAG_LESSONS_ENABLED`; автосбор опыта из CLI-агентов —
[пример адаптеров](../examples/agent-lessons/README.md)), 2 ресурса и 2 промпта. Полный
список и сигнатуры — в [MCP.md](MCP.md); набор инструментов настраивается
переменной `RAG_MCP_TOOLS` ([CONFIGURATION.md](CONFIGURATION.md)).

Аутентификация MCP: клиент предъявляет ключ заголовком
`Authorization: Bearer <key>` (или `X-API-Key: <key>`) на запросах сессии;
ключ привязывается при `initialize`. Если клиент ключ не прислал, запрос
обслуживается сервисным ключом-фолбэком (первый ключ `RAG_API_KEYS`), если не
включён `RAG_MCP_REQUIRE_KEY=on`. Подробности — в
[MCP.md, раздел «Аутентификация»](MCP.md#аутентификация).

## Быстрый старт: ключи и первые запросы

### Ключи API

Доступ к REST API — заголовок `x-api-key` со значением из `RAG_API_KEYS`
(список ключей через запятую в `.env` сервера; см.
[CONFIGURATION.md](CONFIGURATION.md)). Ключи не проверяются на клиенте — их
валидирует сервер. Правила хранения: ключ лежит только в `.env` на сервере и
в окружении клиента, никогда — в URL-параметрах, в репозитории и в браузере.

### Базовые запросы

```bash
# Проверка живости (без ключа)
curl http://127.0.0.1:8080/health

# Поиск (ключ обязателен)
curl -X POST http://127.0.0.1:8080/search \
  -H 'Content-Type: application/json' \
  -H 'x-api-key: <key>' \
  -d '{"query": "как настраивается резервное копирование", "top_k": 5}'
```

Параметры `/search`: `query`, `top_k` (число результатов; по умолчанию 3,
допустимы 1..20), `max_tokens`, `hybrid`, `filters`. ВНИМАНИЕ: параметра
`limit` в REST API **нет** — неизвестные поля молча игнорируются. У MCP-
инструментов параметр числа результатов, наоборот, называется `limit`
(см. раздел «Диагностика»).

### Python SDK

```bash
pip install ./sdk/python
```

```python
from rag_client import RagClient

client = RagClient("http://127.0.0.1:8080", api_key="<key>")
resp = client.search("как настраивается резервное копирование", top_k=5)
for hit in resp["results"]:
    print(hit["repo"], hit["path"], round(hit["score"], 3))
```

Полное описание SDK — [`sdk/python/README.md`](../sdk/python/README.md),
TypeScript-вариант — [`sdk/typescript/`](../sdk/typescript/).

## Матрица подключений

Статусы честные, два уровня:

- ✅ — **проверено фактически**: клиент запущен и получил реальные данные от
  работающего сервера RAG.
- 🟡 — конфигурация составлена по официальной документации инструмента;
  совместимость подтверждена на уровне MCP/REST-протокола сервером; полная
  клиентская проверка выполняется на машине оператора. Для всех 🟡-строк ниже
  действует именно эта формулировка; в таблице — коротко «🟡».

| # | Инструмент | Способ | Статус | Примечание |
|---|---|---|---|---|
| 1 | OpenCode | MCP (streamable HTTP) | ✅ | глобальный и проектный конфиг проверены |
| 2 | Claude Code | MCP (`--transport http`, `.mcp.json`) | 🟡 | `type` обязателен в JSON-конфиге |
| 3 | Claude Desktop | MCP через мост `mcp-remote` | 🟡 | конфиг-файл принимает только stdio |
| 4 | Cursor | MCP (`.cursor/mcp.json`) | 🟡 | remote-запись = `url` + `headers` |
| 5 | Codex | MCP (`~/.codex/config.toml`) | 🟡 | TOML, секция `[mcp_servers.<имя>]` |
| 6 | Cline | MCP (`cline_mcp_settings.json`) | 🟡 | `type: "streamableHttp"` (camelCase!) |
| 7 | Roo Code | MCP (`mcp_settings.json` / `.roo/mcp.json`) | 🟡 | `type: "streamable-http"` (kebab-case!) |
| 8 | VS Code / GitHub Copilot | MCP (`mcp-config.json` / `.mcp.json`) | 🟡 | старый формат `.vscode/mcp.json` устарел |
| 9 | Gemini CLI | MCP (`settings.json`) | 🟡 | streamable HTTP = поле `httpUrl` |
| 10 | DeepSeek Harness | MCP (`@deepseek-ai/dsh-mcp-client`) | 🟡 | YAML-плагин в `cordis.yml` |
| 11 | Strata | MCP через OpenCode-совместимого агента | ✅ | тот же конфиг, что OpenCode |
| 12 | Ollama | REST `/search` + `/api/chat` / `/api/generate` | ✅ | цикл проверен end-to-end |
| 13 | LM Studio | OpenAI-compatible API + нативный MCP-хост | 🟡 | MCP-хост с версии 0.3.17 |
| 14 | OpenAI-compatible API | REST `/search` + `/v1/chat/completions` | 🟡 | паттерн universal |
| 15 | Open WebUI | MCP (Streamable HTTP, с v0.6.31) | 🟡 | добавляет админ; URL из бэкенда |
| 16 | LangChain | MCP (`langchain-mcp-adapters`) | ✅ | инструменты получены через `tools/list`, вызов проверен |
| 17 | LlamaIndex | MCP (`llama-index-tools-mcp`) | 🟡 | `BasicMCPClient` + `McpToolSpec` |
| 18 | CrewAI | MCP (поле `mcps` / `MCPServerHTTP`) | 🟡 | adapter — через `crewai-tools[mcp]` |
| 19 | AutoGen | MCP (`autogen_ext.tools.mcp`) | 🟡 | `StreamableHttpServerParams` |
| 20 | n8n | MCP Client Tool нода / HTTP Request | 🟡 | транспорт HTTP Streamable |
| 21 | Dify | MCP-сервер (HTTP transport) / HTTP-инструмент | 🟡 | Tools → MCP → Add MCP Server |

Правило роадмапа: **не создавать собственные адаптеры там, где достаточно
стандартного MCP или REST.** Все 21 интеграция ниже подключаются штатными
средствами инструмента — ни один клиент не требует правок в коде RAG.

## ИИ-агенты и среды разработки (MCP)

### Общие принципы

1. **Один URL для всех клиентов.** MCP-сервер RAG говорит на стандартном
   streamable HTTP (протокол `2025-06-18`), поэтому всем клиентам достаточно
   одного адреса: `http://<host>:8081/mcp`. Отличаются только имя файла и
   синтаксис конфига — они в блоках ниже.
2. **Один ключ на всех.** Ключ API предъявляется заголовком
   `Authorization: Bearer <key>` (или `X-API-Key: <key>`) в настройках
   клиента. При `RAG_MCP_REQUIRE_KEY=on` (выключен по умолчанию) запросы без
   ключа отклоняются с 401.
3. **Сеть.** REST API по умолчанию слушает только loopback сервера; MCP
   публикуется на адрес из `RAG_BIND_IP` (иначе тоже loopback). Для доступа с
   другой машины нужен SSH-туннель (`ssh -L 8081:127.0.0.1:8081 <server>`),
   VPN или reverse proxy с аутентификацией — см. раздел «Безопасность».
4. **Проверка соединения вручную.** До настройки клиента можно убедиться, что
   сервер отвечает, curl-хендшейком (раздел «Автоматизированная проверка») или
   скриптом `scripts/verify-integrations.py`.
5. **Пример вызова — общий для всех клиентов.** После подключения любой из
   клиентов ниже может вызвать инструмент `search_code`:

   ```json
   // tools/call
   {"name": "search_code", "arguments": {"query": "backup restore", "limit": 2}}
   ```

   Ответ — JSON-RPC-результат с `content` (текстовый блок с найденными
   фрагментами: репозиторий, путь файла, фрагмент кода/текста, оценка
   релевантности) и `isError: false`. Типичный запрос к агенту: «найди в
   проиндексированных репозиториях, как устроено резервное копирование, и
   ответь со ссылками на файлы». Отличие от REST: у MCP-инструмента параметр
   числа результатов — `limit`, а не `top_k`.

### 1. OpenCode — ✅ проверено

**Как подключиться.** Два уровня: глобальный конфиг (все проекты) и проектный
(конкретный git-репозиторий).

Глобальный — `~/.config/opencode/opencode.json` (тот же формат, что
проектный):

```json
{
  "mcp": {
    "servers": {
      "rag": {
        "type": "remote",
        "url": "http://<host>:8081/mcp"
      }
    }
  }
}
```

Проектный — файл `opencode.json` в корне git-проекта. Через CLI:

```bash
opencode mcp add rag --url http://<host>:8081/mcp
opencode mcp list        # -> ✓ rag connected
```

**Ограничение (проверено):** проектный конфиг подхватывается только в каталоге,
являющемся git-проектом; вне git-репозитория OpenCode сообщает «No MCP servers
configured». Глобальный конфиг работает всегда.

**Ключ.** При `RAG_MCP_REQUIRE_KEY=on` добавьте заголовок в конфиг сервера
(если версия клиента поддерживает произвольные заголовки), либо оставьте
сервисный фолбэк. По умолчанию OpenCode работает без ключа.

**Статус:** ✅ — сервер RAG подключён глобально и проектно,
`tools/list` и вызовы инструментов работают фактически.

### 2. Claude Code — 🟡

**Как подключиться** (через CLI):

```bash
claude mcp add --transport http rag http://<host>:8081/mcp \
  --header "Authorization: Bearer <key>"
claude mcp list          # проверка подключения
```

Внутри сессии — `/mcp` показывает состояние сервера и его инструменты.
Проектный конфиг `.mcp.json` в корне репозитория (shared с командой):

```json
{
  "mcpServers": {
    "rag": {
      "type": "http",
      "url": "http://<host>:8081/mcp",
      "headers": {
        "Authorization": "Bearer ${RAG_API_KEY}"
      }
    }
  }
}
```

**Важные детали формата:**

- Запись с `url`, но без `type`, — ошибка конфигурации: Claude Code трактует
  её как stdio и пропускает сервер. Поле `type` обязательно.
- `"type": "streamable-http"` принимается как алиас `"type": "http"` —
  конфиги, скопированные из документации серверов, работают без правок.
- `${RAG_API_KEY}` в `headers` раскрывается из окружения — не храните ключ в
 закоммиченном файле.

**Проверка:** `claude mcp list` и `/mcp` внутри сессии.
**Официальная документация:** https://code.claude.com/docs/en/mcp

### 3. Claude Desktop — 🟡

**Важный нюанс формата:** файл `claude_desktop_config.json`
(macOS: `~/Library/Application Support/Claude/`, Windows:
`%APPDATA%\Claude\claude_desktop_config.json`) принимает **только локальные
stdio-серверы** (`command` + `args`). Запись с `url` не поддерживается и
молчит отбрасывается. Для удалённого LAN/loopback-сервера есть два пути:

1. **Custom Connector** (Settings → Connectors → Add custom connector) — но
   Claude подключается к коннектору из облака Anthropic, поэтому сервер должен
   быть доступен из интернета по HTTPS (443). Для закрытого сервера RAG не
   подходит.
2. **Мост `mcp-remote`** (stdio-прокси, ходит в HTTP к серверу из вашей
   машины) — рабочий вариант для локального/LAN-сервера:

```json
{
  "mcpServers": {
    "rag": {
      "command": "npx",
      "args": [
        "-y",
        "mcp-remote",
        "http://<host>:8081/mcp",
        "--transport",
        "http-only"
      ]
    }
  }
}
```

**Шаги:** отредактируйте конфиг (Settings → Developer → Edit Config),
полностью перезапустите Claude Desktop (закрытие окна не сбрасывает процесс),
проверьте в Settings → Developer → MCP Servers: статус connected и число
инструментов.

**Ограничения:** нужен Node.js 18+ (для `npx mcp-remote`); ключ при
необходимости передаётся через переменные окружения моста или не передаётся
вовсе (сервисный фолбэк).
**Официальная документация:** https://support.claude.com/en/articles/11175166
и https://modelcontextprotocol.io/docs/2026-07-28/develop/connect-local-servers

### 4. Cursor — 🟡

**Как подключиться.** Создайте файл `.cursor/mcp.json` в корне проекта
(shared с командой через git) или `~/.cursor/mcp.json` (глобально), перезапустите Cursor:

```json
{
  "mcpServers": {
    "rag": {
      "url": "http://<host>:8081/mcp",
      "headers": {
        "Authorization": "Bearer ${env:RAG_API_KEY}"
      }
    }
  }
}
```

**Детали формата:** remote-серверу достаточно поля `url` (поле `type` не
требуется — в отличие от Claude Code и Cline); заголовки — в `headers`;
`${env:NAME}` раскрывается из окружения (поддерживаются также `${userHome}`,
`${workspaceFolder}`). Если одноимённый сервер задан и в проектном, и в
глобальном файле — приоритет у проектного. Проверка: панель Customize → MCP,
журнал MCP Logs в Output.

**Официальная документация:** https://cursor.com/docs/mcp

### 5. Codex (OpenAI) — 🟡

**Как подключиться.** MCP-конфигурация живёт в `~/.codex/config.toml`
(общая для Codex CLI, IDE-расширения и desktop-приложения); проектный вариант
— `.codex/config.toml` в доверенном проекте. Через CLI:

```bash
codex mcp add rag --url http://<host>:8081/mcp
codex mcp list
```

Или вручную в `~/.codex/config.toml`:

```toml
[mcp_servers.rag]
url = "http://<host>:8081/mcp"
http_headers = { "Authorization" = "Bearer <key>" }
# либо статический заголовок с ключом из окружения:
# env_http_headers = { "Authorization" = "RAG_API_KEY_ENV" }
```

**Детали формата:** для streamable HTTP обязателен `url`; SSE-транспорт не
поддерживается. Ключ можно не задавать — тогда запросы пойдут под сервисным
фолбэком сервера (если `RAG_MCP_REQUIRE_KEY` выключен). Проверка: `codex mcp
list` или `/mcp` внутри Codex.

**Официальная документация:** https://developers.openai.com/codex/mcp

### 6. Cline — 🟡

**Как подключиться.** Откройте MCP Servers (иконка в тулбаре панели Cline) →
Configure → Configure MCP Servers, либо вкладку Remote Servers (имя, URL,
транспорт «Streamable HTTP»). Файл конфигурации —
`~/.cline/data/settings/cline_mcp_settings.json` (CLI) или тот же JSON,
открываемый из расширения:

```json
{
  "mcpServers": {
    "rag": {
      "type": "streamableHttp",
      "url": "http://<host>:8081/mcp",
      "headers": {
        "Authorization": "Bearer <key>"
      },
      "disabled": false,
      "autoApprove": ["search_code", "search"]
    }
  }
}
```

**Критичная деталь формата:** транспорт задаётся значением
`"streamableHttp"` (camelCase, без дефиса). Если поле `type` опустить, Cline
откатится на легаси-SSE и подключение к streamable-эндпоинту упадёт с 405.
`autoApprove` добавляйте только для read-only инструментов поиска.

**Официальная документация:** https://docs.cline.bot/mcp/mcp-overview

### 7. Roo Code — 🟡

**Как подключиться.** Глобальный конфиг — `mcp_settings.json` (кнопка Edit
Global MCP в настройках Roo Code), проектный — `.roo/mcp.json` в корне
репозитория (кнопка Edit Project MCP; при совпадении имён приоритет у
проектного):

```json
{
  "mcpServers": {
    "rag": {
      "type": "streamable-http",
      "url": "http://<host>:8081/mcp",
      "headers": {
        "Authorization": "Bearer <key>"
      },
      "disabled": false
    }
  }
}
```

**Критичная деталь формата:** здесь, в отличие от Cline (форк-родственник),
значение — `"streamable-http"` (kebab-case); запись с `url` без `type`
сразу даёт ошибку. Таймаут вызова инструмента по умолчанию 60 с — настраивается
параметром Network Timeout.

**Официальная документация:** https://docs.roocode.com/features/mcp/using-mcp-in-roo

### 8. VS Code / GitHub Copilot — 🟡

**Как подключиться.** Актуальный (портативный) формат Copilot: пользовательский
файл `~/.copilot/mcp-config.json` (или `$COPILOT_HOME/mcp-config.json`) — для
всех ваших workspace'ов; `.mcp.json` в корне workspace — для совместного
доступа с командой. guided-путь: Chat: Open Customizations → MCP Servers →
Add Server → HTTP.

```json
{
  "mcpServers": {
    "rag": {
      "type": "http",
      "url": "http://<host>:8081/mcp",
      "headers": {
        "Authorization": "Bearer ${RAG_API_KEY}"
      },
      "tools": ["*"]
    }
  }
}
```

**Детали формата:** `type` обязателен (`http` — streamable HTTP, `sse` —
легаси); секреты — только через `${NAME}` / `${NAME:-default}` (подстановки
`${input:...}` и `envFile` в портативном формате не поддерживаются); `tools` —
список инструментов или `["*"]`.

**Устаревшее:** файл `.vscode/mcp.json` с верхним ключом `servers` относится к
Local harness, который объявлен устаревшим (удаление — февраль 2027). Новые
конфигурации не создавайте в этом формате; существующие записи VS Code может
форвардить в Copilot-сессию, но не все.

**Официальная документация:** https://code.visualstudio.com/docs/agents/reference/mcp-configuration

### 9. Gemini CLI — 🟡

**Как подключиться** (через CLI):

```bash
gemini mcp add --transport http rag http://<host>:8081/mcp \
  --header "Authorization: Bearer <key>" -s user
gemini mcp list
```

Без `-s user` запись попадёт в проектный `.gemini/settings.json`; с `-s user` —
в `~/.gemini/settings.json` (все проекты). Ручной вариант в `settings.json`:

```json
{
  "mcpServers": {
    "rag": {
      "httpUrl": "http://<host>:8081/mcp",
      "headers": {
        "Authorization": "Bearer <key>"
      },
      "timeout": 30000
    }
  }
}
```

**Детали формата:** это единственный крупный клиент, где транспорт выбирается
**разными ключами**: `command` — stdio, `url` — SSE, `httpUrl` — streamable
HTTP. Поле `httpUrl` в свежих версиях помечено как устаревшее на смену
`url` + `"type": "http"` (оба варианта работают; CLI-флаг
`--transport http` пишет корректный для вашей версии вид). Имена инструментов
получают префикс `mcp_<сервер>_<инструмент>`.

**Официальная документация:** https://github.com/google-gemini/gemini-cli/blob/main/docs/tools/mcp-server.md

### 10. DeepSeek Harness (dsh) — 🟡

DeepSeek Harness — официальный агентный харнесс DeepSeek
(репозиторий `deepseek-ai/deepseek-harness`, CLI `dsh`). MCP-клиент — пакет
`@deepseek-ai/dsh-mcp-client`; сервер настраивается YAML-записью плагина в
`cordis.yml` профиля (или через Plugin Manager / Prompt в Creator-режиме):

```yaml
- id: mcp-rag
  name: '@deepseek-ai/dsh-mcp-client'
  config:
    serverName: rag
    transport: streamable-http
    url: http://<host>:8081/mcp
    headers:
      Authorization: !!js `Bearer ${process.env.RAG_API_KEY}`
```

**Детали формата:** `transport` — обязательное поле (`stdio` или
`streamable-http`); `serverName` — namespace инструментов (латиница, цифры,
`_`/`-`, до 32 символов); модель видит инструменты как
`mcp__rag__search_code`, `mcp__rag__search` и т.д. По умолчанию серверы не
включены (каждый сервер — доверенный исполняемый код/эндпоинт). Таймаут
вызова — `toolCallTimeoutMs` (по умолчанию 60 000).

**Ограничения:** MCP prompt-templates харнессом не поддерживаются; медленный
или упавший сервер может задерживать старт (лечится `failOnStartupError:
false` + авто-реконнект, включён по умолчанию).

**Официальная документация:**
https://github.com/deepseek-ai/deepseek-harness/blob/master/packages/mcp/mcp-client/README.md

### 11. Strata (через OpenCode-совместимого агента) — ✅

Strata-агенты, совместимые с OpenCode по MCP-конфигурации, подключаются тем
же способом, что и OpenCode (блок 1): один и тот же JSON-формат
`{"mcp": {"servers": {...}}}` с `type: "remote"` и URL
`http://<host>:8081/mcp`. Способ проверен фактически на сервере с тем же
конфигом, что и для OpenCode (глобальный уровень, статус connected).

**Ограничения:** если конкретная сборка агента не читает конфиг OpenCode,
используйте её нативный MCP-формат из блоков выше — сервер стандартный,
отличается только синтаксис файла клиента.

### Диагностика клиентов MCP (общая)

Для всех блоков этого раздела:

- сервер не отвечает — проверьте хендшейк curl'ом (раздел «Автоматизированная
  проверка») и доступность порта (`RAG_BIND_IP`, туннель);
- 401/403 — ключ не передан или передан не тем заголовком (для MCP:
  `Authorization: Bearer` или `X-API-Key`);
- клиент пытается запустить сервер как stdio-процесс — проверьте, что в
  конфиге выбран remote-транспорт (у каждого клиента своя нотация, см. блоки);
- инструменты не видны — проверьте `RAG_MCP_TOOLS` на сервере (ограниченный
  набор) и перезапустите клиент;
- подробная таблица типовых ошибок — ниже в разделе «Диагностика типовых
  ошибок» и в [TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## Локальные и облачные модели

### Ollama — ✅ проверено end-to-end

Полный цикл «вопрос-ответ по проиндексированным репозиториям» (только stdlib,
без зависимостей): `/search` → контекст в промпт → `/api/chat` → ответ.

```python
import json
import urllib.request

OLLAMA = "http://127.0.0.1:11434"
RAG = "http://127.0.0.1:8080"
API_KEY = "<key>"


def rag_search(question: str, top_k: int = 5) -> list[dict]:
    body = json.dumps({"query": question, "top_k": top_k}).encode()
    req = urllib.request.Request(RAG + "/search", data=body, headers={
        "Content-Type": "application/json",
        "x-api-key": API_KEY,
    })
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())["results"]


def ask(question: str) -> str:
    hits = rag_search(question)
    context = "\n\n".join(
        f"[{h['repo']}:{h['path']}]\n{h['text']}" for h in hits)
    body = json.dumps({
        "model": "llama3.1",
        "think": False,
        "messages": [
            {"role": "system", "content": (
                "Answer strictly from the context below. If the answer is "
                "not in the context, say so and do not make it up. Cite "
                "file paths.")},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}"},
        ],
    }).encode()
    req = urllib.request.Request(OLLAMA + "/api/chat", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode())["message"]["content"]


print(ask("how does backup restore work?"))
```

**Нюанс «думающих» моделей (проверено):** модели семейства qwen3 и подобные
тратят токены на размышление; без `"think": false` поле `response` может
прийти **пустым** (все токены ушли в reasoning). Для быстрых ответов задавайте
`"think": false` (или `think: false` в `/api/generate`) и разумный
`num_predict` через `options`. Цикл проверен end-to-end: `/search` за доли
секунды, генерация малой модели — единицы секунд, ответ по найденному
контексту со ссылками на файлы.

**Tool calling:** объявите функцию `rag_search` с тем же телом JSON-запроса и
отдайте её модели через поле `tools` запроса `/api/chat` — модель сама решит,
когда искать:

```python
TOOLS = [{
    "type": "function",
    "function": {
        "name": "rag_search",
        "description": "Search indexed repositories and documents",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "top_k": {"type": "integer", "default": 5},
            },
            "required": ["query"],
        },
    },
}]
# add "tools": TOOLS to the /api/chat request body;
# on tool_calls, run rag_search() and reply with role: "tool"
```

### LM Studio — 🟡

LM Studio подключается к RAG двумя способами.

**Способ 1 — OpenAI-compatible сервер (протокол из раздела ниже).** LM Studio
поднимает OpenAI-совместимый сервер (по умолчанию
`http://127.0.0.1:1234/v1`); сборка «`/search` → контекст → генерация» —
та же, что в примере Ollama, только эндпоинт `/v1/chat/completions`.

**Способ 2 — нативный MCP-хост (LM Studio 0.3.17+).** LM Studio сам может
быть MCP-клиентом: добавьте сервер в `~/.lmstudio/mcp.json` (или через
Program → Install → Edit mcp.json). Формат — нотация Cursor:

```json
{
  "mcpServers": {
    "rag": {
      "url": "http://<host>:8081/mcp",
      "headers": {
        "Authorization": "Bearer <key>"
      }
    }
  }
}
```

Модель с поддержкой tool calling будет вызывать инструменты сервера; каждый
вызов LM Studio спрашивает подтверждение (можно «always allow» для
read-only поиска). Через Developer API доступны и **эфемерные MCP-серверы**
на каждый запрос (`integrations` → `type: "ephemeral_mcp"`, LM Studio 0.4.0+;
нужны флаги сервера «Allow per-request MCPs» / «Allow calling servers from
mcp.json»).

**Ограничения:** локальным моделям без tool calling MCP-инструменты доступны,
но ненадёжны; большие наборы инструментов раздувают контекст.
**Официальная документация:** https://lmstudio.ai/docs/app/mcp и
https://lmstudio.ai/docs/developer/core/mcp

### OpenAI-compatible API — 🟡

Тот же паттерн работает с любым OpenAI-compatible шлюзом (vLLM, llama.cpp
server, облачные провайдеры): эндпоинт `/v1/chat/completions`, модель и
контекст собираются на стороне приложения.

```python
import json
import urllib.request

LLM = "http://127.0.0.1:1234/v1/chat/completions"   # any OpenAI-compatible gateway


def generate(system: str, user: str, model: str = "local-model") -> str:
    body = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": 0.2,
    }).encode()
    req = urllib.request.Request(LLM, data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode())["choices"][0]["message"]["content"]
```

Схему контекста и пример сборки `system`/`user` возьмите из примера Ollama
выше — они одинаковы для любого OpenAI-compatible бэкенда.

**Tool calling (OpenAI-совместимый вариант).** Объявите модели инструмент
поиска (объект `TOOLS` из примера Ollama выше) и верните результаты в
`tool`-сообщении: когда модель возвращает `tool_calls` с именем `rag_search`,
выполните `rag_search(query, top_k)` и отправьте результат следующим
сообщением с `role: "tool"`.

### Open WebUI — 🟡

Open WebUI (v0.6.31+) подключается к RAG нативно — как к MCP-серверу по
Streamable HTTP:

1. **Settings → Integrations** (раздел администратора) → **Tools /
   External Tool Servers** → **+** → **MCP**.
2. Type: **MCP (Streamable HTTP)** (не OpenAPI!). URL:
   `http://<host>:8081/mcp` — важно: URL открывает **бэкенд** Open WebUI, а
   не ваш браузер; если Open WebUI в Docker, а RAG на хосте, используйте
   `http://host.docker.internal:8081/mcp`.
3. Auth: **Bearer** со значением ключа (или None — тогда сработает
   сервисный фолбэк сервера).
4. Verify Connection → Save. В чате включите инструменты через **+ → Tools**
   или закрепите за моделью в Workspace → Models.

**Ограничения:** сервер добавляет только администратор; нативный транспорт —
только Streamable HTTP (для stdio/SSE-серверов существует прокси `mcpo`, но
RAG его не требует); для стабильной работы tool calling нужен режим Native
function calling (по умолчанию начиная с v0.10.0); при OAuth-сценариях
обязателен стабильный `WEBUI_SECRET_KEY`.

**Официальная документация:** https://docs.openwebui.com/features/tools/mcp/

## Фреймворки и автоматизация

Для каждого фреймворка — способ (официальный MCP-адаптер или REST), пример,
ограничения, статус. Напоминание правила роадмапа: собственные адаптеры не
создаём — везде есть штатный MCP-клиент или достаточно REST-вызова.

### LangChain — ✅ проверено

Официальный пакет `langchain-mcp-adapters` превращает MCP-сервер в набор
инструментов LangChain. Проверено фактически: контейнер с Python получил
инструменты RAG через `tools/list` и вызвал `search_code`.

```python
# pip install langchain-mcp-adapters
import asyncio
from langchain_mcp_adapters.client import MultiServerMCPClient


async def main() -> None:
    client = MultiServerMCPClient({
        "rag": {
            # from inside a container: host.docker.internal;
            # on the host itself: http://127.0.0.1:8081/mcp
            "transport": "streamable_http",
            "url": "http://host.docker.internal:8081/mcp",
        }
    })
    tools = await client.get_tools()          # 20 tools from the RAG server
    search_code = next(t for t in tools if t.name == "search_code")
    result = await search_code.ainvoke({"query": "backup restore", "limit": 2})
    print(result)


asyncio.run(main())
```

Инструменты затем передаются любому чат-агенту LangChain
(`create_react_agent(model, tools)` и т.п.).

**REST-вариант** (без MCP-зависимостей) — собственный tool поверх `/search`:

```python
# pip install langchain langchain-core
import json
import urllib.request
from langchain_core.tools import tool

RAG = "http://127.0.0.1:8080"
API_KEY = "<key>"


@tool
def rag_search(query: str, top_k: int = 5) -> str:
    """Search indexed repositories and documents; returns hits with paths."""
    body = json.dumps({"query": query, "top_k": top_k}).encode()
    req = urllib.request.Request(RAG + "/search", data=body, headers={
        "Content-Type": "application/json",
        "x-api-key": API_KEY,
    })
    with urllib.request.urlopen(req, timeout=30) as r:
        hits = json.loads(r.read().decode())["results"]
    return "\n\n".join(f"[{h['repo']}:{h['path']}] {h['text']}" for h in hits)
```

### LlamaIndex — 🟡

Официальный пакет `llama-index-tools-mcp`: `BasicMCPClient` поддерживает
streamable HTTP (URL оканчивается на `/mcp`), SSE и stdio; `McpToolSpec`
конвертирует инструменты сервера в FunctionTool'ы LlamaIndex.

```python
# pip install llama-index-tools-mcp
from llama_index.tools.mcp import BasicMCPClient, McpToolSpec

client = BasicMCPClient(
    "http://<host>:8081/mcp",                          # streamable HTTP
    headers={"Authorization": "Bearer <key>"},          # optional by default
)
tool_spec = McpToolSpec(
    client=client,
    allowed_tools=["search_code", "search", "list_repos"],  # optional filter
)
tools = await tool_spec.to_tool_list_async()   # list of FunctionTool objects
```

Далее инструменты подключаются к агенту/query engine штатно для LlamaIndex.
**Ограничения:** пакет асинхронный; заголовки и таймауты — параметры клиента.
**Официальная документация:** https://developers.llamaindex.ai/python/framework/module_guides/mcp/llamaindex_mcp

### CrewAI — 🟡

Два штатных способа. **(1) DSL-поле `mcps`** у агента (рекомендуется,
отдельная библиотека не нужна):

```python
from crewai import Agent
from crewai.mcp import MCPServerHTTP

agent = Agent(
    role="Research Assistant",
    goal="Answer questions from the indexed codebase",
    backstory="Expert researcher with access to internal knowledge bases",
    mcps=[
        MCPServerHTTP(
            url="http://<host>:8081/mcp",
            headers={"Authorization": "Bearer <key>"},
            streamable=True,
            cache_tools_list=True,
        ),
    ],
)
```

**(2) `MCPServerAdapter`** из `crewai-tools` (установка
`pip install 'crewai-tools[mcp]'`) — когда нужно управлять соединением
вручную:

```python
from crewai_tools import MCPServerAdapter

server_params = [{"url": "http://<host>:8081/mcp",
                  "transport": "streamable-http",
                  "headers": {"Authorization": "Bearer <key>"}}]
with MCPServerAdapter(server_params) as mcp_tools:
    agent = Agent(role="...", goal="...", backstory="...", tools=mcp_tools)
```

**Ограничения:** версия `mcp`-SDK фиксирована требованием crewai — сервера,
требующие более новый SDK, подключайте по HTTP (это и есть наш случай).
**Официальная документация:** https://docs.crewai.com/en/mcp/overview

### AutoGen — 🟡

Официальный модуль `autogen_ext.tools.mcp` (поставляется с `autogen-ext`)
адаптирует MCP-инструменты для агентов AutoGen; для streamable HTTP
используются `StreamableHttpServerParams` и workbench-адаптеры:

```python
# pip install -U "autogen-ext[mcp]"
import asyncio
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_ext.tools.mcp import StreamableHttpServerParams, mcp_server_tools
from autogen_agentchat.agents import AssistantAgent


async def main() -> None:
    server_params = StreamableHttpServerParams(
        url="http://<host>:8081/mcp",
        headers={"Authorization": "Bearer <key>"},   # optional by default
        timeout=30.0,                                 # seconds
    )
    tools = await mcp_server_tools(server_params)    # all tools of the server
    agent = AssistantAgent(
        name="rag_assistant",
        model_client=OpenAIChatCompletionClient(model="gpt-4o"),
        tools=tools,
    )
    result = await agent.run(task="Find how backups are restored")
    print(result)


asyncio.run(main())
```

Альтернатива для управления соединением вручную — `McpWorkbench(server_params)`
как контекст-менеджер с последующей передачей в `AssistantAgent(..., workbench=mcp)`.
**Официальная документация:**
https://microsoft.github.io/autogen/stable/reference/python/autogen_ext.tools.mcp.html

### n8n — 🟡

**Способ 1 — нода MCP Client Tool** (есть в актуальных версиях n8n): подключите
её к входу инструментов (tools) ноды AI Agent:

- **Endpoint:** `http://<host>:8081/mcp`;
- **Server Transport:** HTTP Streamable (по умолчанию начиная с версии ноды
  1.2; SSE помечен как устаревший — если в ноде только поле «SSE Endpoint»,
  это версия 1, добавьте новую ноду);
- **Authentication:** Header Auth с парой `Authorization: Bearer <key>`
  (или `x-api-key: <key>`; поддерживаются также Bearer, Multiple Headers,
  OAuth2, None);
- **Tools to Include:** Selected (рекомендуется зафиксировать
  `search_code`, `search`, `list_repos`) — пустой Selected открывает все
  инструменты.

**Способ 2 — HTTP Request как tool:** для одного фиксированного вызова
подойдёт нода HTTP Request с POST на `/search` и заголовком `x-api-key` —
MCP-нода не обязательна, если агенту нужен только поиск.

**Официальная документация:**
https://docs.n8n.io/integrations/builtin/cluster-nodes/sub-nodes/n8n-nodes-langchain.toolmcp/

### Dify — 🟡

**Способ 1 — MCP-сервер как источник инструментов.** Dify поддерживает
подключение внешних MCP-серверов с HTTP-транспортом: **Tools → MCP → Add
MCP Server (HTTP)**:

- **Server URL:** `http://<host>:8081/mcp`;
- **Name / Server ID:** произвольное имя и уникальный идентификатор
  (строчные буквы, цифры, `_`/`-`, до 24 символов; ID потом не менять — от
  него зависят приложения);
- **Custom Headers** (Advanced Options): `Authorization: Bearer <key>` —
  штатный способ передать статический ключ.

Dify подключится, импортирует инструменты, и они станут доступны в Agent-
приложениях, Agent-нодах и Workflow как Tool-ноды.

**Способ 2 — HTTP-инструмент по Swagger/OpenAPI:** если MCP-импорт в вашей
сборке недоступен, `/search` описывается OpenAPI-схемой и подключается как
обычный HTTP-инструмент (заголовок `x-api-key`).

**Ограничения:** поддерживается только HTTP-транспорт MCP; при обновлении
списка инструментов удалённые/переименованные инструменты ломают приложения,
ссылающиеся на них.
**Официальная документация:** https://docs.dify.ai/en/use-dify/build/mcp

## Автоматизированная проверка

Скрипт [`scripts/verify-integrations.py`](../scripts/verify-integrations.py)
проверяет интеграции реальными HTTP-запросами к работающему деплою. Только
стандартная библиотека Python (urllib/json/argparse) — запускается везде, где
есть Python 3.10+, включая образ `rag-test`. Ключ API не печатается.

### Что проверяет (13 проверок)

| Проверка | Что делает | Условия запуска |
|---|---|---|
| `rest_health` | `GET /health` → 200 | всегда |
| `rest_search` | `POST /search` с `x-api-key`, ждёт список `results` | нужен `RAG_API_KEY`, иначе SKIP |
| `rest_search_contract` | форма каждого элемента `results`: верхнеуровневые поля `path`, `source`, `url` | нужен `RAG_API_KEY`, иначе SKIP; пустой `results` → WARN |
| `mcp_initialize` | MCP `initialize` → serverInfo `rag`, протокол, заголовок `mcp-session-id` | всегда |
| `mcp_initialized_notify` | `notifications/initialized` → 200/202/204 | после initialize |
| `mcp_tools_list` | `tools/list` → непустой набор, обязательны `search_code` и `search` | после initialize |
| `mcp_tools_complete` | `tools/list` содержит все 20 канонических имён инструментов | подмножество (`RAG_MCP_TOOLS` / control-файл) → WARN |
| `mcp_resources_list` | `resources/list` → непустой массив (`rag://status`, `rag://sources`) | пустой массив → WARN |
| `mcp_prompts_list` | `prompts/list` → непустой массив (`investigate_issue`, `explore_repo`) | пустой массив → WARN |
| `mcp_tool_call` | `tools/call search_code` → контент без ошибки | индекс пуст → WARN |
| `mcp_auth` | `initialize` без ключа → 401/403; тот же `initialize` с `Authorization: Bearer` → 200 | только с `--require-key`, иначе SKIP |
| `ollama_version` | `GET /api/version` Ollama | только с `--ollama-url` / `OLLAMA_URL` |
| `ollama_generate` | короткий `/api/generate` (`think: false`) | только с `--model` |

Ответы MCP парсятся и как plain JSON, и как SSE (`data: {...}` строки) —
оба варианта streamable HTTP поддерживаются. При заданном `RAG_API_KEY`
скрипт посылает ключ заголовком `Authorization: Bearer` во всех MCP-запросах
(сервер привязывает ключ к сессии на `initialize`, см. `rag/mcp/auth.py`),
поэтому весь MCP-набор проверок проходит и против сервера с включённым
`RAG_MCP_REQUIRE_KEY=on`.

Проверка `rest_search_contract` машиночно проверяет тот самый контракт, за
который внешние RAG-сервисы подключаются к харнессам eval: каждый элемент
массива `results` обязан нести верхнеуровневые поля `path`, `source`, `url`
(см. [BENCHMARKS.md, раздел «Внешние RAG-сервисы»](BENCHMARKS.md#внешние-rag-сервисы)).

### Запуск

```bash
# На хосте (значения по умолчанию: API 127.0.0.1:8080, MCP 127.0.0.1:8081/mcp)
RAG_API_KEY="<key>" python scripts/verify-integrations.py

# С явными адресами и Ollama
python scripts/verify-integrations.py \
  --api-url http://<host>:8080 \
  --mcp-url http://<host>:8081/mcp \
  --ollama-url http://127.0.0.1:11434 \
  --model qwen3:0.6b

# Внутри контейнера rag-test (только stdlib — зависимостей нет)
docker run --rm \
  -e RAG_API_KEY="<key>" \
  -e RAG_API_URL="http://host.docker.internal:8080" \
  -e RAG_MCP_URL="http://host.docker.internal:8081/mcp" \
  rag-test python scripts/verify-integrations.py
```

Переменные окружения: `RAG_API_URL`, `RAG_MCP_URL`, `OLLAMA_URL`,
`RAG_API_KEY`. Флаги: `--api-url`, `--mcp-url`, `--ollama-url`, `--model`,
`--timeout` (секунды; для генерации отдельный дефолт 120 с), `--require-key`
(включает проверку `mcp_auth`: сервер работает с `RAG_MCP_REQUIRE_KEY=on`,
поэтому `initialize` без ключа обязан получить 401/403).

### Как читать вывод

Каждая проверка — строка `STATUS  name: detail`, где STATUS — `PASS` / `FAIL`
/ `SKIP` / `WARN`. Код выхода: **0**, если FAIL нет (SKIP и WARN на код
выхода не влияют), иначе 1. `SKIP` — проверка не запускалась (нет ключа, не
задан Ollama, не передан `--require-key`); `WARN` — сервер жив, но данных нет
(пустой индекс, пустые `results` / `resources` / `prompts`, молчит модель) или
набор инструментов — подмножество канонического: ограничение через
control-файл или `RAG_MCP_TOOLS` — легитимная конфигурация, поэтому WARN, а
не FAIL.

**Пригодность для CI:** скрипт пригоден как smoke-проверка после деплоя —
детерминированный, без зависимостей, с машинночитаемым кодом выхода; Ollama-
проверки opt-in и в CI обычно пропускаются.

### Ручной fallback: curl-хендшейк

Если скрипт не подходит, полный handshake вручную:

```bash
MCP=http://<host>:8081/mcp
HDR=(-H 'Content-Type: application/json'
     -H 'Accept: application/json, text/event-stream'
     -H 'Authorization: Bearer <key>')   # ключ опционален по умолчанию

# 1) initialize -> в заголовках ответа ищем mcp-session-id
curl -si -X POST "$MCP" "${HDR[@]}" -d '{
  "jsonrpc": "2.0", "id": 1, "method": "initialize",
  "params": {"protocolVersion": "2025-06-18", "capabilities": {},
             "clientInfo": {"name": "curl", "version": "1.0"}}}'

# 2) notifications/initialized (подставьте <SID> из шага 1)
curl -s -X POST "$MCP" "${HDR[@]}" -H 'mcp-session-id: <SID>' \
  -d '{"jsonrpc": "2.0", "method": "notifications/initialized"}'

# 3) tools/list
curl -s -X POST "$MCP" "${HDR[@]}" -H 'mcp-session-id: <SID>' \
  -d '{"jsonrpc": "2.0", "id": 2, "method": "tools/list"}'

# 4) tools/call search_code
curl -s -X POST "$MCP" "${HDR[@]}" -H 'mcp-session-id: <SID>' \
  -d '{"jsonrpc": "2.0", "id": 3, "method": "tools/call",
       "params": {"name": "search_code",
                  "arguments": {"query": "backup restore", "limit": 2}}}'
```

Ответ может прийти и как `data: {...}` SSE-строка — это нормально для
streamable HTTP.

## Диагностика типовых ошибок

| Симптом | Причина | Решение |
|---|---|---|
| 401/403 на `/search` | ключ не передан или неверен | заголовок REST — ровно `x-api-key`; значение — из `RAG_API_KEYS` сервера |
| 401 на MCP | `RAG_MCP_REQUIRE_KEY=on`, клиент ключ не прислал | добавьте `Authorization: Bearer <key>` или `X-API-Key` в настройки клиента |
| Connection refused | порт не опубликован или сервер слушает loopback | задайте `RAG_BIND_IP` (пересоздание контейнеров) либо подключайтесь через SSH-туннель `ssh -L 8081:127.0.0.1:8081 <server>` |
| Таймауты | прокси/TLS-терминация, firewall, разрыв длинных SSE-соединений | проверьте прямой доступ к эндпоинту; для reverse proxy включите потоковый режим (без буферизации) |
| `tools/list` пуст или без `search_code` | набор инструментов ограничен `RAG_MCP_TOOLS`; неверный транспорт | проверьте `RAG_MCP_TOOLS` ([CONFIGURATION.md](CONFIGURATION.md)), перезапустите сервер; сверьте `MCP_TRANSPORT` |
| Клиент не подключается, хотя URL верный | stdio vs streamable HTTP: клиент ждёт локальный процесс | выберите remote-транспорт в конфиге клиента (нотации различаются: см. блоки OpenCode/Claude/Cursor/Codex/Cline/Roo/Gemini) |
| Ошибка сразу после сохранения конфига | запись с `url` без `type` (Claude Code, Roo Code) или не тот регистр `type` (Cline: `streamableHttp`) | добавьте/исправьте поле `type` по официальному формату клиента |
| Пустой ответ «думающей» модели Ollama | токены уходят в reasoning | `"think": false` в запросе и разумный `num_predict` |
| Ноль результатов при `{"limit": N}` в REST | параметр числа результатов в REST — `top_k`, не `limit` | используйте `top_k` (1..20); `limit` — только у MCP-инструментов |
| проектный конфиг OpenCode «не виден» | каталог не является git-проектом | инициализируйте git или используйте глобальный конфиг |
| Claude Desktop молча игнорирует сервер | `claude_desktop_config.json` принимает только stdio | используйте мост `mcp-remote` (блок 3) |

Более широкая диагностика сервиса — в
[TROUBLESHOOTING.md](TROUBLESHOOTING.md).

## Безопасность

- `x-api-key` и токены внешних источников живут только на сервере
  (`.env`); клиентское приложение получает их по доверенному каналу.
- **Ключи не передавайте в URL-параметрах** и не открывайте эндпоинты в
  браузере: URL попадает в историю, логи прокси и referer.
- **Не публикуйте MCP-эндпоинт и API в интернет** без reverse proxy с
  аутентификацией. Для удалённого доступа используйте SSH-туннели, VPN
  (например, Tailscale) или прокси; по умолчанию оба сервиса слушают
  loopback/`RAG_BIND_IP`.
- **Не коммитьте ключи в конфиги клиентов.** Для `.mcp.json`,
  `~/.copilot/mcp-config.json`, `cline_mcp_settings.json` и т.п. используйте
  подстановки окружения (`${RAG_API_KEY}`, `${env:RAG_API_KEY}` — синтаксис
  зависит от клиента) и личные файлы конфигурации вместо общих проектных.
- **Ротация:** замените значения в `RAG_API_KEYS` и перезапустите сервис;
  клиенты с отозванными ключами получат 401, пока не обновят конфиг.
  Скоупованные ключи (`RAG_ACL_FILE`) ограничивают доступ по
  базам знаний/источникам/репозиториям — MCP наследует те же скоупы.
- Поисковые запросы в журнале событий очищаются от секретоподобных значений
  (`events.preview`) — но это защита журнала, а не повод передавать ключи в
  теле или URL запросов.

## Связанные документы

- [MCP.md](MCP.md) — протокол, полный список инструментов и ресурсов,
  аутентификация MCP, stdio-вариант.
- [API.md](API.md) — эндпоинты REST, примеры запросов и ответов.
- [CONFIGURATION.md](CONFIGURATION.md) — переменные окружения
  (`RAG_API_KEYS`, `RAG_BIND_IP`, `RAG_MCP_TOOLS`, `MCP_TRANSPORT`,
  `RAG_MCP_REQUIRE_KEY`).
- [TROUBLESHOOTING.md](TROUBLESHOOTING.md) — диагностика и устранение
  типичных ошибок сервиса.
- [QUICKSTART.md](QUICKSTART.md) — запуск сервиса и первый запрос.
- [AGENTS.md](AGENTS.md) — как ИИ-агентам пользоваться сервисом.
- [SDK Python](../sdk/python/README.md) · [SDK TypeScript](../sdk/typescript/)
  — клиентские библиотеки.
- [Пример: автосбор опыта](../examples/agent-lessons/README.md) — адаптеры
  CLI-агентов (хуки Claude Code / Codex / Gemini CLI, плагин OpenCode),
  CLI-агностичный мост и матрица совместимости.
