[← Документация](README.md)

# Интеграции: Ollama, LM Studio, OpenAI-compatible API, MCP

RAG — **retrieval-only**: внутри нет LLM, только поиск по проиндексированным
репозиториям и документам. Поэтому «интеграция с LLM» здесь означает одно из
двух:

1. **Внешний LLM использует RAG как источник контекста** (классический RAG-паттерн:
   вопрос → `/search` → контекст в промпт → генерация). Подходит для Ollama,
   LM Studio и любого OpenAI-compatible API/шлюза.
2. **Нативный MCP-клиент** (Claude, Codex, OpenCode и др.) подключается к
   MCP-серверу RAG и вызывает поиск инструментом.

## Архитектура

```
[LLM-приложение] --(1) POST /search {query}--> [RAG API]
                  <--(2) results (text, path, repo, score)--
[LLM-приложение] --(3) prompt + context ------> [Ollama / LM Studio / OpenAI-compatible]
                  <--(4) ответ------------------
```

Все вызовы API — с заголовком `x-api-key` (ключ живёт на сервере, в браузер
никогда не уходит). Ответ поиска: массив `results`, у каждого хита — `text`,
`path`, `repo`, `title`, `url`, `score`, `rank`, `source`, `kind`, `tokens`.

## Быстрый старт (Python SDK)

```bash
pip install ./sdk/python
```

```python
from rag_client import RagClient

client = RagClient("http://127.0.0.1:8080", api_key="<RAG_API_KEYS>")
resp = client.search("как настраивается резервное копирование", top_k=5)
for hit in resp["results"]:
    print(hit["repo"], hit["path"], round(hit["score"], 3))
```

Полное описание SDK — [`sdk/python/README.md`](../sdk/python/README.md),
TypeScript-вариант — [`sdk/typescript/`](../sdk/typescript/).

## Ollama

Локальный пример «вопрос-ответ по проиндексированным репозиториям»
(только stdlib, без зависимостей):

```python
import json
import urllib.request

OLLAMA = "http://127.0.0.1:11434"
RAG = "http://127.0.0.1:8080"
API_KEY = "<RAG_API_KEYS>"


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
        "messages": [
            {"role": "system", "content": (
                "Отвечай по контексту ниже. Если ответа в контексте нет — "
                "скажи об этом и не выдумывай. Ссылайся на пути файлов.")},
            {"role": "user", "content": f"Контекст:\n{context}\n\nВопрос: {question}"},
        ],
    }).encode()
    req = urllib.request.Request(OLLAMA + "/api/chat", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode())["message"]["content"]


print(ask("как устроено восстановление из бэкапа?"))
```

Ollama также поддерживает **tool calling**: объявите функцию `rag_search` с
тем же телом JSON-запроса и отдайте её модели через поле `tools` запроса
`/api/chat` — модель сама решит, когда искать.

## LM Studio и OpenAI-compatible API

LM Studio поднимает OpenAI-совместимый сервер (по умолчанию
`http://127.0.0.1:1234/v1`). Тот же паттерн работает с любым
OpenAI-compatible шлюзом (vLLM, llama.cpp server, облачные провайдеры):
эндпоинт `/v1/chat/completions`, модель и контекст собираются на стороне
приложения.

```python
import json
import urllib.request

LLM = "http://127.0.0.1:1234/v1/chat/completions"   # LM Studio или любой gateway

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

### Tool calling (OpenAI-совместимый вариант)

Объявите модели инструмент поиска и верните ей результаты в
`tool`-сообщении:

```python
TOOLS = [{
    "type": "function",
    "function": {
        "name": "rag_search",
        "description": "Поиск по проиндексированным репозиториям и документам",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Поисковый запрос"},
                "top_k": {"type": "integer", "default": 5},
            },
            "required": ["query"],
        },
    },
}]
```

Когда модель возвращает `tool_calls` с именем `rag_search`, выполните
`rag_search(query, top_k)` (функция из примера выше) и отправьте результат
следующим сообщением с `role: "tool"`.

## MCP (нативная интеграция)

MCP-сервер RAG (`rag-mcp`, порт 8081, streamable HTTP `/mcp`) предоставляет
11 инструментов (поиск по коду, задачам трекера, тест-кейсам, документам и
логам, обзор репозиториев, источников и баз знаний, состояние индекса и
свежесть источников), 2 ресурса и 2 промпта; полный список и примеры —
в [MCP.md](MCP.md), набор инструментов настраивается переменной
`RAG_MCP_TOOLS` ([CONFIGURATION.md](CONFIGURATION.md)).
Любой MCP-клиент (Claude Desktop, Codex, OpenCode, Cursor) может подключиться:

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

В отличие от «внешнего LLM» из разделов выше, MCP-клиент получает не просто
контекст, а возможность искать несколько раз за задачу — модель сама
формулирует запросы.

## Безопасность

- `x-api-key` и токены внешних источников живут только на сервере
  (`.env`); клиентское приложение получает их по доверенному каналу.
- MCP-эндпоинт и API не публикуйте в интернет без reverse proxy с
  аутентификацией (на стенде — Tailscale/loopback).
- Поисковые запросы в журнале событий очищаются от секретоподобных значений
  (`events.preview`) — но ключ всё равно не передавайте в URL-параметрах.