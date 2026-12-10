# RAG Python SDK

Минимальный клиент HTTP API RAG — только стандартная библиотека Python
(никаких зависимостей). Один файл `rag_client.py`.

## Установка

```bash
pip install ./sdk/python
# или просто скопируйте rag_client.py в свой проект
```

## Использование

```python
from rag_client import RagClient, RagError

client = RagClient("http://127.0.0.1:8080", api_key="...")

resp = client.search("как индексатор переживает сбой цикла?", top_k=5)
for hit in resp["results"]:
    print(hit["rank"], hit["repo"], hit["path"], hit["score"])
    print(hit["text"][:200])

print("tokens:", resp["tokens"], "/", resp["budget"])

# остальные эндпоинты
print(client.health())
print(client.status())
print(client.metrics())
```

Фильтры (по образцу `docs/AGENTS.md`):

```python
client.search("pagination", filters={"source": "youtrack"})
client.search("config", filters={"repo": "your-org/app", "path_prefix": "src/"})
# базы знаний: сопоставление (RAG_KB_MAP) настраивается на сервере,
# клиент только фильтрует по имени базы
client.search("deploy", filters={"kb": "team-a"})
```

Ошибки: `RagError(status, detail)` — HTTP-код и текст ответа API.