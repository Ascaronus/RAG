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

# convenience-метод: только список хитов, без обвязки ответа
hits = client.search_texts("как индексатор переживает сбой цикла?", top_k=5)
print(len(hits))

# остальные эндпоинты
print(client.health())
print(client.status())
print(client.metrics())

# сырой Prometheus-текст: те же числа, что и в /metrics,
# в формате text exposition (для scraping'а Prometheus)
print(client.metrics_prometheus())
```

Фильтры (по образцу `docs/AGENTS.md`):

```python
client.search("pagination", filters={"source": "youtrack"})
client.search("config", filters={"repo": "your-org/app", "path_prefix": "src/"})
# базы знаний: сопоставление (RAG_KB_MAP) настраивается на сервере,
# клиент только фильтрует по имени базы
client.search("deploy", filters={"kb": "team-a"})
```

Провайдеры поиска (внешние RAG-движки настраиваются на сервере планом
`RAG_RETRIEVAL_PROVIDERS`; подробности — `docs/RETRIEVAL.md`):

```python
# явный выбор провайдеров: встроенный пайплайн и/или внешний движок
resp = client.search("как устроен реранкинг", providers=["local", "txtai"])
# многорежимный ответ несёт секцию providers (маршрутизация) и поля
# provider/sources/version у хитов; без providers — default-выборка плана
print(resp.get("providers", {}))
for hit in resp["results"]:
    print(hit.get("provider"), hit.get("sources"))

# реестр провайдеров: возможности, состояние breaker, статистика
# (check=True добавляет зонд доступности к каждому провайдеру)
print(client.retrieval_providers(check=True))
```

Память агента (сохранённый опыт, уроки). Эндпоинты `/lessons*` работают,
если на сервере включена функция (`RAG_LESSONS_ENABLED=1`). Запись создаёт
черновик; в поиск уроки попадают только после явного подтверждения:

```python
# сохранить урок; event_id делает повторный save идемпотентным
saved = client.save_lesson(
    "индексация залипает на большом репозитории",
    "sync_all не завершается за час на репозитории с 100k файлов",
    "ограничить размер партии и увеличить интервал синхронизации",
    tags=["indexer", "performance"],
    evidence=["https://example.com/incidents/42"],
    event_id="task-123-retry",
)
print(saved["id"], saved["status"], saved["created"])

# поиск уроков (по умолчанию — только подтверждённые)
for lesson in client.search_lessons("индексация залипает")["results"]:
    print(lesson["rank"], lesson["title"], lesson["status"])

# новая ревизия черновика, подтверждение и отзыв
client.update_lesson(saved["id"], solution="...")
client.confirm_lesson(saved["id"])
client.invalidate_lesson(saved["id"], status="stale", reason="устарело")
```

Тексты уроков — недоверенный ввод: RAG не проверяет и не выполняет их;
секреты в уроки писать нельзя (это обязанность клиента-автора).

Ошибки: `RagError(status, detail)` — HTTP-код и текст ответа API.

`search_texts()` — тот же `POST /search`, но возвращает только список хитов
(`list[dict]`), без обвязочных полей `tokens`, `budget` и остальных.
`metrics_prometheus()` возвращает сырой текст в формате Prometheus (те же
числа, что и `metrics()`), поэтому `json.loads()` к нему применять не нужно.