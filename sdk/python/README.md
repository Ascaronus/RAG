# RAG Python SDK

Минимальный клиент HTTP API RAG — только стандартная библиотека Python
(никаких зависимостей). Модули: `rag_client.py` (клиент API),
`rag_lessons_collector.py` (автоматический сбор опыта),
`rag_mcp_client.py` (MCP streamable-HTTP клиент инструментов памяти)
и `rag_lessons_bridge.py` (CLI-агностичный мост: события задачи →
черновик урока).

## Установка

```bash
pip install ./sdk/python
# или просто скопируйте нужные модули в свой проект (rag_client.py,
# rag_lessons_collector.py, rag_mcp_client.py, rag_lessons_bridge.py)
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

## Автоматический сбор опыта (коллектор)

`rag_lessons_collector.py` — модуль на стороне внешнего агента. После
завершения задачи он автоматически собирает из событий агента черновик урока
и отправляет его через `save_lesson`: ручное заполнение не нужно, LLM не
используется — сборка детерминированная (фиксированные правила по полям
событий, одинаковые события всегда дают одинаковый урок). Коллектор
**выключен по умолчанию**: включается отдельно от самой функции памяти
(`RAG_LESSONS_ENABLED` на сервере).

```python
from rag_client import RagClient
from rag_lessons_collector import LessonCollector

collector = LessonCollector(
    RagClient("http://127.0.0.1:8080", api_key="..."),
    kb="team-a", repo="org/app",
    enabled=True,                                     # или RAG_LESSONS_COLLECTOR_ENABLED=1
    queue_path="/var/lib/agent/lessons-queue.json",   # или RAG_LESSONS_QUEUE
)

# события по ходу задачи (схема v1, см. таблицу ниже)
collector.record({"event_id": "t42-fail", "kind": "task_failure",
                  "task_id": "task-42", "error": "lock timeout on retry"})
collector.record({"event_id": "t42-fix", "kind": "fix",
                  "task_id": "task-42", "fix": "retry with exponential backoff"})
collector.record({"event_id": "t42-test", "kind": "test_run",
                  "task_id": "task-42", "run_id": "run-1",
                  "tests_before": "12 failed", "tests_after": "0 failed",
                  "passed": True})
collector.record({"event_id": "t42-end", "kind": "task_end",
                  "task_id": "task-42", "outcome": "success",
                  "title": "Fix lock timeout on retry"})

# завершённые задачи доставляются автоматически (record вызывает flush);
# close() = финальный flush + сохранение очереди на диск
with collector:
    pass
print(collector.stats())
```

`record()` возвращает `(True, "accepted")` или `(False, причина)`; причины —
точные строки: `collector disabled`, `unknown field: X`, `missing required
field: X`, `invalid kind: X`, `invalid event_id`, `invalid task_id`,
`invalid field: X`, `no useful data`, `event too large`, `duplicate event`,
`internal error: ...`.

### Параметры конструктора

| Параметр | По умолчанию | Описание |
| --- | --- | --- |
| `client` | — | Объект с `save_lesson(**kwargs)` и `search_lessons(query, **kwargs)`; подходит `RagClient` (коллектор его не импортирует) |
| `kb`, `repo` | `None` | Область доступа уроков: передаётся в `save_lesson` и `recall()` |
| `author` | `""` | Автор черновика урока (до 300 символов) |
| `source` | `"agent-collector/v1"` | Источник урока (до 300 символов) |
| `enabled` | `None` (выкл.) | Явный флаг приоритетнее `RAG_LESSONS_COLLECTOR_ENABLED` (truthy: 1/true/yes/on) |
| `queue_path` | `None` (только память) | Файл очереди: переживает перезапуски клиента. Без него — `RAG_LESSONS_QUEUE`, иначе очередь только в памяти |
| `max_events` | `500` | Ограничение очереди: самые старые события выкидываются (`overflow_dropped`) |
| `event_ttl_seconds` | `604800` | Время жизни события в очереди (по `ts`); просроченные удаляются при загрузке и при каждой flush (`expired`) |
| `max_attempts` | `5` | Попытки доставки, после которых задача переезжает в `exhausted` |
| `retry_base_seconds`, `retry_max_seconds` | `1.0`, `60.0` | Экспоненциальный backoff между попытками (потолок задержки) |
| `ttl_seconds` | `0` | Срок жизни урока на сервере (`0` — без срока) |
| `max_tokens`, `top_k` | `2048`, `3` | Значения по умолчанию для `recall()` |

### Схема событий v1

Allowlist полей: неизвестное поле — отказ (`unknown field`). Пустое (`""`) или
`None` опциональное поле означает «поля нет». Событие крупнее 16384 байт в JSON
отклоняется (`event too large`); событие без полезных данных (`no useful data`)
— только с непустым title/goal/repro/error/action/fix/tests_before/tests_after/
passed/outcome/links/tags (сам kind полезными данными не считается).

| Поле | Тип | Лимит | Описание |
| --- | --- | --- | --- |
| `event_id` | str | 1–200 | Обязательно. Ключ идемпотентности |
| `kind` | str | — | Обязательно. Один из `task_end`, `task_failure`, `attempt`, `fix`, `test_run` |
| `task_id` | str | 1–200 | Обязательно. Ключ корреляции: все события одной задачи |
| `run_id` | str | 200 | Прогон тестов внутри задачи |
| `attempt_id` | str | 200 | Попытка внутри задачи |
| `ts` | str | 40 | ISO-8601; по умолчанию — текущее время UTC (+00:00) |
| `title` | str | 300 | Заголовок урока (у `task_end`) |
| `goal` | str | 2000 | Цель задачи |
| `repro` | str | 2000 | Шаги воспроизведения |
| `error` | str | 2000 | Текст ошибки |
| `action` | str | 2000 | Совершённое действие |
| `fix` | str | 2000 | Применённое исправление |
| `tests_before`, `tests_after` | str | 2000 | Результаты тестов до и после |
| `passed` | bool | — | Пройдены ли тесты (у `test_run`) |
| `outcome` | str | — | `success` / `error` / `unverified`; имеет смысл у `task_end` |
| `links` | list[str] | 20 × 500 | Ссылки-доказательства |
| `tags` | list[str] | 20 × 50 | Теги события |

Виды событий: `task_end` — задача завершена (outcome, title/goal);
`task_failure` — задача провалена (error); `attempt` — попытка внутри задачи
(action/error); `fix` — применённое исправление; `test_run` — прогон тестов
(run_id, tests_before/after, passed).

Корреляция: `task_id` — единица доставки (одна задача — один черновик урока);
`run_id` группирует прогоны тестов; `attempt_id` помечает попытки.

Запоздалые и повторные события: `event_id` — ключ идемпотентности, дубликат в
очереди отклоняется (`duplicate event`). Если доставленная задача получила
новые события, она отправляется повторно как НОВАЯ ревизия с другим
детерминированным `event_id` (sha256 от `kb|repo|task_id|revision`): сервер
считает одинаковый `event_id` тем же событием, поэтому повторная доставка
идемпотентна.

### Гарантии

- Ни один публичный метод не бросает исключений: внутренняя ошибка становится
  счётчиком `skipped` и текстом `last_error` в `stats()` — сбой коллектора не
  меняет результат задачи агента.
- Очередь ограниченная (`max_events`) и с временем жизни (`event_ttl_seconds`);
  TTL вычищается и при загрузке, и при каждой flush (рантайм, без рестарта
  клиента).
- Доставка выполняется ВНЕ lock'а очереди (claim → send → commit с
  повторной проверкой состояния под lock'ом): медленный или недоступный API
  не блокирует `record()`/`stats()`/`close()` других потоков; события при
  конкурентной доставке не теряются и не дублируются (идемпотентность
  покрывает и повтор после краха во время доставки).
- Сбой доставки — экспоненциальный backoff
  (`retry_base_seconds × 2^n`, потолок `retry_max_seconds`); задачи в backoff
  пропускаются, кроме `flush(force=True)`.
- Исчерпание попыток наблюдаемо (`stats()`: `exhausted`, `retries_exhausted`,
  `delivery_errors`) и безопасно повторяемо: `retry_exhausted()` возвращает
  события в очередь и сбрасывает попытки затронутых задач.
- С `queue_path` очередь переживает перезапуск клиента: запись атомарная
  (временный файл + `os.replace`), файл помечается режимом 0600 где возможно;
  битый файл — чистый старт со счётчиком `queue_reset`.

### Безопасность

- Все строковые значения скрабятся ПЕРЕД постановкой в очередь и отправкой:
  детерминированные паттерны — зеркало серверных из `rag/secrets.py`
  (форматы ключей `sk-…`, `ghp_…`, `AKIA…`, `AIza…`, JWT, `Bearer …`, DSN с
  паролем, `-u user:pass`, присваивания вида `password = значение`) плюс
  e-mail-адреса; замена — literal `[REDACTED]`. Плейсхолдеры (`changeme`,
  `<token>`, `xxx`, `your_*`, `example*`, `test*`, `dummy*`, `${VAR}` и т.п.)
  не скрабляются.
- Честное ограничение: детерминированные паттерны ловят форматы секретов и
  e-mail; прочие персональные данные и семантические секреты — обязанность
  интегратора (allowlist полей ограничивает поверхность).
- Сервер повторно проверяет входные данные и отвергает запись с секретами
  (400); файл очереди и `stats()` не содержат исходных секретов.

### Метрики

`stats()` возвращает копию счётчиков: `enabled`, `queue` (`file`/`memory`),
`queue_path`, `pending`, `exhausted`, `delivered`, `delivery_errors`,
`retries_exhausted`, `accepted`, `skipped`, `duplicates`, `expired`,
`overflow_dropped`, `queue_reset`, `recalled`, `feedback_reported`,
`last_error`.

### Переменные окружения

- `RAG_LESSONS_COLLECTOR_ENABLED` — включить автосбор при значении
  `1`/`true`/`yes`/`on` (явный `enabled` в конструкторе приоритетнее).
- `RAG_LESSONS_QUEUE` — путь к файлу очереди (используется, если `queue_path`
  не задан).

### Ручная работа и явные вызовы

При выключенном автосборе память сохраняется и работает вручную: `save_lesson`
и `search_lessons` напрямую (см. раздел «Память агента» выше).

- `recall(query)` — явный поиск подтверждённых уроков при старте похожей
  задачи (в пределах прав ключа и бюджета токенов); работает независимо от
  `enabled`, параметры `top_k`/`max_tokens` можно переопределить.
- `report(lesson_id, outcome, note=None, agent=None)` — фиксация результата
  повторного использования урока (`helpful` / `not_helpful` / `neutral`,
  `POST /lessons/feedback`); статус урока при этом НЕ меняется — сервер
  журналирует факт как аудиторский.

Тексты уроков — недоверенный ввод: RAG не проверяет и не выполняет их;
секреты в уроки писать нельзя (это обязанность клиента-автора).

Ошибки: `RagError(status, detail)` — HTTP-код и текст ответа API.

`search_texts()` — тот же `POST /search`, но возвращает только список хитов
(`list[dict]`), без обвязочных полей `tokens`, `budget` и остальных.
`metrics_prometheus()` возвращает сырой текст в формате Prometheus (те же
числа, что и `metrics()`), поэтому `json.loads()` к нему применять не нужно.
`list_documents(filters=None, limit=None, offset=None)` — постраничный
инвентарь проиндексированных документов (`POST /documents/list`): фильтры
как у поиска, `total` по всему инвентарю и `next_offset` для continuation
(`None` в конце); скоупы ключа применяются на стороне сервера, как и у
`/search`.

## Мост и MCP-клиент (доставка из CLI-агентов)

`rag_lessons_bridge.py` — CLI-агностичный мост: единая точка входа для хуков
и плагинов любых CLI-агентов (OpenCode, Claude Code, Codex, Gemini CLI, …).
Тонкие адаптеры только подают события; вся логика сбора остаётся в SDK.
Мост принимает события схемы v1 (см. таблицу выше) из `--event` /
`--event-file` / stdin — один объект, массив или `{"events": [...]}`;
`--task-id` подставляется в события без `task_id`. События проходят через
`LessonCollector` (очередь, скрабка, детерминированная сборка черновика) и
доставляются через MCP-инструмент `save_lesson` (транспорт по умолчанию) или
REST (`--transport rest`).

```bash
echo '[{"event_id": "t42-end", "kind": "task_end", "task_id": "t42",
        "title": "Fix the lock timeout", "outcome": "success"}]' |
  python sdk/python/rag_lessons_bridge.py --enabled --json
```

Гарантии моста:

- **Opt-in**: без `--enabled` / `RAG_LESSONS_COLLECTOR_ENABLED` клиент не
  строится, сетевых вызовов нет, stdout пуст (если не задан `--json`).
- **Всегда exit 0**: сбой сбора не может изменить результат задачи агента.
- **Персистентная очередь** по умолчанию `~/.rag/lessons-queue.json`
  (`RAG_LESSONS_QUEUE`; `--no-queue` — только память): короткоживущие хук-
  процессы не теряют недоставленные события.
- Статус — одна строка JSON (`--json`): только счётчики, безопасные строки
  причин коллектора, id сохранённых черновиков (`lesson_ids`) и их
  скрабленные заголовок/выдержка/область (`lessons[]` — агенту этого
  достаточно для вопроса владельцу на человеческом языке без лишних
  запросов); значения полей событий и ключ API не печатаются.
- `--force` обходит окно backoff (финальный вызов хука SessionEnd).
- `--reconcile '[{"id": ..., "title": ...}]'` — только чтение: сверка
  статусов неразрешённых черновиков с сервером (`draft` / `resolved` /
  `unknown`); режим не собирает события, ничего не пишет и не зависит от
  флага коллектора. `resolved` выставляется только при явном
  доказательстве (запись найдена и уже не `draft`), любое сомнение —
  `unknown`: повторяющееся напоминание не снимается догадкой.

Переменные окружения: `RAG_LESSONS_COLLECTOR_ENABLED`, `RAG_LESSONS_QUEUE`,
`RAG_MCP_URL` (MCP-эндпоинт, по умолчанию `http://127.0.0.1:8081/mcp`),
`RAG_API_URL` (REST-база, по умолчанию `http://127.0.0.1:8080`),
`RAG_API_KEY` (ключ для любого транспорта; не печатается).

### Решение о черновике (вопрос в сессии)

Мост доставляет черновик и возвращает его в статус-выводе (`lesson_ids`,
а также `lessons[]` с заголовком, выдержкой и областью); решение о
доставленном черновике принимает агент внутри сессии — интерактивным
вопросом владельцу встроенным средством CLI (OpenCode — question tool /
Question Dialog, Claude Code — `AskUserQuestion`, Gemini CLI — `ask_user`
и т.д.; имя инструмента конкретного CLI печатает хук в предложении,
фолбэк — структурированный вопрос в чате сессии; матрица механизмов — в
`examples/agent-lessons/README.md`). Формат вопроса закреплён: описание
урока на человеческом языке (заголовок + суть из `lessons[]`), варианты
«опубликовать / отозвать / оставить черновиком» и конкретное предложение
области сохранения (`kb`/`repo`) с дефолтом из настроек адаптера. Агент
вызывает MCP-инструменты (`confirm_lesson` / `invalidate_lesson` /
пересохранение через `save_lesson`) только с явного согласия владельца;
контракт «RAG не подтверждает опыт сам» соблюдается. Напоминание о
неразрешённом черновике повторяется при каждой сборке контекста, пока
черновик не разрешён: отметкой служат успешные `confirm_lesson` /
`invalidate_lesson` (или фиксирующая ревизия `update_lesson`, когда
владелец явно оставляет черновик), а сверку со статусом на сервере
выполняет `--reconcile` моста — id снимается только при явном
доказательстве, что запись уже не `draft`. Область доступа фиксируется в
момент сохранения: публикация с новой областью означает пересохранение
через `save_lesson` без `event_id` и подтверждение нового id. Нативных
окон нет: никакой платформозависимой части (tkinter, detached-процессы) в
поставке нет.

`rag_mcp_client.py` — MCP streamable-HTTP клиент (`McpRagClient`) только
средствами стандартной библиотеки: сессия создаётся лениво и пересоздаётся
один раз при отказе сервера 400/404 (перезапуск сервера). Методы:
`save_lesson`, `search_lessons`, `report_lesson_feedback`, а также
`call_tool(name, arguments)` для прочих инструментов (в том числе
`confirm_lesson` / `invalidate_lesson` — их подтверждение и отзыв остаются
явными операциями клиента). Мост использует этот клиент при `--transport
mcp`; клиент можно применять и самостоятельно.

Готовые адаптеры (хуки и плагин OpenCode, конфиг-сниппеты, матрица
совместимости CLI) — в [`examples/agent-lessons/`](../../examples/agent-lessons/README.md).