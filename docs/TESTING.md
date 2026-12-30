[← Документация](README.md)

# Тестирование: автотесты, бенчмарки, оценка качества

Три уровня проверки качества RAG: pytest-набор в `tests/` (чистая логика и
контракты, без живого стенда), бенчмарки в `bench/` (пропускная способность
индексации и латентность поиска) и оценка качества retrieval в `eval/`
(golden set, recall@k, MRR). Настройка окружения разработки — в
[DEVELOPMENT.md](DEVELOPMENT.md); правила вкладу — в
[`../CONTRIBUTING.md`](../CONTRIBUTING.md).

## Автотесты

### Запуск

Из корня репозитория (установка зависимостей — `pip install -e ".[dev]"`,
подробности в [DEVELOPMENT.md](DEVELOPMENT.md)):

```bash
python -m pytest tests/        # или просто pytest: testpaths = ["tests"], addopts = "-q"
```

Конфигурация — в [`../pyproject.toml`](../pyproject.toml): `testpaths =
["tests"]`, `addopts = "-q"`, объявлен маркер `live`.

### Что покрывают тесты

В `tests/` — **135 файлов** `test_*.py` (+ `conftest.py` с фикстурами: dummy
`RAG_API_KEYS`, `RAG_WEB_SESSION_SECRET`, пользователи панели для тестов
входа). Тесты покрывают чистую логику без живого Qdrant и модели
эмбеддингов. Группы файлов:

| Область | Файлы |
|---|---|
| HTTP-контракт API, e2e | `test_api.py` (проверка ключа и валидация, без Qdrant и модели), `test_documents_api.py` (документная поверхность: `/documents`, `/documents/list` — инвентарь с агрегацией чанков/токенов, пагинацией offset/limit, фильтрами build_filter и history-скоупом, `/documents/related`; скоупы ключа, tenant fan-out, 401/403/400/502), `test_e2e_smoke.py` (полный HTTP-стек поверх фейкового хранилища), `test_e2e_live.py` (живой стенд, маркер `live`) |
| чанкинг | `test_chunking.py` (окна, границы строк, point ids, фильтр индексируемости), `test_chunking_adaptive.py` (смещение границы под токен-бюджет) |
| секреты | `test_secrets.py` (вырезание и маскирование значений) |
| ACL: именованные ключи и скоупы | `test_acl.py` (разбор и валидация acl.json, хелперы скоупов, поле `rights` и `check_right`), `test_acl_keys_web.py` (e2e CRUD ключей из панели: генерация и маскирование секрета), `test_acl_store_reload.py` (горячая перезагрузка acl.json без рестарта, битый файл не роняет api) |
| память агентов (Lessons Learned) | `test_lessons.py` (ядро `rag/lessons.py`: schema и валидация записей, жизненный цикл draft/confirmed/stale/revoked, TTL, идемпотентность по `event_id`, дедуп по хешу и `possible_duplicates`, in-process BM25, видимость по скоупам принципала, атомарное файловое хранилище с `.bak`), `test_lessons_api.py` (REST-контракт `/lessons*`: права `rights` (403), скоупы `kb`/`repo` (автопростановка, 400 «explicit kb/repo required», `found:false` вместо 404), неизменяемость confirmed (409), повторная проверка секретов при save/update (400 с именами полей), очередь противоречий `/lessons/contradictions` и журнал `lesson_contradictions`, обратная связь `/lessons/feedback` без мутации записи и журнал `lesson_reuse` (заметка и имя агента скраблены в журнале), dense-индексация при confirm и удаление при invalidate, деградация dense, токен-бюджет, секция `lessons` в `/status` (счётчики скоупованы по принципалу), квоты, startup fail-fast и reconcile, 404 при выключенной фиче), `test_lessons_mcp.py` (регистрация 6 инструментов, аннотации, payload-сборка прокси, рендер и маркировка недоверенного контента `search_lessons`, валидация outcome до вызова API у `report_lesson_feedback`, методы SDK Python), `test_lessons_collector.py` (клиентский коллектор `sdk/python/rag_lessons_collector.py`: schema v1 и allowlist полей, детерминированная скрабка секретов и e-mail, ограниченная персистентная очередь с TTL/backoff/exhausted и перезапуском (TTL вычищается и при flush — рантайм, а не только загрузка), доставка вне lock'а (claim → send → commit с повторной проверкой под lock'ом: заблокированный `save_lesson` не блокирует `stats()`/`record()` других потоков, события не теряются и не дублируются), гарантия «ни один метод не бросает», `recall`/`report` (report скрабит note и agent перед отправкой), тело `report_lesson_feedback` у `RagClient` — сеть не трогается, фейковые клиенты), `test_lessons_mcp_client.py` (MCP-клиент `sdk/python/rag_mcp_client.py`: ленивый initialize-хендшейк, framing tools/call, маппинг аргументов save_lesson (списки tags/evidence → одна строка через запятую), извлечение id/status из rendered-ответов и разворачивание structuredContent, парсинг SSE и plain-JSON, JSON-RPC-ошибки и isError, восстановление stale-сессии (400/404 → ровно один re-initialize + retry, без цикла), Bearer только при заданном ключе, ключ не попадает в текст исключений и stdout — транспорт застаблен, сеть не трогается), `test_lessons_bridge.py` (CLI-агностичный мост `sdk/python/rag_lessons_bridge.py`: opt-in (выключен → клиент не строится, вывода нет), happy path task_end со статус-JSON и lesson ids, сквозная скрабка секрета и e-mail (только `[REDACTED]` в доставленной нагрузке и в файле очереди), идемпотентность дубликатов между запусками, восстановление после сбоя доставки, `--force` без task_end, разбор stdin (объект/массив/`{"events": [...]}`), `--task-id`, `--quiet`, `--no-queue`, путь очереди по умолчанию, `--event-file` — фейковый клиент, сеть не трогается), `test_lessons_hook.py` (адаптер-хук `examples/agent-lessons/rag_hook.py`: преобразование данных для Claude Code, Codex, Gemini и других клиентов (формат event_id, распознавание ошибок Bash, стабильность ключа Gemini при повторной обработке события, сохранение суффикса типа события при длинном task_id, передача данных без преобразований и обработка повреждённых данных) и поведение main() (при отключённой функции дочерние процессы не запускаются, при включённой мост вызывается ровно один раз с нужными аргументами и данными на стандартном входе, резервный вызов при SessionEnd с `--force`, сбой subprocess тих, предложение с именем встроенного инструмента вопроса CLI выходит в stdout по формату каждого CLI (проверяются `AskUserQuestion` у claude-code и `request_user_input` у codex)) — subprocess.run замонкен, сеть не трогается), `test_lessons_e2e.py` (сквозные сценарии коллектора против живого API-стека на TestClient: полный цикл ошибка→попытка→фикс→тесты, честный отрицательный результат, идемпотентность при обрыве ответа, ревизии после рестарта с подтверждённой версией, параллельная запись, write-only ключ и отсутствие confirm-поверхности у коллектора, чистота секрета в очереди/на сервере/в журнале/метриках, outage→exhaustion→recovery, disabled-режим с ручной записью, recall+feedback-луп) |
| lexical-канал | `test_lexical.py` (RRF-фьюжн, path/title bonus) |
| точные идентификаторы | `test_exact_id.py` (запрос-идентификатор поднимает точный хит выше dense-соседей, `RAG_EXACT_ID_BONUS`) |
| фильтры запроса | `test_filters.py` (фильтры → constraint Qdrant, чистая логика: shape новых ключей `space`/`title`/`url`, порядок клауз, range `updated_from`/`updated_to`, ValueError нецелых границ), `test_updated_ts.py` (матрица форматов `to_unix_ts`: epoch-разрядность, ISO-варианты, HTTP-date, datetime; условная штамповка `payload.updated_ts` в `index_document`) |
| бюджет токенов | `test_budget.py` (влезание, усечение первого чанка, skip) |
| результаты выдачи | `test_results.py` (формат хитов, дедуп один чанк на документ) |
| хранилище | `test_store.py` (контракт QdrantStore: каждый метод — один REST-вызов), `test_sqlite_store.py` (контракт и функционал SQLite-бэкенда) |
| бэкапы | `test_backup.py` (манифест sha256/size, fail-fast валидация до мутаций, маскирование секрета ACL-файла) |
| control plane | `test_control.py` (pause, triggers, rerank override, audit), `test_control_indexer.py` (пауза пропускает циклы, triggers выполняются один раз), `test_rerank_state.py` (доступность модели, память загрузки, последняя ошибка) |
| журнал событий и метрики | `test_events.py` (append/read/prune, heartbeat, превью), `test_metrics.py` (count/error rate/перцентили, null без выборок) |
| свежесть индекса | `test_freshness_api.py` (секция `sources` в `/status`), `test_freshness_state.py` (семантика attempt vs success в state) |
| веб-панель | `test_web.py` (auth, роли, маскирование журнала, control, прокси), `test_web_overview.py` (`/overview`), `test_web_connection.py` (`/connection`: агрегация, маскирование ключей), `test_web_resources.py` (GET/POST `/resources` и re-apply при старте) |
| источники данных | `test_sources_ext.py` (gitlab, jira, confluence, logs), `test_sources_youtrack.py` (гейты и пагинация YouTrack), `test_github.py` (issues/PR, пагинация, error-маппинг), `test_local_files.py` (локальные файлы, ветвление экстракторов), `test_notion.py` (страницы Notion, обход блоков, 429-retry), `test_s3.py` (бакеты, пагинация листинга, ветвление экстракторов), `test_slack.py` (каналы, группировка по дням, ratelimit-retry), `test_gdrive.py` (папки, экспорт Google-native, ветвление экстракторов) |
| универсальный REST-коннектор | `test_rest_api.py` (гейт и валидация конфигурации, все способы авторизации и пагинации, маппинг полей, условные запросы и 304-кэш, модель отказов и CLI-тест подключения — локальный stub-сервер на 127.0.0.1, полностью офлайн), `test_http_client.py` (SSRF-валидация: приватные диапазоны, metadata-адреса облаков, allowlist, DNS-пиннинг; ретраи и `Retry-After`, редиректы с повторной валидацией, общий дедлайн, кап тела ответа, маскирование секретов — точное число реальных попыток против локального сервера), `test_sync_multi.py` (мульти-экземплярная фабрика: список источников, хук `is_due()`, сохранение состояния пропущенных экземпляров) |
| распределённая индексация | `test_distributed.py` (протокол клеймов) |
| изоляция по арендаторам | `test_tenant.py` (имена коллекций tenant_*, fan-out по principal'ам, гейт ключей на старте), `test_tenant_api.py` (слияние fan-out на границе API: дедуп по id, глобальные ранги), `test_tenant_indexer.py` (маршрутизация write path, удалений и sweep по kb) |
| квоты и лимиты | `test_quotas.py` (RPM-бакет на principal, токенов в сутки, кап точек; 429 + Retry-After) |
| история коммитов | `test_history.py` (инкрементальный добор коммитов и веток через фейковый git, retention, force-push) |
| дедупликация | `test_dedup.py` (отпечаток, поиск оригинала, интеграция с sync) |
| расписание | `test_schedule.py` (арифметика окна, разрешение интервала) |
| embedding-модели | `test_embed_models.py` (парсинг `RAG_EMBED_MODELS`, дефолты, `ModelPlan`), `test_multi_model_indexing.py` (мультизапись по коллекциям плана, проверка размерности на запись, порядок «все эмбеддинги до записи», fan-out удалений и sweep, история в коллекции дефолтной записи, байт-совместимость дефолта), `test_multi_model_search.py` (маршрутизация `model`/`models`, слияние fan-out, валидация 400, кэш по моделям, секция `/status` `embed_models`) |
| базы знаний, граф, расширение запросов | `test_kb.py` (`RAG_KB_MAP`, разрешение kb), `test_graph.py` (граф связей файлов), `test_query_expansion.py` (словарное расширение) |
| кэш запросов | `test_search_cache.py` (`RAG_SEARCH_CACHE_TTL`, поля журнала токен-экономии) |
| уведомления | `test_notify.py` (webhook-доставка, ретраи) |
| MCP-сервер | `test_mcp_auth.py` (извлечение ключа клиента, ClientKeyMiddleware, канальность без импорта SDK), `test_mcp_server.py` (проводка ключа клиента и канала в заголовки API, stdio fail-fast), `test_mcp_tools.py` (все 20 tools через протокол MCP: payload и пресеты фильтров, прямые `@mcp.tool`/`ToolAnnotations`, индивидуальные `title` и явные hint, inputSchema, рендер и пустые результаты, `RAG_MCP_TOOLS` — парсер/fail-fast/подмножество через reload модуля, ресурсы `rag://status`/`rag://sources`, промпты), `test_mcp_tools_control.py` (динамическое сужение через `mcp_tools.json`, запрет расширения baseline, блокировка disabled `tools/call` до backend, неизменность resources/prompts и прямых Python-вызовов) |
| OCR | `test_ocr.py` (клиент внешнего OCR-эндпоинта, постраничный OCR-fallback PDF), `test_ocr_service.py` (локальный sidecar `rag/ocr/`: пайплайн `recognize()` на фейковом движке, HTTP-контракт `/ocr` и `/health`, 400/413/503, согласованность multipart-тела с клиентом) |
| экстракторы | `test_extractors_metadata.py` (канонические ключи метаданных и нормализация дат), `test_extractors_pdf.py` (маркеры страниц, блок метаданных, постраничный OCR на fake pypdf), `test_extractors_odf.py`, `test_extractors_rtf.py`, `test_extractors_epub.py` (фикстуры ODF/RTF/EPUB собираются в памяти, чистая stdlib), `test_extractors_office.py` (реальные python-docx/openpyxl/python-pptx — входят в dev extras; формулы Excel, OCR встроенных изображений DOCX), `test_extractors_images.py` (маршрутизация в OCR, детерминированный пропуск без эндпоинта) |
| провайдеры | `test_providers_registry.py` (реестр и иерархия ошибок), `test_providers_embeddings.py` (фейковый транспорт: payload, батчи, размерность, отсутствие утечки ключа), `test_providers_rerank.py` (адаптер и ленивый импорт), `test_providers_processors.py` (кастомные хуки в диспетче `extract()`) |
| провайдеры поиска | `test_retrieval_config.py` (строгий парсер плана: приоритет control > env > default, битый план — откат с диагностикой, валидация записей и политик), `test_retrieval_orchestrator.py` (маршрутизация: fan-out под общим дедлайном, ACL-гейт до вызова, breaker, partial/all-failed, дедуп слияния по URL и тексту между разными провайдерами, устойчивость diagnostics к битому провайдеру), `test_search_multi.py` (многорежим `POST /search`: выборка провайдеров и 400/422, форма хитов `provider`/`sources`/`version`, слитый RRF-балл, байт-совместимость одиночного режима) |
| тюнинг и бенчмарки | `test_tuning.py` (`rag.tuning`: grid, evaluation, selection, report, CLI), `test_bench.py` (смоук-тесты логики `bench/`) |
| версионирование | `test_version.py` (согласованность `VERSION`, `rag.__version__` и `appVersion` в `deploy/k8s/Chart.yaml`) |

Для MCP отдельно проверяются сырые `tools/list`, `resources/list` и
`prompts/list` для stdio и Streamable HTTP: `tools/list` совпадает с env
baseline, а `resources/list` и `prompts/list` остаются полными и не
фильтруются.

Живая проверка универсального REST-коннектора — mock-сервер
`examples/rest-api/mock_server.py` (четыре эндпоинта, все способы пагинации,
демо-авторизация) и безопасный тест подключения
`python -m rag.indexer.sources.rest_api --config <путь>` (только первая
страница, маскированный отчёт, exit-код 0/1). Подробности —
[`examples/rest-api/README.md`](../examples/rest-api/README.md).

Точное число тестовых функций здесь не фиксируется: оно меняется вместе с
кодом и снимается прогоном `pytest`. Историческая справка: архивный
справочник (`.archive-v3/docs/TECHNICAL.ru.md`) на момент архивации насчитывал
530 тестов в своих 38 файлах.

### Маркер `live`: тесты против живого стенда

`tests/test_e2e_live.py` ходит в реально развёрнутый стек (API + Qdrant +
индекс) и поэтому **пропускается по умолчанию**: запускается только когда в
окружении задан `RAG_LIVE_BASE_URL`.

```bash
RAG_LIVE_BASE_URL=http://127.0.0.1:8080 pytest -m live
```

Переменные: `RAG_LIVE_BASE_URL` (включение), `RAG_LIVE_API_KEY`
(опционально, заголовок `x-api-key`), `RAG_LIVE_QUERY` (текст поискового
запроса, дефолт `config`). Безопасность: только read-only трафик — один
`GET /health`, один `POST /search`, один `POST /status`; индекс не
мутируется. В CI живые тесты не выполняются.

## Бенчмарки (`bench/`)

Два скрипта для замеров на слабом железе и в CI; оба работают в двух
режимах: `--fake` (по умолчанию — детерминированные хэш-эмбеддинги, без
внешних пакетов) и `--real` (эмбеддинги через fastembed). Подробности и
формат результата — в [`../bench/README.md`](../bench/README.md).

### `bench/bench_index.py` — скорость индексации

Замеряет CPU-часть write path (текст файла → чанки → эмбеддинги, батчи по 8 —
тот же паттерн, что в `rag/indexer/indexing.py`). Запись в Qdrant
намеренно отсутствует: сетевая и дисковая часть пути в замеры не входит.
Метрики: files/sec, chunks/sec, embeddings/sec, число ошибок.

```bash
python -m bench.bench_index --fake --files 20             # CI / слабое железо
python -m bench.bench_index --fake --files 100 --out idx.json
python -m bench.bench_index --real --files 100            # эталонный прогон (нужен fastembed)
```

Флаги: `--files N` (синтетические файлы, дефолт 50), `--repo-size N` (размер
корпуса в КБ, дефолт 512), `--seed N` (дефолт 20261210), `--out`. Поле
`chunker` в результате показывает, использовался ли production-чанкер
(`rag.chunking`, требует tiktoken) или stdlib-фолбэк — числа фолбэка не
сравнимы с production напрямую.

### `bench/bench_search.py` — латентность и качество поиска

Самодостаточный пайплайн, повторяющий порядок стадий
`rag/api/services/search.py` (эмбеддинг запроса → dense-косинус по корпусу →
дедуп по документу → токен-бюджет → top_k) по in-memory store из
синтетического корпуса. Метрики латентности: min/p50/p95/mean/max мс
(nearest-rank перцентили). Если golden set найден — дополнительно
recall@1/3/5/top_k, MRR и miss по тем же формулам, что в `eval/gs_eval.py`.

```bash
python -m bench.bench_search --fake --iterations 5
python -m bench.bench_search --real --queries-file eval/golden-set.json
```

Флаги: `--queries-file` (golden set; без файла латентность меряется на
сгенерированных запросах, quality-блок пропускается), `--iterations N`
(дефолт 3), `--corpus-files N` (дефолт 120), `--top-k K` (дефолт 5),
`--seed N`, `--out`.

### `bench/common.py` — общая логика

Генерация детерминированного синтетического корпуса, хэш-эмбеддинги
(`fake_embed`), загрузка production-чанкера или stdlib-фолбэка, загрузка
реальной модели (`get_real_model`). Прямой точкой входа не является.

Ограничения (полностью — в `bench/README.md`): fake-режим меряет только
CPU-часть; даже `--real` не трогает живой Qdrant и сеть; синтетический
корпус не равен реальному — абсолютные числа сопоставимы только между
прогонами одного seed/режима. Для эталонной end-to-end латентности и
качества по живому индексу используйте `eval/gs_eval.py` против API.

## Оценка качества поиска (`eval/`)

Репозиторий retrieval-only: наружу отдаются фрагменты, а не ответы. Качество
измеряется как **попадание нужного источника в выдачу**. Методика, таблицы
замеров и правила состава набора — в [`../eval/README.md`](../eval/README.md);
история решений — в [`../CHANGE-PLAN.md`](../CHANGE-PLAN.md).

### Golden set

- Текущий размер — **234 кейса** (расширен с исходных 48; промежуточный набор
  172 сохранён для сопоставления с историей); покрытие
  git/QA, YouTrack, Kiwi, вложения, web; языки ru/en/sr.
- Файл `golden-set.json` **в git не хранится**: кейсы построены на структуре
  приватных репозиториев и трекеров и сами являются фрагментами индексируемого
  содержимого. Актуальный файл лежит на стенде; путь задаётся `GS_SET`
  (дефолт — `golden-set.json` рядом со скриптом).
- Метрики: `recall@1/3/5/top_k` (нужный источник на позиции ≤ k), `MRR`
  (средняя 1/позиция первого попадания), `miss` (промахи внутри top_k).
- `top_k` замера по умолчанию 5 — сознательно глубже рабочего значения (3):
  так видно разницу между dense и hybrid до того, как жёсткий бюджет её срежёт.

Формат кейса:

```json
{
  "id": "G-07",
  "query": "password reset link expired handling",
  "lang": "en",
  "source": "git",
  "expect": ["backend/src/api/example-route.ts"]
}
```

### `eval/gs_eval.py` — основной харнес

Прогоняет каждый кейс через `POST /search` живого API и считает метрики.
Один прогон = один режим:

```bash
export RAG_KEY=<ключ из .env>
python3 gs_eval.py                              # режим по умолчанию API
GS_HYBRID=1 python3 gs_eval.py                  # hybrid явно
GS_TOPK=3 GS_BUDGET=2048 python3 gs_eval.py     # рабочий бюджет вместо широкого
```

Переменные окружения:

| Переменная | Дефолт | Назначение |
|---|---|---|
| `RAG_BASE` | `http://127.0.0.1:8080` | адрес API |
| `RAG_KEY` | пусто | ключ из `RAG_API_KEYS`, наружу не печатается |
| `GS_SET` | `golden-set.json` рядом со скриптом | путь к набору кейсов |
| `GS_TOPK` | 5 | глубина выдачи замера |
| `GS_BUDGET` | 6000 | бюджет токенов замера |
| `GS_HYBRID` | пусто | пусто — режим по умолчанию API; `0`/`1` — явно dense/hybrid |
| `GS_STRICT` | 0 | `1` — засчитывать только точное совпадение ожидаемого документа |
| `GS_DUMP` | 0 | `1` — печатать полную выдачу по каждому кейсу (разбор промахов) |
| `GS_VERBOSE` | 1 | `0` — только итоговые метрики |
| `GS_OUT` | пусто | путь для машиночитаемого результата |

Сравнение ожиданий — по идентичности документа (точный путь, суффикс пути,
фолбэк по source/URL); `GS_STRICT=1` отключает фолбэки.

### `eval/gs_diag.py` — диагностика промахов

Отвечает на вопрос «почему не попал»: один раз поднимает dense- и lex-пулы
прямо из Qdrant и пересобирает ранжирование в памяти, шаг в шагом повторяя
`rag/api/services/search.py` (pool → merge по id чанка → RRF → бонус пути →
sort → дедуп по документу → бюджет). Выдача: метрики по каждому режиму,
классы промаха (`в выдаче` / `ниже top_k, но в окне дедупа` / `выбит из окна
дедупа` / `нет в пуле`), потолок метрики при текущем окне и доля чанков,
отброшенных бюджетом. Кэш пулов — `TUNE_CACHE`; остальные переменные:
`GS_SET`, `DIAG_TOPK`, `DIAG_BUDGET`, `DIAG_OUT`.

### `eval/cmp_live.py` — сверка офлайн-модели с живым API

Офлайн-симуляция (`gs_diag.py`) может использоваться для отбора кандидатов
только после сверки с живым `/search`: `cmp_live.py` прогоняет каждый кейс
двумя способами — `POST /search` и ранжирование в памяти — и требует
совпадения списка id по позициям. Историческая точка совпадения 48/48
относилась к исходному набору из 48 кейсов; после роста коллекции у
офлайн-модели находились расхождения с живым API, поэтому актуальное
совпадение нужно мерить заново, а не ориентироваться на 48/48. Переменные:
`RAG_BASE`, `RAG_KEY`, `GS_SET`, `DIAG_TOPK`, `DIAG_BUDGET`, `TUNE_CACHE`,
`CMP_OUT`.

### Запуск внутри контейнера индексатора

Харнесы работают по HTTP-контракту API, поэтому на стенде их удобно
запускать внутри контейнера индексатора, где есть сеть до API (оттуда
`http://api:8080`, а дефолтный `RAG_BASE=http://127.0.0.1:8080` не работает —
задайте явно):

```bash
docker cp eval/gs_eval.py rag-indexer:/tmp/gs_eval.py
docker cp eval/golden-set.json rag-indexer:/tmp/golden-set.json   # файл с стенда
docker exec -e RAG_BASE=http://api:8080 \
  -e RAG_KEY="$(grep -m1 '^RAG_API_KEYS=' .env | cut -d= -f2 | cut -d, -f1)" \
  -e GS_SET=/tmp/golden-set.json rag-indexer python3 /tmp/gs_eval.py
```

Ключ наружу не печатается. Аналогично копируются `gs_diag.py` и `cmp_live.py`
(команды — в `eval/README.md`).

Конкретные значения MRR/recall здесь не приводятся: они зависят от состояния
корпуса и замеров; актуальная база метрик — в `eval/README.md` и
`CHANGE-PLAN.md`. Перед прогоном набор сверяется по md5 с эталоном:
расхождения метрик между прогонами почти всегда объясняются устаревшей
копией набора, а не кодом.

Смежный инструмент — офлайн-тюнинг `python -m rag.tuning` (grid/evaluation/
selection по golden set; см. [DEVELOPMENT.md](DEVELOPMENT.md) и
`test_tuning.py`).

## CI и релизный конвейер

### [`../.github/workflows/ci.yml`](../.github/workflows/ci.yml)

Запускается на push в `main` и на каждый pull request. Два job:

- **test**: ubuntu-latest, Python 3.12, `pip install -e ".[dev]"`, затем
  `pytest` (живые тесты под маркером `live` без `RAG_LIVE_BASE_URL`
  пропускаются);
- **docker** (матрица `api`, `indexer`, `mcp`, `web`, без fail-fast):
  `docker build -f docker/<service>.Dockerfile` из корня контекста — сломанный
  Dockerfile или отсутствующий пакетный файл падает здесь, а не на стенде.

### Релиз и публикация образов

Оба workflow срабатывают на теги версий `v*`:

- [`../.github/workflows/release.yml`](../.github/workflows/release.yml):
  `scripts/package.sh` собирает tar- и deb-пакеты, GitHub Release создаётся
  (или дополняется) с этими артефактами;
- [`../.github/workflows/publish.yml`](../.github/workflows/publish.yml):
  четыре образа сервисов собираются и пушатся в GHCR
  (`ghcr.io/<owner>/rag-<service>`), теги — версия (`v0.8.3a15` → `0.8.3a15`) и
  `latest`.

## Как добавить тесты и кейсы оценки

- Новый тест — файл `tests/test_<тема>.py`; правила вкладу и требование
  «тесты должны проходить» — в [`../CONTRIBUTING.md`](../CONTRIBUTING.md).
  Для pure-логики живые зависимости не нужны; e2e-смоук поверх фейкового
  хранилища — образец `test_e2e_smoke.py`.
- Новые кейсы golden set — по правилам из `eval/README.md`: формулировка как
  вопрос пользователя, разные языки запросов, терминологические кейсы, без
  заведомо неверных ожиданий (иначе цифры молча деградируют). Набор
  приватный: изменения живут на стенде, в git не выносятся.

## Связанные документы

- [DEVELOPMENT.md](DEVELOPMENT.md) — структура репозитория, установка зависимостей
- [CONFIGURATION.md](CONFIGURATION.md) — переменные окружения сервисов
- [API.md](API.md) — HTTP-контракт `/search`, `/status`, `/metrics`
- [SEARCH.md](SEARCH.md) — поисковый пайплайн, который замеряет eval
- [RETRIEVAL.md](RETRIEVAL.md) — универсальный интерфейс провайдеров поиска
- [INDEXING.md](INDEXING.md) — индексация, которую замеряет bench_index
- [WEB-PANEL.md](WEB-PANEL.md) — что тестируют тесты панели
- Корень: [`../tests/`](../tests/), [`../eval/`](../eval/),
  [`../bench/`](../bench/), [`../.github/workflows/ci.yml`](../.github/workflows/ci.yml),
  [`../pyproject.toml`](../pyproject.toml),
  [`../CHANGE-PLAN.md`](../CHANGE-PLAN.md),
  [`../CONTRIBUTING.md`](../CONTRIBUTING.md)