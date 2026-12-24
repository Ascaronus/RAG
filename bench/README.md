# Бенчмарки производительности и качества

Скрипты для замеров на слабом железе, в CI и против работающего API:

- `bench_index.py` — скорость индексации (CPU-пайплайн chunking + embedding);
- `bench_search.py` — латентность поиска (p50/p95/mean) и, при наличии golden
  set, метрики качества (recall@k / MRR);
- `bench_live.py` — живой замер производительности API: клиентская латентность
  (p50/p95/p99), QPS, ошибки, параллельная нагрузка, эффективность кэша;
- `bench_soak.py` — стабильность при длительной работе: повторные проходы
  набора запросов с дрейфом p95 и вердиктом;
- `bench_resources.py` — сэмплер CPU/RAM/диск (host или cgroup scope);
- `bench_model_compare.py` — сравнение embedding-моделей по CPU/RAM: один
  общий корпус, изолированные фазы моделей, сэмплер ресурсов на каждую.

CPU-харнесы (`bench_index`, `bench_search`, `bench_model_compare`) работают в
двух режимах:

- `--fake` (по умолчанию) — детерминированные хэш-эмбеддинги, без внешних
  пакетов (numpy/fastembed не нужны; tiktoken — опционально, есть stdlib-фолбэк
  чанкера). Режим для CI и слабого железа.
- `--real` — эмбеддинги через fastembed (`EMBED_MODEL` из `rag/config.py` для
  `bench_index`/`bench_search`; список моделей из `--models` для
  `bench_model_compare`); без установленного fastembed — понятная ошибка с
  предложением `--fake`.

Golden set в репозитории не хранится (он приватный, см. `eval/README.md`).
Бенчмарк переиспользует его формат: `{"cases": [{id, query, lang, source,
expect}]}`, путь по умолчанию — `eval/golden-set.json` (можно переопределить
`--queries-file` или env `GS_SET` у eval-харнесов). Живые харнесы
(`bench_live`, `bench_soak`) принимают тот же формат через `--queries-file`;
без файла они используют детерминированные синтетические запросы
(`bench.common.synthetic_queries`, seed фиксирован). Матчинг и формулы
recall@k/MRR повторяют `eval/gs_eval.py`: идентичность документа (точный путь,
суффикс пути, фолбэк по source/URL), nearest-rank перцентили.

## Запуск

Из корня репозитория:

```bash
# CI / слабое железо: без внешних зависимостей
python -m bench.bench_index --fake --files 20
python -m bench.bench_search --fake --iterations 5

# с сохранением результата в файл
python -m bench.bench_index --fake --files 100 --repo-size 2048 --out idx.json
python -m bench.bench_search --fake --iterations 10 --out srch.json

# эталонный прогон (нужен fastembed)
python -m bench.bench_index --real --files 100
python -m bench.bench_search --real --queries-file eval/golden-set.json

# живой замер API (нужен запущенный API; RAG_KEY читается из env и никогда
# не печатается; пустой RAG_KEY — запросы без заголовка, 401 сервера — это
# данные замера, а не сбой харнесса)
RAG_KEY=<api-key> python -m bench.bench_live --queries 50 --workers 4 --out live.json
RAG_KEY=<api-key> python -m bench.bench_live --queries-file eval/golden-set.json --cache-check --resources

# стабильность при длительной работе (раунды с паузами между ними)
RAG_KEY=<api-key> python -m bench.bench_soak --queries 50 --rounds 20 --interval 10 --out soak.json

# сэмплер CPU/RAM/диск (запускать внутри замеряемого контейнера/хоста)
python -m bench.bench_resources --seconds 120 --interval 1 --out resources.json

# сравнение моделей по CPU/RAM: fake в CI (без внешних пакетов)
python -m bench.bench_model_compare --fake --files 20 --out models.json

# эталонный прогон: real внутри контейнера индексатора с --scope cgroup
# (код харнесса копируется в контейнер -- docker cp bench/ rag/;
# подробности и методика -- в docs/BENCHMARKS.md)
python -m bench.bench_model_compare --real --scope cgroup --files 50 --out models.json

# smoke-тесты бенчмарк-логики
python -m pytest tests/test_bench.py tests/test_bench_live.py tests/test_bench_soak.py tests/test_bench_resources.py tests/test_bench_model_compare.py -q
```

Флаги `bench_index`: `--files N` (число синтетических файлов, дефолт 50),
`--repo-size N` (примерный размер корпуса в КБ, дефолт 512), `--seed N`
(детерминированная генерация, дефолт 20261210), `--out`.

Флаги `bench_search`: `--queries-file` (golden set; без файла латентность
меряется на детерминированных сгенерированных запросах, а quality-блок
пропускается с сообщением), `--iterations N` (повторы набора запросов,
дефолт 3), `--corpus-files N` (размер синтетического корпуса, дефолт 120),
`--repo-size N` (примерный размер корпуса в КБ, дефолт 512), `--top-k K`
(дефолт 5), `--seed N`, `--out`.

Флаги `bench_live`: `--queries-file` (golden set в формате eval/; без файла
— детерминированные синтетические запросы), `--queries N` (число
синтетических запросов, дефолт 20), `--iterations N` (повторы набора,
дефолт 3), `--workers W` (1 — последовательно, >1 — пул потоков; дефолт 1),
`--top-k K` (дефолт 5), `--budget N` (контекстный бюджет в токенах,
отправляется в теле как `max_tokens`; дефолт 6000), `--hybrid none|0|1`
(дефолт none — режим по умолчанию API; 0/1 — явно dense/hybrid),
`--cache-check`, `--resources`, `--out`. Env: `RAG_BASE` (дефолт
`http://127.0.0.1:8080`), `RAG_KEY`.

Флаги `bench_soak`: `--queries-file` / `--queries N`, `--rounds N` (число
проходов набора, дефолт 10), `--interval S` (пауза между раундами, дефолт 5),
`--workers W`, `--top-k K`, `--budget N`, `--resources` (сэмплинг ресурсов
на каждом раунде), `--out`.

Флаги `bench_resources`: `--interval S` (интервал сэмплирования, дефолт 1.0),
`--seconds N` (общее время замера, дефолт 60), `--scope auto|host|cgroup`
(дефолт auto), `--path P` (точка замера диска, дефолт — каталог репозитория),
`--out`.

Флаги `bench_model_compare`: `--models` (через запятую: алиасы каталога
`minilm`/`mpnet`/`e5` из `rag/model_catalog.py` или полные имена
fastembed-моделей; дефолт — все три алиаса каталога в их порядке), `--files N`
(число синтетических файлов, дефолт 20), `--repo-size N` (примерный размер
корпуса в КБ, дефолт 256), `--seed N` (детерминированная генерация, дефолт
20261210), `--interval S` (интервал сэмплирования, дефолт 1.0), `--scope
auto|host|cgroup` (дефолт auto), `--fake|--real`, `--out`. Неизвестный алиас —
понятная ошибка со списком известных; полное имя модели проходит как есть, а
его размерность меряется по первому вектору.

## Что меряется

### `bench_index` — скорость индексации

Синтетический корпус (детерминированный seed) прогоняется через путь
chunking + embedding с батчами по 8 — тот же паттерн вызова, что в
`rag/indexer/indexing.py`. Метрики: files/sec, chunks/sec,
embeddings/sec, число ошибок (один сбойный файл не прерывает прогон).

**Запись в Qdrant намеренно отсутствует**: это bench CPU-пайплайна, сетевая
и дисковая часть пути записи в замеры не входит (зафиксировано в docstring).
Латентность store-write меряется журналом индексатора (`embed_index`,
`doc_upsert`), а не этим скриптом.

Формат результата (stdout и файл `--out`):

```json
{
  "timestamp": "2026-12-10T17:05:22+00:00",
  "mode": "fake",
  "files": 20,
  "chunks": 1834,
  "embeddings": 1834,
  "seconds": 0.362,
  "files_per_sec": 55.25,
  "chunks_per_sec": 5066.21,
  "embeddings_per_sec": 5066.21,
  "errors": 0,
  "error_samples": [],
  "repo_size_kb": 512,
  "seed": 20261210,
  "chunker": "rag.chunking"
}
```

Поле `chunker` показывает, какой чанкер использовался: `rag.chunking`
(production, требует tiktoken) или `bench-fallback` (stdlib-приближение окна
в 120 word-tokens, когда tiktoken недоступен). Числа fallback-чанкера не
сравнимы с production-чанкером напрямую.

### `bench_search` — латентность и качество

Запросы прогоняются через самодостаточный пайплайн, повторяющий порядок
стадий `rag/api/services/search.py` (эмбеддинг запроса → dense-косинус по
корпуссу с fetch-запасом → дедуп по пути документа → контекстный бюджет в
токенах → top_k), но по in-memory store из синтетического корпуса.
Метрики латентности: min/p50/p95/mean/max мс (nearest-rank перцентили).

Качество: если golden set найден — recall@1/3/5/top_k, MRR и miss по тем же
формулам, что в `eval/gs_eval.py`; если нет — блок `quality` содержит
`skipped` с причиной.

Формат результата:

```json
{
  "timestamp": "...",
  "mode": "fake",
  "iterations": 5,
  "queries": 8,
  "corpus_files": 120,
  "corpus_points": 2006,
  "top_k": 5,
  "total_seconds": 0.865,
  "latencies": {
    "samples": 40,
    "min_ms": 19.665,
    "p50_ms": 20.529,
    "p95_ms": 26.559,
    "mean_ms": 21.623,
    "max_ms": 29.855
  },
  "token_counter": "tiktoken",
  "quality": { "skipped": "golden set not found: ..." }
}
```

### `bench_live` — живой замер производительности API

Клиентский замер против работающего API (`POST /search` + заголовок
`x-api-key`, форма запроса та же, что у `eval/gs_eval.py`): полная
HTTP-латентность round-trip (min/p50/p95/p99/mean/max, nearest-rank
перцентили), QPS (число запросов, делённое на wall-секунды фазы запросов),
error rate (ошибки: HTTP-статусы >= 400, таймауты 120 с, сетевые сбои,
не-JSON ответы; ошибки НЕ попадают в выборку латентности), параллельная
нагрузка (`--workers`).

`--cache-check`: каждый запрос гоняется дважды подряд; отчёт
`first_avg_ms`/`second_avg_ms` и `ratio = second/first` (меньше 1 —
второй, «тёплый» запрос быстрее, кэш работает). Серверная часть: до и
после прогона читается `GET /metrics` (только если задан `RAG_KEY`) и
берётся дельта `search.1h.cached_hits`; если /metrics недоступен или
ключа нет — `server_cached_delta = null` (прогон не падает).
`--resources`: на время прогона собирает замеры `bench_resources`
(интервал 1 с) и кладёт их в секцию `resources` результата.

Поле `requests` — все отправленные HTTP-запросы: с `--cache-check` их
`queries * iterations * 2` (обе части пары замеряются).

Формат результата (JSON; в stdout — человекочитаемая сводка, полный JSON
в `--out` или в stdout, если `--out` не задан):

```json
{
  "timestamp": "...",
  "base": "http://127.0.0.1:8080",
  "mode": "sequential",
  "workers": 1,
  "queries": 20,
  "iterations": 3,
  "requests": 60,
  "errors": 0,
  "error_rate": 0.0,
  "seconds": 12.3,
  "qps": 4.87,
  "latencies": {"samples": 60, "min_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0,
                "p99_ms": 0.0, "mean_ms": 0.0, "max_ms": 0.0},
  "params": {"top_k": 5, "budget": 6000, "hybrid": null, "seed": 0},
  "cache": {"checked": false},
  "resources": null
}
```

### `bench_soak` — стабильность при длительной работе

Каждый раунд — один проход набора запросов; внутренняя реализация
берётся из `bench_live` (импорт функций, не дублирование). На раунд:
requests/errors/error_rate/p50/p95/p99/qps/секунды и, при `--resources`,
сэмпл ресурсов этого раунда. Итог: `drift_p95_ratio` — p95 второй
половины раундов, делённая на p95 первой половины (сырые выборки
пулятся; при раундах меньше 4 — `null`); `verdict` — `stable` /
`degraded` (drift > 1.5) / `errors` (суммарный error_rate > 0.05).
Вердикт — только отчёт: exit code всегда 0; сбоем харнесса считаются
невалидные аргументы или недоступный набор запросов.

Формат результата: `{timestamp, rounds, interval_s, workers,
per_round: [{round, requests, errors, error_rate, seconds, qps,
latencies, resources}], aggregate: {requests, errors, error_rate,
seconds, qps, latencies, rounds_completed}, drift_p95_ratio, verdict}`.

Интерпретация drift: около 1 — латентность стабильна; заметно выше 1.5 —
деградация (рост очереди, утечки, GC-давление), её стоит сопоставить с
сэмплками `--resources`; вердикт `errors` означает, что сначала нужно
разобраться с ошибками, а drift в этом случае вторичен.

### `bench_resources` — сэмплер CPU/RAM/диск

Источники: CPU — дельта `/proc/stat` (host) либо `usage_usec` из
`/sys/fs/cgroup/cpu.stat` (cgroup); RAM — `/proc/meminfo` (host) либо
`memory.current`/`memory.max` (cgroup); диск — `shutil.disk_usage` в
точке замера (`--path`, дефолт — каталог репозитория). Scope `auto`:
если существует `/sys/fs/cgroup/memory.current` — `cgroup`, иначе
`host`.

Формулы: host — загрузка ВСЕХ ядер в процентах (`100 * delta_busy /
delta_total`, где `delta_total` суммирует все поля строки `cpu`, а
`delta_busy` — минус idle и iowait); cgroup — проценты от квоты
(дельта `usage_usec` / дельта wall-секунд / 1e6 * 100, cap 999 —
многоъядерный контейнер может превышать 100). Первый CPU-сэмпл всегда
`null` (ещё нет дельты); отсутствующие файлы дают null-поля, а не падение.

Формат результата: `{timestamp, scope, interval_s, seconds, disk_path,
disk: {total_gb, used_gb, free_gb}, samples: [{ts, cpu_percent,
mem_used_mb, mem_total_mb}], aggregate: {cpu: {min, mean, max},
mem_used_mb: {min, mean, max}}}`.

Host vs cgroup — честно: внутри контейнера `/proc` показывает хост, а
cgroup-файлы — лимиты и потребление самого контейнера. Для замера API-
контейнера запускайте сэмплер внутри него (`--scope cgroup` или auto),
для замера всей машины — `--scope host`. Сэмплер можно запускать
независимо или встраивать в живые прогоны (`bench_live --resources`,
`bench_soak --resources`).

### `bench_model_compare` — сравнение CPU/RAM по моделям

Один и тот же синтетический корпус (детерминированный seed → те же файлы и
те же чанки) строится и чанкуется **один раз**, затем прогоняется через
эмбеддинг **последовательно** каждой моделью изолированной фазой. На фазу
каждой модели навешан сэмплер `bench_resources` (те же `--interval` и
`--scope`), поэтому стоимость моделей изолирована от стоимости корпуса и
чанкера: разница между строками — это разница моделей, а не данных.

Фаза модели: baseline-сэмпл памяти (первый сэмпл до загрузки модели) →
загрузка модели (`load_seconds`; в `--real` при пустом кэше включает
скачивание модели — это отражается в замере) → прогон чанков батчами по 8
(тот же паттерн, что в `bench_index` и продакшн-индексаторе) → сэмплер
снимает CPU/RAM на всю фазу. Сбой загрузки или эмбеддинга у одной модели не
прерывает прогон: её запись получает непустой `errors`, остальные модели
продолжают работать.

Что читать в таблице результатов:

- `embeddings_per_sec` — пропускная способность эмбеддинга (чем выше, тем
  быстрее модель на этом железе); `seconds` — время цикла эмбеддинга,
  `load_seconds` — отдельно время загрузки модели;
- `mem_delta_mb` — во сколько мегабайт память модели выросла над baseline
  (`mem_peak_mb - mem_baseline_mb`); это цена модели в RAM;
- `cpu` (min/mean/max) — загрузка CPU на фазе модели (host — все ядра,
  cgroup — проценты от квоты; см. `bench_resources`).

Формат результата (JSON; в stdout — человекочитаемая сводка по строке на
модель с итогом «какая модель быстрее» и «какая дороже по RAM», полный JSON
в `--out` или в stdout, если `--out` не задан):

```json
{
  "timestamp": "...",
  "mode": "fake",
  "seed": 20261210,
  "files": 20,
  "repo_size_kb": 256,
  "chunker": "rag.chunking",
  "interval_s": 1.0,
  "scope": "cgroup",
  "models": [
    {
      "name": "minilm",
      "model": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
      "dim": 384,
      "load_seconds": 1.234,
      "chunks": 1834,
      "embeddings": 1834,
      "seconds": 0.456,
      "embeddings_per_sec": 4021.9,
      "cpu": {"min": 8.8, "mean": 12.3, "max": 45.0},
      "mem_used_mb": {"min": 1024.0, "mean": 1150.0, "max": 1300.0},
      "mem_baseline_mb": 1024.0,
      "mem_peak_mb": 1300.0,
      "mem_delta_mb": 276.0,
      "errors": []
    }
  ]
}
```

`chunks` — размер общего корпуса, одинаков у всех моделей; `embeddings` —
сколько векторов модель реально выдала. `name` — алиас (или последний сегмент
полного имени, если передали полное имя); `model` — полное имя fastembed.
Поля `mem_baseline_mb`/`mem_peak_mb`/`mem_delta_mb` равны `null`, если фаза
не дала ни одного замера памяти (например, host без `/proc`) — прогон при
этом не падает. Коды выхода: 0 — у всех моделей `errors` пуст; 1 — у какой-то
модели есть ошибки; 2 — сбой харнесса (невалидные аргументы или падение
общего этапа: корпус/чанкинг).

## Ограничения

1. **Fake-режим меряет только CPU-часть.** Хэш-эмбеддинги не несут семантики:
   в fake-режиме quality-блок структурный (проверяет форму пайплайна и
   матчинга), а не отражает качество retrieval — в результате это помечено.
2. **Нет Qdrant и сети.** Даже `--real` меряет CPU-пайплайн по in-memory
   корпусу (брутфорс-косинус по списку точек), а не живой store.
   Для эталонной end-to-end латентности и качества по живому индексу
   используйте `eval/gs_eval.py` против работающего API (см. `eval/README.md`).
3. **Синтетический корпус детерминирован, но не равен реальному.** Чанки и
   файлы похожи по структуре на код, но не по содержимому; абсолютные числа
   сопоставимы только между прогонами одного и того же seed/режима.
4. **Бюджет токенов** в fake-режиме точен только при установленном tiktoken
   (`token_counter` в результате показывает, что использовалось; без
   tiktoken — аппроксимация len/4).
5. Перцентили nearest-rank: на малом числе выборок (iterations × queries)
   p95 — грубая оценка.
6. **Клиентская латентность (`bench_live`) включает сеть и очередь
   сервера**, а не только пайплайн поиска; серверные перцентили по журналу
   — в `GET /metrics`. Числа сравнимы только между прогонами на одинаковом
   корпусе/железе/конфигурации. Под параллельными запросами латентность растёт
   нелинейно — этот рост и есть предмет замера `--workers`.
7. **Scope ресурсов (`bench_resources`)**: внутри контейнера `/proc`
   показывает хост, cgroup-файлы — контейнер; смешивать scope между
   прогонами некорректно. Первый CPU-сэмпл всегда null (нет дельты),
   отсутствующие файлы — null-поля.
8. **Drift soak'а (`bench_soak`)**: при раундах меньше 4 не вычисляется;
   на малом числе раундов и шумном железе — грубая оценка, вердикт
   report-only (exit code не меняется).
9. **`bench_model_compare` в fake-режиме меряет структуру, а не семантику.**
   Хэш-эмбеддинги не несут смысла: fake-прогон подтверждает, что харнесс
   корректно строит фазы, батчи и снимает ресурсы, но сами числа CPU/RAM в
   fake-режиме отражают только форму пайплайна, а не реальную стоимость
   моделей. Для сопоставимых чисел нужен `--real`.
10. **Числа `bench_model_compare` сопоставимы только внутри одной пары
   «железо + корпус».** Разные seed, размер корпуса или scope дают
   несравнимые результаты; scope host и cgroup между прогонами не смешивать
   (по тому же правилу, что и для `bench_resources`).
11. **`load_seconds` в `--real` включает скачивание модели при пустом кэше.**
   Первый прогон модели на чистой машине меряет загрузку вместе с сетью;
   повторный прогон с тёплым кэшем — только инициализацию. Сравнивать время
   загрузки корректно при одинаковом состоянии кэша.