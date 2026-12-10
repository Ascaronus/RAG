# Бенчмарки производительности и качества (TB-58, пункты 56 и 18)

Два скрипта для замеров на слабом железе и в CI:

- `bench_index.py` — скорость индексации (CPU-пайплайн chunking + embedding);
- `bench_search.py` — латентность поиска (p50/p95/mean) и, при наличии golden
  set, метрики качества (recall@k / MRR).

Оба скрипта работают в двух режимах:

- `--fake` (по умолчанию) — детерминированные хэш-эмбеддинги, без внешних
  пакетов (numpy/fastembed не нужны; tiktoken — опционально, есть stdlib-фолбэк
  чанкера). Режим для CI и слабого железа.
- `--real` — эмбеддинги через fastembed (`EMBED_MODEL` из `rag/config.py`);
  без установленного fastembed — понятная ошибка с предложением `--fake`.

Golden set в репозитории не хранится (он приватный, см. `eval/README.md`).
Бенчмарк переиспользует его формат: `{"cases": [{id, query, lang, source,
expect}]}`, путь по умолчанию — `eval/golden-set.json` (можно переопределить
`--queries-file` или env `GS_SET` у eval-харнесов). Матчинг и формулы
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

# smoke-тесты бенчмарк-логики
python -m pytest tests/test_bench.py -q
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