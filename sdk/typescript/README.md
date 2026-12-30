# RAG TypeScript SDK

Минимальный клиент HTTP API RAG — ноль зависимостей, один файл
`rag-client.ts`, использует нативный `fetch`. Deno и Bun исполняют
TypeScript напрямую; в Node 18+ и браузерах файл собирается в JS
(см. раздел «Сборка»).

## Установка

```bash
npm install ./sdk/typescript
# или просто скопируйте rag-client.ts в свой проект
```

## Использование

```ts
import { RagClient, RagError } from "@rag/client";

const client = new RagClient("http://127.0.0.1:8080", API_KEY);

const resp = await client.search("как индексатор переживает сбой цикла?", {
  topK: 5,
});
for (const hit of resp.results) {
  console.log(hit.rank, hit.repo, hit.path, hit.score);
  console.log(hit.text.slice(0, 200));
}
console.log("tokens:", resp.tokens, "/", resp.budget);

// convenience-метод: только список хитов, без обвязки ответа
const hits = await client.searchHits("как индексатор переживает сбой цикла?", {
  topK: 5,
});
console.log(hits.length);

// фильтры (по образцу docs/AGENTS.md)
await client.search("pagination", { filters: { source: "youtrack" } });
// базы знаний: сопоставление (RAG_KB_MAP) настраивается на сервере,
// клиент только фильтрует по имени базы
await client.search("deploy", { filters: { kb: "team-a" } });

// провайдеры поиска (внешние RAG-движки настраиваются на сервере планом
// RAG_RETRIEVAL_PROVIDERS; подробности — docs/RETRIEVAL.md)
const multi = await client.search("как устроен реранкинг", {
  providers: ["local", "txtai"],
});
// многорежимный ответ несёт секцию providers (маршрутизация) и поля
// provider/sources/version у хитов; без providers — default-выборка плана
console.log(multi.providers);
for (const hit of multi.results) {
  console.log(hit.provider, hit.sources);
}
// реестр провайдеров: возможности, состояние breaker, статистика
// (check=true добавляет зонд доступности к каждому провайдеру)
console.log(await client.retrievalProviders(true));

// остальные эндпоинты
await client.health();
await client.status();
await client.metrics();

// сырой Prometheus-текст: те же числа, что и в /metrics,
// в формате text exposition (для scraping'а Prometheus)
await client.metricsPrometheus();
```

Память агента (сохранённый опыт, уроки). Эндпоинты `/lessons*` работают,
если на сервере включена функция (`RAG_LESSONS_ENABLED=1`). Запись создаёт
черновик; в поиск уроки попадают только после явного подтверждения:

```ts
// сохранить урок; eventId делает повторный save идемпотентным
const saved = await client.saveLesson(
  "индексация залипает на большом репозитории",
  "sync_all не завершается за час на репозитории с 100k файлов",
  "ограничить размер партии и увеличить интервал синхронизации",
  { tags: ["indexer", "performance"], eventId: "task-123-retry" },
);
console.log(saved.id, saved.status, saved.created);

// поиск уроков (по умолчанию — только подтверждённые)
const found = await client.searchLessons("индексация залипает");
for (const lesson of found.results) {
  console.log(lesson.rank, lesson.title, lesson.status);
}

// новая ревизия черновика, подтверждение и отзыв
await client.updateLesson(saved.id, { solution: "..." });
await client.confirmLesson(saved.id);
await client.invalidateLesson(saved.id, { status: "stale", reason: "устарело" });

// результат повторного использования урока: статус урока НЕ меняется,
// сервер журналирует факт как аудиторский (helpful / not_helpful / neutral)
await client.reportLessonFeedback(saved.id, "helpful", {
  note: "применили при похожем инциденте, помогло",
  agent: "ops-agent",
});
```

Тексты уроков — недоверенный ввод: RAG не проверяет и не выполняет их;
секреты в уроки писать нельзя (это обязанность клиента-автора).

Честное примечание про автосбор: автоматический сбор опыта (коллектор
событий с очередью и повторной доставкой) реализован в Python SDK —
`sdk/python/rag_lessons_collector.py`. Схема событий v1 задокументирована в
его docstring; TS-клиенты могут реализовать ту же схему на своей стороне.
Серверная повторная проверка секретов действует для всех клиентов.

Ошибки: `RagError(status, detail)` — HTTP-код и текст ответа API.

`searchHits()` — тот же `POST /search`, но возвращает только массив хитов
(`SearchHit[]`), без обвязочных полей `tokens`, `budget` и остальных.
`metricsPrometheus()` возвращает сырой текст в формате Prometheus (те же
числа, что и `metrics()`), поэтому `JSON.parse()` к нему применять не нужно.
`listDocuments()` — постраничный инвентарь проиндексированных документов
(`POST /documents/list`): фильтры как у поиска, окно `offset`/`limit`,
`total` по всему инвентарю и `next_offset` для continuation (`null` в
конце); скоупы ключа применяются на стороне сервера, как и у `/search`.

## Сборка

Deno и Bun исполняют `rag-client.ts` напрямую. Для Node и браузеров нужен
JS-бандл: файл использует parameter properties в конструкторах, а нативный
type-stripping Node их не поддерживает; без бандла сам Node исполнит файл
только с флагом `--experimental-transform-types` (версия 22.7+).

```bash
npx esbuild rag-client.ts --bundle --format=esm --outfile=rag-client.js
```