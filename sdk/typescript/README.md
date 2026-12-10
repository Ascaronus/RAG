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

// фильтры (по образцу docs/AGENTS.md)
await client.search("pagination", { filters: { source: "youtrack" } });
// базы знаний: сопоставление (RAG_KB_MAP) настраивается на сервере,
// клиент только фильтрует по имени базы
await client.search("deploy", { filters: { kb: "team-a" } });

// остальные эндпоинты
await client.health();
await client.status();
await client.metrics();
```

Ошибки: `RagError(status, detail)` — HTTP-код и текст ответа API.

## Сборка

Deno и Bun исполняют `rag-client.ts` напрямую. Для Node и браузеров нужен
JS-бандл: файл использует parameter properties в конструкторах, а нативный
type-stripping Node их не поддерживает; без бандла сам Node исполнит файл
только с флагом `--experimental-transform-types` (версия 22.7+).

```bash
npx esbuild rag-client.ts --bundle --format=esm --outfile=rag-client.js
```