# RAG TypeScript SDK

Минимальный клиент HTTP API RAG — ноль зависимостей, один файл
`rag-client.ts`. Работает в Node 18+, Deno, Bun и современных браузерах
(использует нативный `fetch`).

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

// остальные эндпоинты
await client.health();
await client.status();
await client.metrics();
```

Ошибки: `RagError(status, detail)` — HTTP-код и текст ответа API.

## Сборка (опционально)

Файл написан на TypeScript без внешних зависимостей. Если нужен JS-бандл:

```bash
npx esbuild rag-client.ts --bundle --format=esm --outfile=rag-client.js
```