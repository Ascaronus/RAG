<p align="center">
  <img src="assets/brand/rag-logo.svg" alt="RAG" width="420">
</p>

# RAG — semantic search over your code, tasks and test cases

English | [Русский](README.ru.md)

> The documentation in `docs/` is currently available in Russian only.

Search over everything your team already knows: repositories, issue tracker and test base. **Strictly retrieval-only — no LLM, no generated answers**: it simply returns the fragments that match your query, and what to do with them is up to whoever asked, human or agent.

Deployment is a single `docker compose` command on plain CPU (no GPU needed), and everything is configured through `.env` — no code editing. The default stack is five roles (Qdrant, indexer, API, MCP, web), but the lineup is flexible: the indexer can run as replicas, new sources plug in as connectors, and optional pieces (like OCR) can live outside the compose.

## Navigation

- [Features and advantages](#features-and-advantages)
- [Quick start](#quick-start)
- [Installation: scripts and packages](#installation-scripts-and-packages)
- [Architecture](#architecture)
- [Repository structure](#repository-structure)
- [Configuration](#configuration)
- [Sources](#sources)
- [Custom sources](#custom-sources)
- [Search API](#search-api)
- [MCP: connecting agents](#mcp-connecting-agents)
- [Web panel](#web-panel)
- [Observability: log and metrics](#observability-log-and-metrics)
- [Control plane](#control-plane)
- [FAQ](docs/FAQ.md)
- [Integrations: Ollama, LM Studio, OpenAI-compatible, MCP](docs/integrations.md)
- [For agents](#for-agents)
- [Development and tests](#development-and-tests)

## Features and advantages

### What it is

The stack indexes your code (GitHub/GitLab), tracker issues (YouTrack, Jira), TCMS test cases, Confluence, log files and selected web pages, then returns the most relevant fragments on request — via REST API or MCP server. The index updates itself: every 5 minutes, only what changed; the interval and an activity window (e.g. nights only) are configurable.

### Features

- **Hybrid search** — dense vectors + lexical channel (BM25), merged via RRF with a bonus for matching query terms against file paths. Ranking tuned by measurements on a labeled set of 172 queries.
- **Pluggable sources**: built-in are git (GitHub API, GitLab), YouTrack, Jira, Kiwi TCMS, Confluence, log files, whitelisted web pages, but the list is not fixed. A source is enabled and disabled with a single line in `.env`: when disabled, its data is automatically removed from the index. A new source is one connector file with the `@register_source` decorator, while chunking, embeddings, state and log are shared (see [Custom sources](#custom-sources)).
- **Incremental indexing** — only the file whose sha256 changed is re-indexed; a crashed cycle does not lose progress, and failed sources are visible in `/status`.
- **Automatic deduplication** — a fingerprint of the normalized text (sha256): identical documents from different repositories are not embedded twice, a `duplicate_of` link is kept in the state, and stale copies are removed from the index.
- **Adaptive chunking** — `RAG_CHUNKING=adaptive`: when the buffer overflows, the cut shifts to the nearest heading or definition boundary instead of slicing a function in half.
- **Indexing schedule** — an activity window `HH:MM-HH:MM` (overnight windows supported): outside the window no cycle starts, and the heartbeat honestly reports `window-paused`.
- **Multiple embedding models** — `RAG_EMBED_MODELS`: one Qdrant collection per model, compare models without stack downtime.
- **Two access protocols** — REST API (`POST /search`, `POST /status`, `GET /metrics`) and an MCP server for agents (OpenCode, Claude, Cursor and any MCP clients). Plus ready SDKs: Python (no dependencies) and TypeScript (fetch, Node 18+).
- **Client connection parameters** — the panel returns the stack's network parameters in one request (endpoints, bind address, ports, public URL) and ready config snippets: opencode, universal `mcpServers` (Claude/Cursor and others), curl examples — copy into your program's config and you're done. API keys are shown as masked previews; full values — only to users with the `sensitive` permission.
- **CPU/RAM resource management** — per service: current limit, actual consumption, recommended amount by service type and admissibility status (in range / below minimum / **critical above maximum** / no limit). **Limits can be changed**: the chosen value is checked against the range, applied via `docker update` without restart, persisted and survives a panel restart; every command is audited. (API for a future UI slider; the slider itself is a frontend task.)
- **Web panel (backend)** — login and roles (`view`/`manage`, separate permission for sensitive data), overview of all services in one request (statuses, CPU/RAM, disk, indexer heartbeat), pause and resume indexing (including full re-indexation), reranker toggle, docker operations by allow-list.
- **Response budget** — search results always fit within 2048 tokens, counted by a real tokenizer, not "by eye".
- **Query cache** — identical searches within the TTL are served without re-embedding and without hitting Qdrant (`RAG_SEARCH_CACHE_TTL`, disabled by default).
- **Notifications** — webhooks (signed with HMAC-SHA256) and Telegram: the outcome of every indexing cycle arrives automatically; a delivery failure does not break the cycle and lands in the journal.
- **Security** — secrets are stripped from text before indexing; API access is by key; the panel has separate roles and a permission for sensitive data; services listen on loopback or VPN.
- **Observability** — append-only event log (keys and tokens are never written), request metrics (error rate, median/p95, tokens delivered, cache hits), indexer heartbeat, audit of every panel command; `GET /metrics/prometheus` for Prometheus, a ready Grafana dashboard and a Loki config for the journal.
- **Backups and restore** — `scripts/backup.sh`/`restore.sh`: consistent Qdrant snapshots, indexer state and `.env` in one archive with checksums.

### Advantages

- **No LLM — no hallucinations in results**: only fragments from your sources, each with a verifiable address (repository/file/chunk or issue id) and a link back to the source system.
- **No GPU**: embeddings on CPU (FastEmbed + ONNX); the whole stack fits in 2.7 CPU and ~10.5 GiB RAM, limits are configurable.
- **Configuration without code**: sources, search quality, resources, panel users — all in `.env`.
- **Client connection in minutes**: ready JSON snippets for opencode and MCP clients, curl examples — copied from the panel, no need to write config by hand.
- **Resources under control**: CPU/RAM limits with recommendations by service type; dangerous values (above maximum) are flagged as critical; the choice is saved and survives a panel restart.
- **Transparency**: every panel command goes into the audit, every search into the log.
- **Simple deploy**: one `docker compose up`, install scripts for Linux and Windows, tar/deb packages, a Helm chart for Kubernetes; service images are published to GHCR on every tag.

## Quick start

You need a server with Docker Compose and ~4 GiB free RAM (the stack's resource contract is 10.5 GiB with headroom for heavy corpora; on a smaller amount indexing simply runs slower — the limits in `docker-compose.yml` can be reduced).

1. Get the code:

   ```bash
   git clone https://github.com/Ascaronus/RAG.git && cd RAG
   ```

2. Create `.env` from the sample and lock it away from others:

   ```bash
   cp .env.example .env && chmod 600 .env
   ```

3. Fill in **only the required** values in `.env` — everything else has working defaults:

   | Variable | Why |
   |---|---|
   | `QDRANT_API_KEY` | a long random string (vector DB secret) |
   | `RAG_API_KEYS` | another random string (search key; MCP substitutes it itself) |
   | `RAG_REPOS` | which repositories to index, format `owner/repo:branch` comma-separated |
   | `GITHUB_TOKEN` | only for private repositories; not needed with public ones |

   The YouTrack/Kiwi/web-page sources are **disabled until their variables are set** — the stack starts and works with git only. Add a source later: append `YOUTRACK_*`, `KIWI_*` or `RAG_WEB_*` to `.env` and restart the indexer.

4. Start the stack — the first indexing starts automatically:

   ```bash
   docker compose up -d --build
   ```

5. Check liveness and content:

   ```bash
   curl -sS http://127.0.0.1:8080/health
   curl -sS -X POST -H "x-api-key: $RAG_API_KEYS" http://127.0.0.1:8080/status
   ```

Faster via the install script (see [Installation](#installation-scripts-and-packages)).

## Installation: scripts and packages

| Method | Command | What it does |
|---|---|---|
| Linux | [`scripts/install.sh`](https://github.com/Ascaronus/RAG/blob/main/scripts/install.sh) | checks Docker, creates `.env` with generated secrets, builds and brings up the stack |
| Windows | [`scripts/install.ps1`](https://github.com/Ascaronus/RAG/blob/main/scripts/install.ps1) | the same for PowerShell + Docker Desktop |
| tar package | [`scripts/package.sh --format tar`](https://github.com/Ascaronus/RAG/blob/main/scripts/package.sh) | stack archive for transfer to another server; installed by the same `install.sh`. Ready package — in [releases](https://github.com/Ascaronus/RAG/releases): [`rag-0.6.0-linux.tar.gz`](https://github.com/Ascaronus/RAG/releases/download/v0.6.0/rag-0.6.0-linux.tar.gz) |
| deb package | [`scripts/package.sh --format deb`](https://github.com/Ascaronus/RAG/blob/main/scripts/package.sh) | `.deb` for Ubuntu/Debian. Ready package — in [releases](https://github.com/Ascaronus/RAG/releases): [`rag_0.6.0_all.deb`](https://github.com/Ascaronus/RAG/releases/download/v0.6.0/rag_0.6.0_all.deb) |
| Kubernetes | [`deploy/k8s/`](https://github.com/Ascaronus/RAG/blob/main/deploy/k8s) | Helm chart: the full stack in a k8s cluster; service images are published to GHCR on every tag |

**Ready packages** for each version are attached to the repository's [releases](https://github.com/Ascaronus/RAG/releases) (built from tags: `rag-<version>-linux.tar.gz` and `rag_<version>_all.deb`) — they can be installed without building from source:

- **tar**: unpack the archive → fill in `RAG_REPOS` in `.env` → `./scripts/install.sh`;
- **deb**: `sudo dpkg -i rag_<version>_all.deb` → `cd /opt/rag && ./scripts/install.sh`.

The install scripts generate random `QDRANT_API_KEY`, `RAG_API_KEYS` and `RAG_WEB_SESSION_SECRET`, so you don't have to invent secrets manually. The script does not create the panel account — it is created after the first run (see [Web panel](#web-panel)).

## Architecture

![RAG architecture](assets/brand/rag-architecture.png)

<details>
<summary>Diagram in text form (mermaid)</summary>

```mermaid
flowchart LR
    subgraph src [Sources]
        git[git repositories]
        gl[GitLab]
        yt[YouTrack issues]
        yta[YouTrack attachments]
        jira[Jira]
        kiwi[Kiwi TCMS]
        conf[Confluence]
        logs[log files]
        web[web pages]
    end

    git --> idx
    gl --> idx
    yt --> idx
    yta --> idx
    jira --> idx
    kiwi --> idx
    conf --> idx
    logs --> idx
    web --> idx

    idx[rag-indexer<br/>schedule, file claims, dedup, chunking,<br/>embeddings, kb tagging, link graph, OCR] --> st[(vector store facade<br/>Qdrant code+code_lex<br/>or SQLite backend)]
    idx --> gr[(graph.json<br/>file link graph)]
    idx --> ev[(rag-events<br/>event log)]
    idx -.-> hooks[webhooks / Telegram]

    api[rag-api<br/>/search /status /metrics/prometheus<br/>cache, expansion, kb filter,<br/>graph bonus, reranker] --> st
    api --> gr
    mcp[rag-mcp<br/>MCP server] --> api
    panel[rag-web<br/>panel backend] --> api
    panel --> ctl[(rag-control<br/>commands and audit)]
    ctl --> idx

    clients[agents and clients] --> mcp
    clients --> api
    clients --> panel
```

</details>

The path of a search request:

![Search pipeline](assets/brand/rag-search-pipeline.png)

<details>
<summary>Diagram in text form (mermaid)</summary>

```mermaid
flowchart LR
    rq[query + API key] --> cache{query cache<br/>hit?}
    cache -->|hit| resp
    cache -->|miss| exp[query expansion<br/>glossary, optional]
    exp --> filt[filters:<br/>repo, source, kind, kb,<br/>path_prefix, max_tokens]
    filt --> dense[dense channel<br/>vector search]
    filt --> lex[lexical channel<br/>BM25 on code_lex]
    dense --> rrf[RRF merge<br/>+ path/title bonus]
    lex --> rrf
    rrf --> gb[link-graph bonus<br/>graph.json, optional]
    gb --> rerank[stage-2 reranker<br/>cross-encoder, optional]
    rerank --> budget[token budget<br/>real tokenizer]
    budget --> resp[results:<br/>text, address, link]
```

</details>

Search also applies a link-graph bonus (plan item 41): the indexer extracts file-to-file links (python imports and path-like strings) into `graph.json` on the repos volume, and a hit whose file is linked, directly or through one intermediate file, by another hit of the same repo gets a small additive score bonus (`RAG_GRAPH_ENABLED=1`, `RAG_GRAPH_BONUS=0.05`; static syntax only, no LLM).

### Stack composition

| Service | Purpose | Resources |
|---|---|---|
| `rag-qdrant` | vector DB (collections `code` and `code_lex`), not exposed | 0.8 CPU / 2048 MiB |
| `rag-indexer` | incremental indexing of all sources | 1.0 CPU / 4096 MiB |
| `rag-api` | HTTP API for search and status (loopback only) | 0.5 CPU / 3584 MiB |
| `rag-mcp` | MCP server for agents | 0.2 CPU / 512 MiB |
| `rag-web` | web panel backend | 0.2 CPU / 256 MiB |

Total across services — 2.7 CPU and ~10.5 GiB RAM. These are default values in `docker-compose.yml`, not a hard ceiling: limits are configurable per service via the panel (within the allowed range) — see [Web panel](#web-panel) → "Resources".

**Vector store backend:** the default is `rag-qdrant`. For weak hardware or single-container deploys the stack can run on a plain SQLite file instead — `RAG_VECTOR_BACKEND=sqlite` with `RAG_VECTOR_SQLITE_PATH=/data/rag.sqlite` (one shared `/data` volume between indexer and api): dense search becomes brute-force cosine and the lexical channel runs on SQLite FTS5, with no extra service. `docker-compose.yml` carries the commented switch; the limitations are documented in [`docs/AGENTS.md`](docs/AGENTS.md).

**Distributed indexing:** the indexer can run as several replicas on one shared `/repos` volume — `RAG_DISTRIBUTED=1` makes each replica claim a disjoint subset of sources (file claims with a TTL) and keep its own `state.<id>.json`, while `/status` merges the freshness of all workers; details in [`docs/AGENTS.md`](docs/AGENTS.md).

**Benchmarking and tuning toolkit:** `bench/` measures indexing throughput and search latency without a live stack (`--fake` mode runs on any machine), `python -m rag.tuning` searches the quality parameters (lex weight, RRF constants, bonuses) over a golden set offline, and scanned PDFs can go through an optional external OCR endpoint (`RAG_OCR_URL`); live-stack checks live under `pytest -m live`. Details in [`docs/AGENTS.md`](docs/AGENTS.md) and [`bench/README.md`](bench/README.md).

## Repository structure

A single Python package `rag/`: all services share one codebase, Docker images are built from the repository root.

```
rag/
  config.py qdrant.py lexical.py secrets.py chunking.py  # shared modules (one copy)
  store.py sqlite_store.py  # VectorStore facade + Qdrant/SQLite backends
  graph.py kb.py tuning.py  # link graph bonus, knowledge bases, offline tuning
  api/         # HTTP API for search/status (FastAPI)
  indexer/     # incremental indexer + sources/ (git/GitLab/YouTrack/Jira/Kiwi/Confluence/logs/web)
  mcp/         # MCP server (thin proxy to the API)
  web/         # web panel backend (auth, control, aggregation) — API-only
docker/        # service Dockerfiles + pinned requirements
scripts/       # install scripts and packaging (tar/deb)
tests/         # pytest: unit, e2e smoke over a fake store, live tests under -m live
bench/         # indexing/search benchmarks (dependency-free --fake mode)
sdk/           # ready clients: Python (no dependencies) and TypeScript
eval/          # golden set and search quality measurements
deploy/        # k8s Helm chart and Grafana dashboard
docs/          # documentation: agents, FAQ, integrations
VERSION        # stack version
```

Running services individually (for development): `uvicorn rag.api.main:app`, `python -m rag.indexer`, `python -m rag.mcp`, `uvicorn rag.web.main:app`.

## Configuration

All settings are in `.env`; the full set with comments is in [`.env.example`](.env.example). A value can be overridden without rebuilding: append a line to `.env` and restart the service (`docker compose restart <service>`).

**Access and network:**

| Variable | Default | Purpose |
|---|---|---|
| `QDRANT_API_KEY` | — | vector DB key (internal docker network only) |
| `RAG_API_KEYS` | — | search keys, comma-separated |
| `RAG_BIND_IP` | `127.0.0.1` | address on which the panel and MCP are visible externally (Tailscale/LAN); empty — loopback only |
| `RAG_PUBLIC_URL` | empty | stack's public base URL; if set, links and client configs are built from it |
| `GITHUB_TOKEN` | empty | access to private repositories |

**Search quality** (values in the table are working, tuned by measurements; details and methodology — in [`eval/README.md`](eval/README.md)):

| Variable | Default | Purpose |
|---|---|---|
| `RAG_CHUNK_TOKENS` / `RAG_MIN_CHUNK_TOKENS` / `RAG_MAX_CHUNKS_PER_FILE` | 96 / 8 / 256 | chunk taxonomy |
| `RAG_MAX_CONTEXT_TOKENS` | 2048 | response budget |
| `RAG_LEX_ENABLED` / `RAG_LEX_WEIGHT` / `RAG_LEX_LIMIT` | 1 / 2.0 / 128 | lexical channel and its weight in RRF |
| `RAG_LEX_DEFAULT` | 1 | 0 — dense by default, hybrid only via `hybrid: true`; 1 — hybrid always |
| `RAG_RRF_K` / `RAG_RRF_K_DENSE` / `RAG_RRF_K_LEX` | 60 / 20 / 60 | RRF smoothing |
| `RAG_PATH_BONUS` / `RAG_PATH_BONUS_CAP` | 3.0 / 0 | bonus for matching terms against path/title; 0 — disabled; CAP=0 — no ceiling |
| `RAG_SEARCH_FETCH_MULT` / `RAG_SEARCH_FETCH_MIN` | 8 / 128 | dense fetch width before merging |
| `RAG_JUNK_PATHS` | empty | path substrings to filter out junk |
| `RAG_RERANK` | `none` | second-stage reranker: `none` / `blend` / `ce` (also enabled from the panel) |

**Model and chunking** should only be changed together with a full re-indexation:

| Variable | Default | Purpose |
|---|---|---|
| `EMBED_MODEL` / `EMBED_DIM` | `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` / 384 | embedding model (ru/en/sr, CPU) |
| `RAG_CHUNK_TOKENS` | 96 | chunk size in tokens (model window is 128, hence 96) |

## Sources

Built-in connectors (the list is not fixed — see [Custom sources](#custom-sources)):

| Source | What is indexed | Connector |
|---|---|---|
| git | repositories from `RAG_REPOS` | GitHub Contents API, clone into that `rag-repos` |
| GitLab | projects from `GITLAB_PROJECTS` | REST, token `GITLAB_TOKEN` (`rag/indexer/sources/gitlab.py`) |
| YouTrack | issues of project `YOUTRACK_PROJECT` (or filter `YOUTRACK_QUERY`) | REST, Bearer token (`rag/indexer/sources/youtrack.py`) |
| YouTrack attachments | PDF/Office files attached to issues (`RAG_YT_ATTACHMENTS=1`) | download + local extractors (`rag/indexer/sources/youtrack_att.py`) |
| Jira | issues matching `JIRA_JQL` (or projects `JIRA_PROJECTS`) | REST, Bearer token `JIRA_TOKEN` (`rag/indexer/sources/jira.py`) |
| Kiwi TCMS | QA test cases | JSON-RPC 2.0 (`rag/indexer/sources/kiwi.py`) |
| Confluence | pages of `CONFLUENCE_SPACES` (or CQL `CONFLUENCE_CQL`) | REST, Bearer token `CONFLUENCE_TOKEN` (`rag/indexer/sources/confluence.py`) |
| logs | log files matching the `RAG_LOG_PATHS` globs | local files (`rag/indexer/sources/logs.py`) |
| web | whitelisted pages `RAG_WEB_URLS` | trafilatura, Basic-auth, robots.txt (`rag/indexer/sources/web_pages.py`) |

A source is enabled only if its `.env` variables are set; if the variables are removed, the source stops participating in the cycle and its data is automatically removed from the index. Secrets, `.env`, tokens and binaries are not indexed.

Points can be grouped into **knowledge bases** (`RAG_KB_MAP`, e.g. `git:org/app=team-a, youtrack=team-tickets`): the map routes points by their `(source, repo)` pair to a named `kb`, the indexer stamps every point with it, and search filters by it (`filters.kb`, MCP `search_code(kb=...)`). Points indexed before the feature was enabled are stamped by a one-time idempotent backfill: `python -m rag.indexer.backfill`.

## Custom sources

The built-in sources (git, GitLab, YouTrack, Jira, Kiwi TCMS, Confluence, log files, web pages) are not the ceiling. The source system is pluggable in both directions: a new source is added with a single connector file in `rag/indexer/sources/`, an existing one is disabled by removing its variables from `.env` — the indexer will remove its data from the index itself. The contract is minimal — two methods and a registration decorator:

```python
from .base import Doc, Source
from .registry import register_source


@register_source("linear")
def make(env):
    token = (env.get("LINEAR_TOKEN") or "").strip()
    if not token:
        return None  # no account — the source does not participate in the cycle, the stack does not crash
    return LinearSource(env)


class LinearSource(Source):
    name = "linear"

    def sync(self):
        ...  # load data once per indexing cycle

    def documents(self):
        ...  # return a generator of Doc(id, title, url, text, kind=..., meta=...)
```

Then — import it in `sources/__init__.py`, and the connector is up and running. Everything else the indexer does itself and identically for any source: incrementality by content sha256, chunking, embeddings, upsert and orphan cleanup, event log, freshness and counters in `/status`, search filters by `source`.

The enable rule is common: no variables in `.env` → the factory returns `None`, the source simply isn't there in this cycle. Examples to peek at: `youtrack.py` — the simplest registry connector, `web_pages.py` — more complex (crawling and page deduplication). The git source lives in the indexer core (`rag/indexer/gitops.py`) and is not an example of a registry connector.

## Search API

API access — via the `x-api-key` header. `/search` and `/status` — POST only; `GET /health` — without a key; `GET /metrics` — behind a key.

### Request `POST /search`

```json
{"query": "…", "top_k": 3, "max_tokens": 2048, "hybrid": true,
 "filters": {"repo": "…"} }
```

`filters` is a nested object (`repo`, `source`, `path_prefix`, `kind`, `kb`), not the request root: a top-level `"repo"` is silently dropped. If the server has an allow-list `RAG_REPOS` set, make ticket/test-case queries without `repo` (or with `source`) — otherwise the filter will drop the external sources. `kb` narrows the search to a knowledge base configured via `RAG_KB_MAP` (see [Sources](#sources)).

### `/search` response

```json
{"query": "…", "tokens": 512, "budget": 2048, "hybrid": true,
 "dense_hits": 24, "lexical_hits": 24, "merged": 28, "junk_dropped": 0,
 "hydrated": 3, "request_id": "…",
 "results": [{"rank": 1, "id": "…", "score": 0.016, "rrf": 0.016,
   "path": "…", "repo": "…", "chunk": 0, "source": "git", "kind": "file",
   "title": "…", "text": "…", "commit": "…", "url": "…", "tokens": 88,
   "truncated": false}]}
```

Top-level `tokens` is the sum over the response, never exceeding `budget`. `request_id` ties the response to the event log and the server log — mention it when reporting incidents.

### `POST /status` response

`{"collection", "points", "indexed", "embed_model", "embed_dim", "max_context_tokens", "by_repo", "by_source", "lexical", "search", "sources"}`. For each source — the time and result of the last attempt (`last_attempt_at`, `last_attempt_result`: `ok`/`partial`/`error`), the time of the last fully successful check and the `documents`/`chunks`/`failed` counters. If the indexer state is unavailable — `null` (a missing dimension is not zero). Times are UTC ISO-8601.

## MCP: connecting agents

The MCP server gives agents the `search_code` and `list_repos` tools (the server builds the `repo`/`source`/`kb` filters into a nested `filters` itself).

- **streamable HTTP** (default): `http://<host>:8081/mcp`. The server substitutes the API key itself — no authentication needed from the agent. `GET /mcp` returns `406` — this is not a defect.
- **stdio**: the client runs the container itself and talks via stdin/stdout — nothing is published:

  ```json
  {"command": "docker", "args": ["run", "-i", "--rm", "--env-file", ".env", "rag-mcp"]}
  ```

Ready config snippets (opencode, universal MCP client, curl) are served by the panel at `GET /connection` — see [Web panel](#web-panel). Don't publish the port externally on your own: listen on loopback/VPN or behind a reverse proxy with authentication.

## Web panel

The `rag-web` service (port 8082) is backend only; the frontend does not live in this repository.

**Authorization and permissions.** Sessions are signed cookies (`RAG_WEB_SESSION_SECRET`; rotating the secret logs everyone out). Roles: `view` (read) and `manage` (commands). A separate `sensitive` permission exposes full query texts and error details in the log — without it they are replaced with `[redacted]`. Permissions are checked on the server for every request. Users are in `RAG_WEB_USERS` (JSON; the password hash is generated by `python -m rag.web.tools <password>`; JSON in `.env` is taken in single quotes — compose interpolates `$` in env-file values). Login is limited to 10 failed attempts per 5 minutes per IP.

**Overview and state.** `GET /overview` returns container statuses, per-container CPU/RAM, host disk, indexer heartbeat and pause flag, the model block (embedding + reranker: file presence, load, last error) in one polling request. `GET /api/status` and `GET /api/metrics` are proxies to the API (the key stays server-side, it doesn't go to the browser).

**Client connection.** `GET /connection` returns the stack's network parameters (endpoints, bind address, ports) and ready config snippets: opencode (`mcp` → `type: remote`), universal `mcpServers` (Claude/Cursor and others), curl examples. Full API key values are visible only to users with the `sensitive` permission, others get a masked preview. `RAG_PUBLIC_URL` is used for links, otherwise the address from `RAG_BIND_IP`.

**Resources.** `GET /resources` — CPU/RAM limits of each service, actual consumption, recommended values by service type and admissibility status (in range / below minimum / critical above maximum / no limit). **Limits can be changed**: `POST /resources` (role `manage`) accepts the chosen values — they are checked against the allowed range (above maximum — rejection with a clear error), applied via `docker update` without restart and persisted in the control volume, so on panel restart the saved limits are applied again. This is an API for a future frontend UI slider (the slider itself is a separate frontend task; this repository has only the backend).

**Control.** Pause/resume indexing, trigger sync (including full re-indexation), reranker toggle, docker operations by allow-list — all via the control volume and recorded in the audit (`GET /control/audit`). The reranker is enabled only when model files are present (otherwise 409). Details on control plane files — in the section below.

## Observability: log and metrics

The stack keeps an append-only event log (volume `rag-events`, JSONL by day, rotation and deletion older than `RAG_EVENTS_RETENTION_DAYS`, default 7 days). There is a single writer per stream — no locks between containers:

| Stream | Writes | Events |
|---|---|---|
| `api` | rag-api | `search` (on every call, including zero-result and errors), `embed_search`, `error` |
| `indexing` | rag-indexer | `doc_upsert` (only added/updated, with `title` and `url`), `embed_index`, `run_progress`, `error` |

Log rules: keys, tokens and authorization headers are never written; the query text is stored only as a secrets-stripped and truncated preview (full texts — a separate permission, the log does not expose them); a failed event write does not break the service. `request_id`/`run_id` tie the response, events and server log together.

`GET /metrics` aggregates the log: for each period 1h/day/week — `count`, `error_rate`, `median_ms`, `p95_ms`, `tokens_delivered`, `tokens_avg`, `cached_hits`; a missing dimension is `null`, not zero. Plus the `indexer` block: heartbeat and the last `run_progress` (percentages are not invented if the work volume is unknown upfront).

`GET /metrics/prometheus` renders the same numbers in text exposition format (gauges with 1h/24h/7d windows — not counters: the journal is truncated by retention). A ready-made Grafana `rag-overview` dashboard and a promtail config for the event journal (Loki) live in [`deploy/grafana/`](deploy/grafana/): scrape, import and alert examples.

## Control plane

Service management — via small JSON files on the shared `rag-control` volume: the indexer is a poll cycle without an HTTP endpoint, and the API should not open a privileged port. One writer per file — no locks needed.

| File | Writes | Reads | Content |
|---|---|---|---|
| `pause.json` | web | indexer | pause/resume: the cycle stops at the saved batch boundary, progress is preserved |
| `trigger.json` | web | indexer | trigger sync/full re-indexation; ack by `command_id` — a double click is not executed twice |
| `ack.json` | indexer | web | result of the last command (`command_id`, `result`, `message`) |
| `rerank.json` | web | api | requested reranker mode (`none`/`blend`/`ce`); survives an API restart |
| `resources.json` | web | web | chosen CPU/RAM limits (persistence survives a panel restart) |
| `audit.jsonl` | web | web | append-only audit: initiator, time, command, parameters, result |

Docker operations (`start`/`stop`/`restart`/`status`, resource limits) are performed by the web service via docker.sock, but only by allow-list (`rag/control.py`) — the panel does not get a "raw" docker call. Access to the socket is equivalent to root on the host, so the panel is not published to the open internet (loopback/Tailscale, reverse proxy with authentication).

## For agents

How to connect, which tools to use and what pitfalls the filters have — in [`docs/AGENTS.md`](docs/AGENTS.md). The file is written for an agent (Claude / Codex / any MCP client) and is meant to be dropped into your project as `AGENTS.md`.

## Development and tests

```bash
pip install -e ".[dev]"
pytest
```

Tests cover pure logic: chunking and embedding window, secrets stripping, lexical channel (RRF, path bonus), request filters, token budget, HTTP contract, knowledge bases, the SQLite backend, the link graph and distributed indexing — without Qdrant and the model (530 tests in 38 files). On top of that, end-to-end smoke tests run the real FastAPI stack (auth, filters, RRF, budget, journaling) against a fake store (`tests/test_e2e_smoke.py`). Tests against a deployed instance live under the `live` marker: `pytest -m live` (opt-in via `RAG_LIVE_BASE_URL`, skipped otherwise). Indexing/search benchmarks — in `bench/` (run anywhere in `--fake` mode). Quality measurements against a live Qdrant — in `eval/` (`eval/gs_eval.py`: recall@1/3/5, MRR, misses; methodology — in [`eval/README.md`](eval/README.md)).

History of accepted decisions and development plan — in [`CHANGE-PLAN.md`](CHANGE-PLAN.md).

## License

MIT — see [LICENSE](LICENSE).
