<p align="center">
  <img src="assets/brand/rag-logo.svg" alt="RAG" width="420">
</p>

# RAG — one search service for all your project knowledge

**English** · [Русский](README.ru.md) · [RAG Engine website](https://ragengine.dev/) · [Website source](https://github.com/Ascaronus/RAG-Website)

[![M8ven Score](https://m8ven.ai/badge/mcp/ascaronus/rag)](https://m8ven.ai/mcp/ascaronus/rag?s=readme)
[![Listed in ToolIndex](https://toolindex.org/badges/toolindex.svg)](https://toolindex.org/)

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue" alt="Apache 2.0 license"></a>
  <a href="https://github.com/Ascaronus/RAG/releases"><img src="https://img.shields.io/github/v/release/Ascaronus/RAG?sort=date&amp;display_name=tag&amp;color=0969b4" alt="Latest release"></a>
  <img src="https://img.shields.io/badge/self--hosted-yes-2e8b57" alt="Self-hosted">
  <img src="https://img.shields.io/badge/GPU-not_required-2e8b57" alt="No GPU required">
  <img src="https://img.shields.io/badge/integrations-MCP%20%7C%20REST-555555" alt="MCP and REST">
</p>

**Find the right information in your code, documentation, issues and test cases — and give your AI assistant the context it needs.**

RAG is a self-hosted, open-source search service for developers, QA engineers, DevOps teams and anyone who works with technical information. Connect your existing tools, and RAG builds a searchable index that stays up to date automatically.

Run it on your own computer or server. The search service itself requires no dedicated GPU, paid search API or generative language model.

[Features](#features) · [Advantages](#advantages) · [Quick start](#quick-start) · [Connect an AI assistant](#connect-an-ai-assistant) · [Documentation](#documentation) · [Releases](https://github.com/Ascaronus/RAG/releases)

## Why use RAG?

Project knowledge is often scattered across GitHub, Jira, Confluence, test management tools and logs. Finding the right piece of information takes time. AI assistants face the same problem: they need relevant context before they can help with a task.

RAG provides a single place to search those sources, without having to upload an entire repository or copy pages of documentation into every conversation. It returns matching excerpts with links to their original sources, so you can inspect the evidence yourself.

Use it as a standalone search API or as a knowledge retrieval layer for your favorite AI assistant. **You choose the AI model; RAG handles the search.**

## What can I do with it?

| If you work with… | Try searching for… |
|---|---|
| Software development | Where is the payment callback validated? |
| QA and testing | Which test cases cover failed payments? |
| DevOps and infrastructure | Where is the backup configuration documented? |
| Support and incident investigation | Are there known issues related to this error? |
| Product and business analysis | Where are the requirements for order cancellation? |
| AI agents | Find the code, issues and documentation relevant to this task. |

These are example queries, not preloaded content or generated answers. The results depend on the sources you connect.

## Connect the tools you already use

| Source | Searchable content |
|---|---|
| **Development platforms** | GitHub, GitLab, Bitbucket, Azure DevOps, Gitea — repository code and configuration files, issues and pull requests |
| **Trackers and knowledge bases** | YouTrack (including PDF/Office attachments), Jira, Confluence, Linear, Notion, ServiceNow — issues, pages, technical documentation and knowledge base articles |
| **Test management** | Kiwi TCMS, Qase, TestRail — test cases and test runs |
| **Logs and incidents** | Configured local log files, Grafana Loki, Sentry — log entries and error reports |
| **Search and databases** | Elasticsearch, OpenSearch, PostgreSQL, MySQL — index documents and database schemas |
| **Files and storage** | Local files, Obsidian, S3 / MinIO, Nextcloud, SharePoint, Google Drive — text/code files, PDF and Office documents |
| **Messaging** | Slack, Microsoft Teams, Discord, Telegram, Mattermost — channel and chat messages (one document per channel- or chat-day; Mattermost — one document per message) |
| **Web** | Web pages from an allowlist and RSS / Atom — page text and feed items |
| **REST APIs** | Any REST API through the universal connector: endpoints, auth, pagination and field mapping are declared in a JSON config — records without per-vendor code |

Each source is enabled with its own environment variables; the full source list with per-source configuration details is in [docs/SOURCES.md](docs/SOURCES.md). Only configured sources are indexed. You can add your own connector without rewriting the search engine. You can also group sources into separate knowledge bases and filter searches by project or knowledge base.

## How it works

1. **Connect:** choose the sources you want to search.
2. **Index:** RAG processes the text and builds a searchable index.
3. **Search:** a person, application or AI agent submits a query via REST or MCP.
4. **Retrieve:** RAG returns ranked excerpts, source identifiers and links.

![RAG architecture](assets/brand/rag-architecture.png)

The search combines meaning-based matching with keyword matching, including file names and paths. This helps find both conceptually related passages and exact technical terms. Queries that name an exact identifier, such as a ticket ID like `TB-61`, boost the matching document into the top results (exact identifier boost, `RAG_EXACT_ID_BONUS`); queries without identifiers are unaffected.

> RAG stands for Retrieval-Augmented Generation. This project implements only the retrieval part: it does not generate answers or run a chat LLM. It uses a compact embedding model to represent text for search. An external AI assistant can use the retrieved excerpts to generate an answer, but search relevance and AI-generated conclusions are not guaranteed to be correct.

![RAG demo: connect an AI agent via MCP](assets/rag-demo-preview.gif)

## Features

### Search and knowledge freshness

| Feature | Why it matters |
|---|---|
| Hybrid, multilingual search | Finds both conceptual matches and exact terms (BM25), combines rankings (RRF), and considers file paths and titles. The default model supports English, Russian and Serbian, among other languages. |
| File relationships and reranking | Search can take relationships between files into account and optionally refine the relevance of retrieved results with a reranker. |
| Measurable search quality | Ranking parameters are calibrated on a labeled set of 234 queries; evaluation tools and benchmarks are included. |
| Automatic indexing | Checks for changes every five minutes by default, reprocesses only changed content and preserves progress through failures. The interval and active hours, including overnight windows, are configurable. |
| Automatic deduplication | Identical text is not embedded twice; stale copies are cleaned up from the index. |
| Adaptive text splitting | An optional mode tries to split code and documents at natural boundaries rather than in the middle of a function or section. |
| Automatic splitting of oversized files | A document that would exceed the per-file chunk cap is split into virtual parts at top-level headings (markdown/HTML H1-H2, RST sections, top-level code definitions), so the whole file is indexed instead of having its tail trimmed. The split is deterministic, so point ids stay stable across runs. Details: [docs/INDEXING.md](docs/INDEXING.md). |
| Multiple embedding models | Plan several embedding models: the indexer writes every chunk into each model's own Qdrant collection, and a search can query one model or fan out over several and merge the results — without stopping the stack. Details: [docs/INDEXING.md](docs/INDEXING.md). |
| Zero-downtime reindexing | `RAG_BLUEGREEN` rebuilds the index into a new versioned collection and switches the Qdrant alias atomically: a full re-index or an embedding-model change never stops search, and the previous index is kept for a one-command rollback. Off by default. Details: [docs/INDEXING.md](docs/INDEXING.md). |
| Context budget | A configurable budget for retrieved excerpts (2,048 tokens by default) is measured with a tokenizer rather than estimated from text length. |
| Query caching | An optional cache serves repeated requests within a configured lifetime without recomputing embeddings or querying Qdrant again. |

**Optional history indexing.** RAG can also index the history of your git repositories — old commits and branches — alongside the current state. The feature is off by default, and index growth is controlled by a retention policy that is configured together with enabling it. Details: [docs/INDEXING.md](docs/INDEXING.md).

**Access scopes for API keys.** RAG supports optional named API keys with allow-lists over knowledge bases, sources and repositories. The feature is off by default: the configured API keys keep working as before, with full access. A scoped key that explicitly requests data outside its scope receives HTTP 403. Scoped keys are created and revoked from the management panel through the key-management API (`/control/acl/keys`) and take effect without restarting the API (hot reload). Details: [docs/AGENTS.md](docs/AGENTS.md).

**MCP client identity.** The MCP server forwards each client's own RAG API key to the search API instead of always using the first configured key: over streamable HTTP the client presents its key with `Authorization: Bearer <key>` or `X-API-Key`, over stdio the key comes from the client's environment (`RAG_MCP_API_KEY`). Keyless requests fall back to the service key and are journaled as `mcp-anon`; `RAG_MCP_REQUIRE_KEY=on` rejects them with HTTP 401. Scoped keys work over MCP exactly as over REST. Details: [docs/AGENTS.md](docs/AGENTS.md).

### Integrations and infrastructure

| Feature | Why it matters |
|---|---|
| Extensible sources | Enable or disable sources through configuration; disabling a source removes its data from the index. Custom connectors share the indexing machinery. |
| Separate knowledge bases | Group content by project or team and narrow searches using filters. This is not a substitute for access control. |
| Multi-tenancy and quotas | Per-tenant index isolation behind `RAG_TENANT_ISOLATION` ([ADR-0001](docs/adr/0001-per-tenant-index-isolation.md)), per-principal rate limits and token quotas, and per-tenant backup tooling (`python -m rag.backup`). Off by default. |
| Agent memory (optional) | Agents and clients can save verified lessons: versioned JSON records with a draft → confirmed lifecycle, explicit confirm/revoke operations, hybrid dense + BM25 search over confirmed experience, contradiction review links for authorized reviewers, reuse feedback that never mutates the record, and per-key rights (`read`/`write`/`confirm`/`revoke`). Off by default (`RAG_LESSONS_ENABLED`); an opt-in client-side collector in the Python SDK turns task events into lesson drafts automatically, and a CLI-agnostic bridge with ready-to-use hooks (Claude Code, Codex, Gemini CLI) and an OpenCode plugin collects session experience from CLI agents ([CLI setup](https://ragengine.dev/en/examples/agent-lessons.html)). In the current session, the agent asks whether to publish, revoke or keep the draft. The owner chooses the access scope and explicitly approves publication. Decision: [ADR-0004](docs/adr/0004-agent-memory-lessons.md). |
| REST, MCP and SDKs | Connect AI agents and custom applications: the MCP server exposes 20 tools, 2 resources and 2 prompts ([MCP guide](docs/MCP.md)); Python and TypeScript clients and ready-to-use configuration snippets come from the management API. |
| Qdrant or SQLite | Use Qdrant as the default vector store or choose SQLite for smaller installations, subject to its limitations. |
| Swappable search components | Embedding backends (the local model or an external OpenAI-compatible API), the reranker and document processors sit behind provider interfaces and a registry, so a component can be replaced without touching the search core. Document formats (ODF, RTF, EPUB, images through an OCR endpoint) plug in the same way. Details: [docs/PROVIDERS.md](docs/PROVIDERS.md). |
| External retrieval engines | `POST /search` can route to the built-in pipeline and/or external RAG engines behind one versioned retrieval contract: a provider plan, parallel fan-out under a shared deadline, a circuit breaker, an ACL gate before any outbound call, and merged results (cross-provider dedup + RRF). Switching engines is configuration, not code; without a plan the response shape stays byte-for-byte unchanged. Details: [docs/RETRIEVAL.md](docs/RETRIEVAL.md). |
| Unified document pipeline | PDF, Office (DOCX/XLSX/PPTX), ODF, RTF and EPUB feed one text pipeline: document metadata (title, author, dates) becomes searchable, PDF pages carry markers, and Excel formulas are extracted together with cached values; scanned pages and embedded Word images are recognized through an optional OCR endpoint — any external service or the bundled local Tesseract sidecar (compose profile `ocr`). Details: [docs/INDEXING.md](docs/INDEXING.md). |
| Distributed indexing | Multiple indexing workers can share source processing when needed. |
| Management and observability | Service and resource management APIs, audit logs, metrics, notifications, backups and restore. See the management section below. |

## Advantages

- **Independent of generative LLMs.** Search does not require a chat model; use local or cloud AI assistants, or call the API directly.
- **Verifiable results.** The service returns excerpts from configured sources with identifiers and links rather than generating answers.
- **Self-hosted and GPU-free.** Indexing and search run on CPU, with configurable CPU and memory limits.
- **Configuration without code changes.** Set sources, search parameters and management users through configuration; ready-to-use snippets simplify client setup.
- **Operational transparency.** Service status, resource usage, errors, request metrics and management audits help diagnose problems.
- **Flexible deployment.** Docker Compose, Linux and Windows scripts, TAR and DEB packages, and a Helm chart for Kubernetes. Service images are published to GitHub Container Registry (GHCR) on tagged releases.
- **Open source.** The Apache License 2.0 lets you use, adapt and extend the service for your own needs.

## Quick start

### Requirements

- Docker with Docker Compose v2 and Git for the source-based installation.
- An ordinary CPU; no dedicated graphics card.
- Around 4 GiB of available RAM may be enough for a small installation with reduced service limits. The documented default container limits total about 10.25 GiB RAM and 2.7 CPU cores. Actual usage depends on the indexed data, models and workload; allow additional memory for the host OS.

### Install on Linux or a compatible shell

Clone the repository and create your local configuration:

```bash
git clone https://github.com/Ascaronus/RAG.git
cd RAG
cp .env.example .env
chmod 600 .env
```

Open `.env` and set the following values:

| Variable | Value |
|---|---|
| `QDRANT_API_KEY` | A strong, random secret for the vector database |
| `RAG_API_KEYS` | A different strong, random secret for the search API |
| `RAG_REPOS` | Repositories in `owner/repo` format, e.g. `Ascaronus/RAG` (the default branch is indexed) |
| `GITHUB_TOKEN` | Required for private GitHub repositories; optional for public ones |

Start the services:

```bash
docker compose up -d --build
```

The first indexing cycle starts automatically. Check whether the search API is responding:

```bash
curl -sS http://127.0.0.1:8080/health
```

A healthy API does not necessarily mean the first indexing cycle has finished. Check the indexing status and try a search:

```bash
read -rsp "Search API key: " RAG_KEY; echo
curl -sS -X POST http://127.0.0.1:8080/status \
  -H "x-api-key: $RAG_KEY"

curl -sS -X POST http://127.0.0.1:8080/search \
  -H "x-api-key: $RAG_KEY" \
  -H "Content-Type: application/json" \
  -d '{"query":"How does indexing work?", "top_k":3}'
unset RAG_KEY
```

Use one of the keys configured in `RAG_API_KEYS`. If indexing has just started, wait for the source to be indexed before testing search results.

### Other installation options

| Platform / method | Where to start |
|---|---|
| Linux | [Installation script](scripts/install.sh) |
| Windows + Docker Desktop | [PowerShell installation script](scripts/install.ps1) |
| Ubuntu / Debian | [.deb packages](https://github.com/Ascaronus/RAG/releases) |
| Linux archive | [.tar.gz packages](https://github.com/Ascaronus/RAG/releases) |
| Kubernetes | [Helm chart](deploy/k8s/) |

Installation scripts generate the service secrets for you. See the [installation reference](docs/INSTALLATION.md) for the full procedure.

## Connect an AI assistant

RAG supports [Model Context Protocol (MCP)](https://modelcontextprotocol.io/) for tools such as Claude, Cursor and OpenCode, and REST for custom applications.

| Connection | Default address / location |
|---|---|
| MCP (Streamable HTTP) | `http://127.0.0.1:8081/mcp` |
| REST API | `http://127.0.0.1:8080` |
| Management API | `http://127.0.0.1:8082` |
| Python and TypeScript SDKs | [`sdk/`](sdk/) |

The MCP server provides 20 tools, 2 resources and 2 prompts — search over code, issues, test cases, documents and logs, full document retrieval, the paginated document inventory and related documents, index and source status, knowledge-base overview, plus six agent-memory tools (save / search / update / confirm / invalidate lessons and reuse feedback, active when the API has `RAG_LESSONS_ENABLED`); the full list is in the [MCP guide](docs/MCP.md) and the tool set is configurable. The management API can return ready-to-use client configuration snippets via `GET /connection`.

Using Ollama, LM Studio or another model provider? Connect RAG through an agent or application that supports MCP or REST. RAG does not replace your model runner.

For setup instructions, see the [MCP guide](docs/MCP.md), [AI integrations](docs/integrations.md) and the [agent guide](docs/AGENTS.md).

## Management, monitoring and security

The service includes tools for operational control:

- Inspect service status, indexing progress, search latency, errors, CPU and memory usage.
- Pause or resume indexing, trigger a full reindex and switch the optional reranker.
- Adjust supported resource limits without restarting containers; management actions are audited.
- Receive indexing notifications via Telegram or signed webhooks.
- Export metrics to Prometheus, use the included Grafana dashboard and integrate logs with Loki.
- Back up and restore Qdrant data, indexer state and configuration using the provided scripts or the `python -m rag.backup` module (per-tenant snapshots); details: [docs/BACKUP-RESTORE.md](docs/BACKUP-RESTORE.md).

**Current UI status:** this repository includes the management backend and its APIs. A graphical web frontend is not included.

Search access is protected by API keys; management access supports roles and a separate sensitive-data permission. Secret filtering is built into indexing and logging. Keep MCP and management endpoints on localhost, a trusted private network or behind an authenticated proxy. An exposed management service is especially sensitive because it uses the Docker socket.

## Documentation

Guides for installing, configuring, operating and extending RAG.

> The detailed documentation in `docs/` is primarily in Russian.

| Guide | Description |
|---|---|
| [Documentation hub](docs/README.md) | Find the right guide for your task |
| [Quick start](docs/QUICKSTART.md) | Start the service and run your first search |
| [Installation](docs/INSTALLATION.md) | Linux, Windows, Docker, packages and Kubernetes |
| [Architecture](docs/ARCHITECTURE.md) | Components, service interactions and diagrams |
| [ADR-0001: Per-tenant index isolation](docs/adr/0001-per-tenant-index-isolation.md) | Design record: separate Qdrant collections per tenant |
| [ADR-0002: No new services for multi-tenancy](docs/adr/0002-no-new-services-for-multi-tenancy.md) | Design record: multi-tenancy stays within the existing services |
| [ADR-0003: Universal retrieval provider interface](docs/adr/0003-universal-retrieval-providers.md) | Design record: one versioned contract for the built-in pipeline and external RAG engines |
| [Configuration](docs/CONFIGURATION.md) | Environment variables and configuration examples |
| [REST API](docs/API.md) | Endpoints, request and response examples |
| [MCP](docs/MCP.md) | Connect AI assistants and MCP clients |
| [Data sources](docs/SOURCES.md) | Supported sources and how to configure them |
| [Custom connectors](docs/CONNECTORS.md) | Extend the service with new data sources |
| [Search engine](docs/SEARCH.md) | Semantic and hybrid search, ranking and caching |
| [Indexing](docs/INDEXING.md) | Data processing, deduplication and update schedules |
| [Providers](docs/PROVIDERS.md) | Swappable embedding backends, reranker and document processors |
| [Retrieval providers](docs/RETRIEVAL.md) | Universal interface: the built-in pipeline and external RAG engines under one contract |
| [Monitoring](docs/MONITORING.md) | Metrics, logs, Grafana, Prometheus, Loki and notifications |
| [Service control](docs/CONTROL.md) | Service operations and indexing control |
| [Web panel backend](docs/WEB-PANEL.md) | Management API, authentication and permissions |
| [Security model](docs/SECURITY.md) | Keys, roles, access control, auditing and credential storage |
| [System resources](docs/RESOURCES.md) | Hardware requirements, CPU, RAM and resource limits |
| [Backup and restore](docs/BACKUP-RESTORE.md) | Create backups and recover data |
| [Troubleshooting](docs/TROUBLESHOOTING.md) | Diagnose and resolve common problems |
| [Development](docs/DEVELOPMENT.md) | Repository structure and local development |
| [Testing](docs/TESTING.md) | Automated tests, benchmarks and search evaluation |
| [Benchmarks and measurements](docs/BENCHMARKS.md) | Methods and results of performance and search-quality measurements |
| [Agent guide](docs/AGENTS.md) | Instructions for AI agents |
| [FAQ](docs/FAQ.md) | Frequently asked questions |
| [Integrations](docs/integrations.md) | 21 integrations: MCP clients, model runtimes, frameworks, status matrix and automated checks |

**Project information:** [Contributing](CONTRIBUTING.md) · [Security policy](SECURITY.md) · [Privacy Policy](PRIVACY.md) · [Change plan](CHANGE-PLAN.md) · [License](LICENSE) · [Releases](https://github.com/Ascaronus/RAG/releases)

**Technical resources:** [Environment reference](.env.example) · [Grafana resources](deploy/grafana/) · [Benchmarks](bench/README.md) · [Search evaluation](eval/README.md)

The stack is built with Python, FastAPI, FastEmbed/ONNX, Qdrant (or SQLite), MCP and Docker. It includes automated tests, search-quality evaluation tools and performance benchmarks.

## Contributing

Have an idea for a new source, an integration, a search improvement or a simpler setup? Feedback, bug reports and pull requests are welcome.

Start with the [contribution guide](CONTRIBUTING.md), open an [issue](https://github.com/Ascaronus/RAG/issues) or see the [security policy](SECURITY.md) for responsible vulnerability reporting.

If RAG helps you with your work, consider giving the repository a star. It helps other people discover the project.

## License

Copyright © 2026 Igor Demin.

This project is licensed under the Apache License 2.0.
See the [LICENSE](LICENSE) file for details.

## Contact

**Igor Demin** — project maintainer.

- GitHub: [@Ascaronus](https://github.com/Ascaronus)
- Email: [vicommsk@gmail.com](mailto:vicommsk@gmail.com)
- Discord: @giper_kh
- Phone: +381638854907
