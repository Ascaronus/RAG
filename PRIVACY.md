# Privacy Policy

**RAG** — self-hosted semantic and hybrid retrieval engine for code, documents, tasks and test cases.

This document describes how the RAG project handles data. It applies to the RAG software (REST API, MCP server, web panel, indexer) and to the official project website.

Last updated: December 27, 2026

## 1. Introduction

### Purpose

The purpose of this policy is to explain to users and administrators how the RAG project handles data: what data is processed, where it is stored, who controls it, and what mechanisms exist for its protection, retention and deletion.

### Project description

RAG is a retrieval-only system. It indexes content configured by the operator (repositories, documents, tasks, test cases, web pages, log files), builds a local vector index, and serves search results over a REST API, an MCP server and a web panel. RAG does not contain a language model: it generates no text with AI services and sends no content to any AI provider. Embedding and reranking models run locally on the machine where RAG is deployed.

RAG is distributed under the Apache License 2.0. See the `LICENSE` file in the repository root.

### Scope

This policy covers:

- the RAG software as deployed by an operator (self-hosted instances);
- the official project website at `https://ragengine.dev/`.

This policy does not cover third-party systems that an operator connects to RAG (such as GitHub, GitLab, YouTrack, Jira, Confluence or Kiwi TCMS). Those systems have their own privacy practices, governed by their own operators and providers.

## 2. Self-hosted Architecture

RAG is designed for self-hosting. An operator deploys RAG on infrastructure they control, typically with Docker Compose:

- a Qdrant vector database service (or a SQLite file backend for small deployments);
- an indexer service that pulls content from configured sources;
- a REST API service;
- an MCP server service;
- an optional web panel service.

All indexed content, vectors, metadata, journals and caches are stored on the operator's infrastructure, in Docker volumes on the machine where RAG runs. The RAG project, its developers and its maintainers do not operate any central server, do not receive copies of operator data, and have no access to deployed instances.

### Responsibility split

- **The developer** provides the software, its documentation, and the default configuration. The developer does not process operator data and cannot access it.
- **The operator (administrator)** decides which sources to index, configures credentials, controls network exposure, manages access, performs backups and deletes data. The operator is the controller of the data they choose to index.

If an operator indexes content that contains personal data, the operator is responsible for the legality of that indexing under applicable law. RAG provides no automated compliance tooling and makes no compliance claims.

## 3. Data Collection

RAG collects no data by itself. Everything RAG processes is configured explicitly by the operator through environment variables. If a source is not configured, it is not read.

The data categories RAG can process, all of them operator-configured:

- **Indexed repositories**: text files (code, Markdown, configuration, documentation) of git repositories configured by the operator. Only file types and paths allowed by the indexer configuration are read; secret store files are excluded automatically.
- **Documents**: text extracted from document attachments of configured task trackers (PDF, DOCX, XLSX, PPTX), pages of configured wiki spaces, and pages from an explicit whitelist of URLs. Arbitrary crawling is not performed; only whitelisted URLs are fetched, and `robots.txt` is respected.
- **Tasks and test cases**: issues, comments and metadata from configured task trackers; test cases and test runs from configured test management systems.
- **Metadata**: source type, repository or host, file path, commit identifier, document title, URL, chunk number, token count. Metadata is stored together with the indexed text in the local index.
- **Search queries**: the full text of a search query is not stored. The event journal keeps only a sanitized preview of up to 120 characters, with secret-like values removed, plus the key name that made the request, filters and duration.
- **System logs**: container stdout (service progress, statistics, errors) and a local JSONL event journal (search events, indexing events, errors). Secrets are scrubbed from journal entries; full documents and full query texts are never written to the journal.
- **User data**: web panel user names and password hashes (PBKDF2-HMAC-SHA256, 200000 iterations; plaintext passwords are never stored). Logins of comment authors in indexed tracker content become part of the indexed corpus, because that content is indexed as-is.
- **Agent lessons (optional)**: when the agent-memory feature is enabled (`RAG_LESSONS_ENABLED`, off by default), API clients may store lesson records through the REST API, MCP tools or the SDK: title, context, solution, result, errors and anti-patterns, tags, evidence references, author name, knowledge-base and repository scope, confidence, status, timestamps, TTL and revision history. The content is supplied by clients; RAG does not extract lessons from anywhere on its own and does not evaluate their truth.

## 4. Data Processing

Data processing happens entirely on the operator's infrastructure:

- **Indexing**: the indexer pulls content from configured sources, splits it into chunks, removes secret-like values from the text before chunking, and computes embeddings.
- **Vector representations**: each chunk is converted to a 384-dimensional vector by a local embedding model (a multilingual MiniLM model run through FastEmbed/ONNX on CPU). Model weights are stored locally in a cache volume. No content is sent to any embedding service.
- **Semantic search**: a query vector is compared against stored vectors in the local database.
- **Hybrid search**: a lexical (BM25) channel runs in parallel with the semantic channel; results are fused. An optional reranking cross-encoder also runs locally and is disabled by default.
- **MCP request handling**: the MCP server exposes read-only tools (search, index/source status, source and knowledge-base listings); when the optional agent-memory feature is enabled, it also exposes lesson tools that include write operations (save, update, confirm, invalidate), enforced with the same access control as the REST API. A client may present its own API key; the server forwards it to the REST API, which enforces access control. By default the MCP key requirement is disabled, and keyless requests are served with the service key and marked in the journal as anonymous-channel requests.
- **Local and external components**: embedding and reranking are local. The only network downloads are model weights from Hugging Face at image build time or first start (these downloads contain no user data and are not telemetry). There are no external AI service calls anywhere in the product.

## 5. Data Storage

All data is stored on the operator's infrastructure:

- **Qdrant**: the dense collection stores chunk vectors together with a payload that includes the chunk text (truncated to 8000 characters), source, repository, path, commit, title and URL. The lexical collection stores no text: only hashed terms and a mirror of key metadata. With tenant isolation enabled, each knowledge base gets its own pair of collections.
- **SQLite backend**: for small deployments, a single SQLite file (`rag.sqlite`) stores points, payloads and the FTS5 lexical index instead of Qdrant.
- **Local file storage**: repository clones (cache), indexer state, file graph, and optionally the API key access-control file. All of this lives in Docker volumes on the host.
- **Agent lessons store (optional)**: when the agent-memory feature is enabled, lesson records live in a versioned JSON file on a dedicated Docker volume (`rag-lessons`); the API service is the only writer and writes atomically with a `.bak` backup. The dense `lessons` collection is only a search accelerator: it stores vectors of lesson texts plus a minimal payload (knowledge base, repository, status) and no lesson text. Lesson searches are not cached.
- **Caching**: the search result cache is in-memory, disabled by default, and not persistent. The embedding model cache is a local volume.
- **Query history**: there is no query history. Only the event journal described in section 3 exists, with sanitized 120-character previews.
- **Backups**: backups are manual and operator-initiated. Two mechanisms exist: a full-instance backup script (Qdrant snapshots, indexer state, and the `.env` file with mode 600) and a per-tenant backup tool (Qdrant snapshots plus optional side files, with checksums; its manifest contains no secrets). Backup archives are created on infrastructure chosen by the operator and are the operator's responsibility. The agent-lessons volume is not part of either mechanism; when the feature is enabled, the operator must back it up separately.

## 6. Credentials and Secrets

RAG handles the following credential categories, all supplied by the operator:

- API keys for the search API (`RAG_API_KEYS`, `RAG_API_KEY`);
- the Qdrant service key (`QDRANT_API_KEY`);
- connector tokens and accounts for configured sources (for example `GITHUB_TOKEN`, `YOUTRACK_TOKEN`, `GITLAB_TOKEN`, `JIRA_TOKEN`, `CONFLUENCE_TOKEN`, `KIWI_USER`/`KIWI_PASSWORD`, web connector basic-auth credentials);
- web panel users (`RAG_WEB_USERS`, stored as PBKDF2 password hashes) and the session signing secret (`RAG_WEB_SESSION_SECRET`);
- optional integration secrets: OCR endpoint key (`RAG_OCR_API_KEY`), webhook signing secret (`RAG_WEBHOOK_SECRET`), Telegram bot token (`RAG_TELEGRAM_BOT_TOKEN`).

How secrets are handled:

- Secrets live in the `.env` file on the host (recommended mode 600) and are passed into containers through the container environment. They are not stored in data volumes.
- Secret-like values are detected and removed from indexed text before chunking; files that typically store secrets are excluded from indexing by name and path.
- Known secret values are redacted from error messages and log output. Connector tokens are kept in memory only and are never written to logs or exceptions.
- Web panel sessions use a signed HttpOnly cookie with `SameSite=Strict`; the `Secure` flag is enabled only when the operator turns it on.
- This policy never discloses actual secret values; only variable names are referenced.

## 7. Third-party Services

RAG integrates with external systems only as configured by the operator. All integrations are read pulls from hosts the operator configures, and all outbound channels are disabled by default.

- **GitHub**: cloning of configured repositories. Purpose: indexing repository content. Data transmitted: git clone/pull traffic to github.com, authenticated with `GITHUB_TOKEN` if set (without a token, only public repositories can be indexed). Optional; activated by listing repositories in the indexer configuration.
- **GitLab**: REST API reads of configured projects. Purpose: indexing project files. Data transmitted: API requests with a personal access token to the configured GitLab host. Optional; activated by `GITLAB_TOKEN` and a project list.
- **YouTrack**: REST API reads of configured issues, comments and attachments. Purpose: indexing tasks and their attachments. Data transmitted: API requests with a permanent token to the configured YouTrack host. Optional; activated by `YOUTRACK_TOKEN` and a scope. Attachment signed URLs are deliberately not stored.
- **Jira / Confluence**: REST API reads of configured issues and pages. Purpose: indexing tasks and wiki pages. Data transmitted: API requests with bearer tokens to the configured hosts. Optional; activated by URL, token and scope.
- **TCMS (Kiwi TCMS)**: JSON-RPC reads of test cases and test runs. Purpose: indexing test management data. Data transmitted: login and requests to the configured TCMS host; the password is kept in memory only. Optional; activated by URL and credentials.
- **Web pages**: fetching of an explicit URL whitelist. Purpose: indexing page text. Data transmitted: HTTP requests to whitelisted URLs, optional basic-auth header. Optional; activated by the URL whitelist.
- **OCR services**: no local OCR is bundled. If configured, scanned PDF bytes are sent to an external OCR endpoint (`RAG_OCR_URL`) for text extraction. Optional; disabled by default; the API key is never included in error messages.
- **Webhooks (outbound only)**: one POST per indexing cycle with cycle statistics or an error text, optionally signed with HMAC-SHA256. Purpose: operator notifications. Optional; disabled by default; no inbound webhook receivers exist.
- **Telegram**: one plain-text message per indexing cycle with counters or an error summary. Purpose: operator notifications. Optional; disabled by default; document contents are never included.
- **Hugging Face**: model weight downloads at image build time and first start. Purpose: providing the local embedding model. No user data is involved.

No other external services are used. The project contains no analytics SDKs and performs no phone-home requests.

## 8. Telemetry and Analytics

The self-hosted RAG software has no telemetry or analytics:

- The product sends no usage data, no diagnostics and no content to the developer or to any third party.
- There are no analytics SDKs in the dependencies, no tracking scripts, and no crash reporters.
- The only outbound network activity is: reads from operator-configured sources, the optional outbound channels described in section 7, and model weight downloads.

Built-in diagnostics stay local:

- the `/metrics` endpoint serves aggregate counters derived from the local event journal (request counts, error rates, durations, token counts) and indexer heartbeat state. It requires an API key and contains no query texts.
- The event journal itself is stored locally and is not transmitted anywhere by the product.

GitHub Pages hosts ragengine.dev. When enabled, Cloudflare Web Analytics collects page views and performance metrics from website visitors without analytics cookies. This does not add telemetry to self-hosted RAG installations. See https://www.cloudflare.com/privacypolicy/ and GitHub’s privacy statement.

## 9. Data Retention

The project defines fixed retention only where automation exists; elsewhere retention is controlled by the operator:

- **Event journal**: daily files are removed automatically after `RAG_EVENTS_RETENTION_DAYS` (default 7 days).
- **Git history points** (only when history indexing is enabled): at most `RAG_HISTORY_KEEP` versions per branch/path pair (default 20); age-based cleanup is disabled by default (`RAG_HISTORY_MAX_AGE_DAYS` = 0).
- **Current index points**: no TTL and no automatic expiry. Points live until their source is removed or the affected files disappear from a source (orphan sweep).
- **Agent lessons (optional)**: records are never deleted automatically. Records with a TTL stop appearing in search results after expiry but remain in the store; revocation marks a record as revoked, excludes it from results and deletes its dense point. Revision history is capped at 50 revisions per record.
- **Qdrant snapshots created on the server**: not deleted automatically.
- **Control-plane audit log and backup archives**: not cleaned automatically; the operator decides how long to keep them.

No other fixed retention periods exist. Operators should define their own retention and cleanup routines for snapshots, backups and audit logs.

## 10. Data Deletion

Deletion mechanisms that exist in the product:

- **Removing a source**: when a repository or external source is removed from the configuration, the indexer deletes all of its points from the index, including its history points for git sources.
- **Removed or changed files**: the orphan sweep runs every indexing cycle and deletes points whose files no longer exist in the source state.
- **Full reindex**: a control-plane trigger can reset indexer state and rebuild the index; stale points are then removed by the sweep.
- **Agent lessons (optional)**: the invalidate operation revokes a record — it is excluded from search results and its dense point is deleted; the record itself remains in the store. Complete deletion is removing the lessons store file or the `rag-lessons` volume.
- **Complete instance removal**: there is no dedicated purge script. The standard path is Docker tooling: stop the services and remove the data volumes (Qdrant data, repository cache, event journal, control plane, model cache, agent lessons store) and the `.env` file on the host. For the SQLite backend, removing the database file achieves the same.
- **Backups**: backup archives are deleted manually by the operator.

Because backups and snapshots are operator-managed, deleting indexed data from the live instance does not automatically delete existing backups. Operators must remove backup copies separately when required.

## 11. Data Security

Mechanisms that are implemented and active by default:

- **API authentication**: an API key is required for the search, lessons, status and metrics endpoints; unknown or missing keys are rejected. The service refuses to start without any configured key, and placeholder keys are rejected.
- **Web panel authentication**: user names with PBKDF2 password hashes, a mandatory session signing secret (the panel refuses to start without it), signed HttpOnly `SameSite=Strict` session cookies, login throttling (10 failed attempts per 5 minutes per IP), and server-side role checks (`view`/`manage` plus a separate `sensitive` permission).
- **Network exposure**: by default the API, MCP and panel bind to loopback only; Qdrant is not published to the host network at all and requires its API key.
- **Secret protection**: secret scrubbing before indexing, redaction in logs and error messages, exclusion of secret store files, and connector tokens kept in memory only.
- **Journal privacy**: the event journal stores sanitized 120-character query previews, never full queries or documents; entries older than the retention window are deleted automatically.

Mechanisms that exist but are optional (disabled by default):

- requiring an API key for MCP requests (`RAG_MCP_REQUIRE_KEY`);
- scoped API keys with knowledge base, source and repository restrictions (`RAG_ACL_FILE`); an optional per-key `rights` field (read/write/confirm/revoke) in the same file restricts the agent-memory operations a key may perform — without the field a key holds all rights;
- the agent-memory feature (`RAG_LESSONS_ENABLED`), off by default;
- tenant isolation with separate collection pairs per knowledge base (`RAG_TENANT_ISOLATION`);
- rate limiting and daily token quotas (`RAG_RATE_LIMIT_RPM`, `RAG_QUOTA_TOKENS_PER_DAY`);
- the `Secure` flag on panel session cookies (`RAG_WEB_COOKIE_SECURE`).

Known limitations, stated honestly:

- The application does not terminate TLS itself. Transport protection is the operator's responsibility: place RAG behind a reverse proxy with TLS, or use a private network or tunnel.
- The application does not set additional security headers (for example `X-Frame-Options`) and has no CORS configuration.
- The web panel can control the local Docker daemon through a mounted socket, which is a root-equivalent capability. It is mitigated by an operation allow-list and by keeping the panel off the public internet, but operators must treat panel access as highly privileged.
- No security mechanism can guarantee absolute protection. RAG is designed with defense in depth, but the security of a deployed instance depends on the operator's configuration, infrastructure and updates.

## 12. User and Administrator Responsibilities

The operator of a self-hosted RAG instance is responsible for:

- **Infrastructure**: deploying RAG on trusted infrastructure, keeping the system and its base images updated, and controlling network exposure.
- **Access management**: creating and rotating API keys, panel users and connector credentials; restricting who can reach the API, MCP and panel; enabling optional mechanisms (scoped keys, tenant isolation, rate limits, MCP key requirement) as needed.
- **Credential protection**: storing `.env` with restrictive permissions, not committing it to version control, and rotating secrets if exposure is suspected. Note that full-instance backup archives include the `.env` file and must be protected accordingly.
- **External integrations**: deciding which sources and outbound channels to enable, and reviewing what data each configured integration transmits.
- **Backups**: creating, storing (ideally encrypted) and deleting backup copies in line with their own policies.
- **Data deletion**: removing indexed data, snapshots and backups when required, including backups of data deleted from the live instance.
- **Legal compliance**: ensuring that indexing the chosen content complies with applicable law, including data protection law for any personal data present in the indexed corpus.

The developer provides the software under the Apache License 2.0 "as is", without warranties, and is not responsible for the configuration, operation or data of instances deployed by operators.

## 13. Changes to This Privacy Policy

This policy is versioned together with the software in the repository (`PRIVACY.md` for English, `PRIVACY.ru.md` for Russian). Changes are published through repository commits and releases; the "Last updated" date at the top of the document reflects the latest revision. The website section reproduces the current policy text and is updated together with the repository files. Material changes to data handling behavior will be reflected here in the same release that introduces them.

## 14. Contact

Public channels to reach the project maintainer:

- **Igor Demin** — project maintainer.
- GitHub: [github.com/Ascaronus/RAG](https://github.com/Ascaronus/RAG) (public issues and discussions)
- Email: [vicommsk@gmail.com](mailto:vicommsk@gmail.com)
- Discord: @giper_kh
- Phone: +381638854907

For security vulnerability reports, please see the `SECURITY.md` file in the repository.