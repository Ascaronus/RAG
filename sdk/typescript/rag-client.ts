/**
 * Minimal client for the RAG HTTP API (TypeScript, no dependencies).
 *
 * Usage:
 *   import { RagClient } from "./rag-client";
 *
 *   const client = new RagClient("http://127.0.0.1:8080", "...");
 *   const resp = await client.search("how does the indexer recover?", { topK: 5 });
 *   for (const hit of resp.results) {
 *     console.log(hit.rank, hit.repo, hit.path, hit.score);
 *   }
 *
 * The client is a thin wrapper over the REST contract: POST /search,
 * POST /status, GET /health, GET /metrics, GET /metrics/prometheus, and the
 * agent-memory surface (POST /lessons, /lessons/search, /lessons/update,
 * /lessons/confirm, /lessons/invalidate -- enabled on the server with
 * RAG_LESSONS_ENABLED). Every request carries the x-api-key header and the
 * X-RAG-Channel marker (runs in Node 18+, Deno, Bun and modern browsers
 * with fetch).
 */

export interface ProviderSource {
  /** The provider that produced this copy of the document. */
  provider: string;
  doc_id: string;
  url?: string;
  version?: string;
  /** 1-based place in that provider's answer. */
  rank?: number;
  /** The provider's own score (engine-local scale). */
  score?: number | null;
  title?: string;
}

export interface SearchHit {
  rank: number;
  id: string;
  score: number;
  rrf?: number;
  boost?: number;
  dense_rank: number | null;
  lex_rank: number | null;
  lex_score?: number | null;
  path: string | null;
  repo: string | null;
  chunk?: number;
  source: string | null;
  kind: string | null;
  title: string | null;
  text: string;
  commit?: string | null;
  url: string | null;
  /** Version of the indexed content (commit or engine version). */
  version?: string | null;
  /** Present in multi-provider answers: the winning provider's name. */
  provider?: string;
  /** Present when several providers returned the same document. */
  sources?: ProviderSource[];
  tokens: number;
  truncated?: boolean;
  rerank?: number;
}

export interface ProvidersSection {
  contract: number;
  requested: string[];
  used: string[];
  skipped: { provider: string; reason: string }[];
  failures: { provider: string; kind: string; message: string; status?: number | null }[];
  partial: boolean;
  options_dropped: string[];
  elapsed_ms: number;
}

export interface SearchResponse {
  query: string;
  results: SearchHit[];
  tokens: number;
  budget: number;
  hybrid: boolean;
  dense_hits: number;
  lexical_hits: number;
  merged: number;
  junk_dropped: number;
  hydrated: number;
  rerank?: Record<string, unknown> | null;
  /** Present in multi-provider answers: the routing report. */
  providers?: ProvidersSection;
  /** Always present: links the answer to the server log. */
  request_id?: string;
  /** Present only when query expansion kicked in. */
  expanded?: string[];
}

export interface SearchOptions {
  topK?: number;
  maxTokens?: number;
  filters?: Record<string, unknown>;
  hybrid?: boolean;
  /** Retrieval provider names to search (the plan's default when omitted). */
  providers?: string[];
}

// -- agent memory (lessons) ---------------------------------------------------

/** One lesson hit of POST /lessons/search (the REST JSON shape, verbatim). */
export interface LessonHit {
  rank: number;
  id: string;
  score: number;
  rrf?: number;
  dense_rank: number;
  lex_rank: number;
  title: string;
  status: string;
  revision: number;
  tags: string[];
  kb: string | null;
  repo: string | null;
  source: string;
  evidence: string[];
  author: string;
  confidence: number | null;
  created_at: string;
  updated_at: string;
  expires_at: string | null;
  context: string;
  solution: string;
  result: string;
  mistakes: string;
  tokens: number;
}

export interface LessonSearchResponse {
  query: string;
  results: LessonHit[];
  tokens: number;
  budget: number;
  hybrid: boolean;
  dense_hits: number;
  lexical_hits: number;
  merged: number;
  /** Always present: links the answer to the server log. */
  request_id?: string;
}

export interface SearchLessonsOptions {
  topK?: number;
  maxTokens?: number;
  hybrid?: boolean;
  /** Status names (one or a list); omitted = confirmed records only. */
  status?: string | string[];
  tags?: string[];
  kb?: string | string[];
  repo?: string | string[];
  minConfidence?: number;
}

export interface SaveLessonOptions {
  result?: string;
  mistakes?: string;
  tags?: string[];
  source?: string;
  evidence?: string[];
  author?: string;
  kb?: string;
  repo?: string;
  confidence?: number;
  ttlSeconds?: number;
  /** Idempotency key: a repeated save with it returns the existing record. */
  eventId?: string;
}

export interface UpdateLessonOptions {
  title?: string;
  context?: string;
  solution?: string;
  result?: string;
  mistakes?: string;
  tags?: string[];
  source?: string;
  evidence?: string[];
  author?: string;
  confidence?: number;
  ttlSeconds?: number;
}

export interface InvalidateLessonOptions {
  /** "revoked" (the server default) or "stale". */
  status?: string;
  reason?: string;
}

export interface LessonSaveResponse {
  ok: boolean;
  id: string;
  status: string;
  revision: number;
  created: boolean;
  duplicate: boolean;
  possible_duplicates: { id: string; title: string }[];
  /** Always present: links the answer to the server log. */
  request_id?: string;
}

/** The answer of /lessons/update, /lessons/confirm and /lessons/invalidate. */
export interface LessonMutationResponse {
  ok: boolean;
  /** False for an unknown or invisible id (never a 404). */
  found?: boolean;
  id?: string;
  revision?: number;
  status?: string;
  /** Always present: links the answer to the server log. */
  request_id?: string;
}

export class RagError extends Error {
  constructor(
    public readonly status: number,
    public readonly detail: string,
  ) {
    super(`HTTP ${status}: ${detail}`);
    this.name = "RagError";
  }
}

export class RagClient {
  constructor(
    private readonly baseUrl: string,
    private readonly apiKey: string,
    private readonly timeoutMs = 30_000,
    private readonly channel = "sdk",
  ) {}

  private async request<T>(
    method: string,
    path: string,
    body?: unknown,
  ): Promise<T> {
    const url = `${this.baseUrl.replace(/\/$/, "")}${path}`;
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), this.timeoutMs);
    try {
      const resp = await fetch(url, {
        method,
        signal: controller.signal,
        headers: {
          "x-api-key": this.apiKey,
          "X-RAG-Channel": this.channel,
          ...(body !== undefined ? { "Content-Type": "application/json" } : {}),
        },
        body: body !== undefined ? JSON.stringify(body) : undefined,
      });
      const text = await resp.text();
      if (!resp.ok) {
        throw new RagError(resp.status, text.slice(0, 500));
      }
      return JSON.parse(text) as T;
    } finally {
      clearTimeout(timer);
    }
  }

  /** Same transport as request(), but returns the raw body without JSON.parse. */
  private async requestText(method: string, path: string): Promise<string> {
    const url = `${this.baseUrl.replace(/\/$/, "")}${path}`;
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), this.timeoutMs);
    try {
      const resp = await fetch(url, {
        method,
        signal: controller.signal,
        headers: {
          "x-api-key": this.apiKey,
          "X-RAG-Channel": this.channel,
        },
      });
      const text = await resp.text();
      if (!resp.ok) {
        throw new RagError(resp.status, text.slice(0, 500));
      }
      return text;
    } finally {
      clearTimeout(timer);
    }
  }

  /** POST /search — the full search payload. */
  search(query: string, opts: SearchOptions = {}): Promise<SearchResponse> {
    const body: Record<string, unknown> = { query };
    if (opts.topK !== undefined) body.top_k = opts.topK;
    if (opts.maxTokens !== undefined) body.max_tokens = opts.maxTokens;
    if (opts.filters !== undefined) body.filters = opts.filters;
    if (opts.hybrid !== undefined) body.hybrid = opts.hybrid;
    if (opts.providers !== undefined) body.providers = opts.providers;
    return this.request<SearchResponse>("POST", "/search", body);
  }

  /** POST /search, but only the list of hits (convenience). */
  async searchHits(query: string, opts: SearchOptions = {}): Promise<SearchHit[]> {
    const resp = await this.search(query, opts);
    return resp.results ?? [];
  }

  /** POST /status — collection stats, facets, search config. */
  status(): Promise<Record<string, unknown>> {
    return this.request("POST", "/status");
  }

  /** GET /retrieval/providers — provider registry, capabilities and state. */
  retrievalProviders(check = false): Promise<Record<string, unknown>> {
    return this.request("GET", check ? "/retrieval/providers?check=1" : "/retrieval/providers");
  }

  /** GET /health — liveness and version. */
  health(): Promise<Record<string, unknown>> {
    return this.request("GET", "/health");
  }

  /** GET /metrics — request metrics and indexer liveness. */
  metrics(): Promise<Record<string, unknown>> {
    return this.request("GET", "/metrics");
  }

  /** GET /metrics/prometheus — same numbers as /metrics in Prometheus text exposition format. */
  metricsPrometheus(): Promise<string> {
    return this.requestText("GET", "/metrics/prometheus");
  }

  // -- agent memory (lessons) ---------------------------------------------------

  /** POST /lessons: save a lesson record (draft); eventId makes it idempotent. */
  saveLesson(
    title: string,
    context: string,
    solution: string,
    opts: SaveLessonOptions = {},
  ): Promise<LessonSaveResponse> {
    const body: Record<string, unknown> = { title, context, solution };
    if (opts.result !== undefined) body.result = opts.result;
    if (opts.mistakes !== undefined) body.mistakes = opts.mistakes;
    if (opts.tags !== undefined) body.tags = opts.tags;
    if (opts.source !== undefined) body.source = opts.source;
    if (opts.evidence !== undefined) body.evidence = opts.evidence;
    if (opts.author !== undefined) body.author = opts.author;
    if (opts.kb !== undefined) body.kb = opts.kb;
    if (opts.repo !== undefined) body.repo = opts.repo;
    if (opts.confidence !== undefined) body.confidence = opts.confidence;
    if (opts.ttlSeconds !== undefined) body.ttl_seconds = opts.ttlSeconds;
    if (opts.eventId !== undefined) body.event_id = opts.eventId;
    return this.request<LessonSaveResponse>("POST", "/lessons", body);
  }

  /** POST /lessons/search: hybrid search over the lesson corpus. */
  searchLessons(
    query: string,
    opts: SearchLessonsOptions = {},
  ): Promise<LessonSearchResponse> {
    const body: Record<string, unknown> = { query };
    if (opts.topK !== undefined) body.top_k = opts.topK;
    if (opts.maxTokens !== undefined) body.max_tokens = opts.maxTokens;
    if (opts.hybrid !== undefined) body.hybrid = opts.hybrid;
    if (opts.status !== undefined) body.status = opts.status;
    if (opts.tags !== undefined) body.tags = opts.tags;
    if (opts.kb !== undefined) body.kb = opts.kb;
    if (opts.repo !== undefined) body.repo = opts.repo;
    if (opts.minConfidence !== undefined) body.min_confidence = opts.minConfidence;
    return this.request<LessonSearchResponse>("POST", "/lessons/search", body);
  }

  /** POST /lessons/update: a new revision of a draft/stale record. */
  updateLesson(
    id: string,
    opts: UpdateLessonOptions = {},
  ): Promise<LessonMutationResponse> {
    const body: Record<string, unknown> = { id };
    if (opts.title !== undefined) body.title = opts.title;
    if (opts.context !== undefined) body.context = opts.context;
    if (opts.solution !== undefined) body.solution = opts.solution;
    if (opts.result !== undefined) body.result = opts.result;
    if (opts.mistakes !== undefined) body.mistakes = opts.mistakes;
    if (opts.tags !== undefined) body.tags = opts.tags;
    if (opts.source !== undefined) body.source = opts.source;
    if (opts.evidence !== undefined) body.evidence = opts.evidence;
    if (opts.author !== undefined) body.author = opts.author;
    if (opts.confidence !== undefined) body.confidence = opts.confidence;
    if (opts.ttlSeconds !== undefined) body.ttl_seconds = opts.ttlSeconds;
    return this.request<LessonMutationResponse>("POST", "/lessons/update", body);
  }

  /** POST /lessons/invalidate: withdraw ("revoked", the server default) or mark stale. */
  invalidateLesson(
    id: string,
    opts: InvalidateLessonOptions = {},
  ): Promise<LessonMutationResponse> {
    const body: Record<string, unknown> = { id };
    if (opts.status !== undefined) body.status = opts.status;
    if (opts.reason !== undefined) body.reason = opts.reason;
    return this.request<LessonMutationResponse>("POST", "/lessons/invalidate", body);
  }

  /** POST /lessons/confirm: the explicit confirmation step. */
  confirmLesson(id: string): Promise<LessonMutationResponse> {
    return this.request<LessonMutationResponse>("POST", "/lessons/confirm", { id });
  }
}