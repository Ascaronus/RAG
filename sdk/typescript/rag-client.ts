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
 * POST /status, GET /health, GET /metrics, GET /metrics/prometheus. Every
 * request carries the x-api-key header and the X-RAG-Channel marker (runs in
 * Node 18+, Deno, Bun and modern browsers with fetch).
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
}