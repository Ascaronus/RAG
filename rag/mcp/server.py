#!/usr/bin/env python3
"""RAG MCP server: a thin proxy to the retrieval API.

Transport:
  streamable-http (default) — /mcp endpoint on port MCP_PORT;
  stdio — MCP_TRANSPORT=stdio, the process is launched by the client agent and talks
          to the API over the network, exposing nothing externally.

Tools: search_code, list_repos. No generation: only fragments.

Client identity (TB-59 phase 2): the client presents its own RAG API key
(Authorization: Bearer <key> or X-API-Key on streamable-http requests,
RAG_MCP_API_KEY for stdio); the server forwards it and the API enforces the
key's scopes (see rag.acl). Without a key the service key is used and the
call is journaled as channel mcp-anon; RAG_MCP_REQUIRE_KEY=on rejects
keyless requests instead. See rag.mcp.auth.
"""
import json
import os
import urllib.error
import urllib.request

from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations

from rag.mcp import auth

# inside the compose network the DNS name is the api service; externally set via RAG_API_URL
API_URL = os.environ.get("RAG_API_URL", "http://api:8080").rstrip("/")
# Service key: the first env key (in .env it lives in RAG_API_KEYS, a comma-
# separated list). Used only when the client presents no key of its own
# (RAG_MCP_REQUIRE_KEY=off); such calls are journaled as channel mcp-anon.
API_KEY = os.environ.get("RAG_API_KEY") or (
    os.environ.get("RAG_API_KEYS", "").split(",")[0].strip()
)
# Client key for the stdio transport, read from the client's own environment.
# If also set in a streamable-http service environment, it serves as the
# client key for sessions whose client sends none (RAG_MCP_REQUIRE_KEY=on
# still rejects keyless requests at the middleware).
STDIO_KEY = os.environ.get("RAG_MCP_API_KEY", "").strip()
TIMEOUT_SECONDS = float(os.environ.get("RAG_API_TIMEOUT", "60"))

mcp = FastMCP("rag", host="0.0.0.0", port=int(os.environ.get("MCP_PORT", "8081")))


def _api(path: str, payload: dict) -> dict:
    """POST to the RAG API. Errors are raised outward: a silent empty response is worse than an error."""
    # The client's key (per-session via the middleware, or the stdio env key)
    # is forwarded as-is; the API resolves it to a principal and enforces its
    # scopes. Without one, the service key is used and the call is marked
    # mcp-anon in the API journal. The key is never logged on either side.
    api_key, channel = auth.resolve_call(API_KEY, STDIO_KEY)
    req = urllib.request.Request(
        API_URL + path,
        data=json.dumps(payload).encode(),
        # X-RAG-Channel marks the request source in the API's event journal (TB-55):
        # mcp | mcp-anon | web | api.
        headers={"Content-Type": "application/json", "X-API-Key": api_key,
                 "X-RAG-Channel": channel},
    )
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_SECONDS) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:300]
        raise RuntimeError(f"API {API_URL}{path} -> HTTP {e.code}: {detail}") from None
    except urllib.error.URLError as e:
        raise RuntimeError(
            f"API {API_URL}{path} unavailable: {e.reason}. "
            "Check RAG_API_URL (inside the compose network it is http://api:8080)."
        ) from None


def _fmt_hit(h: dict) -> str:
    """One fragment: a header with metadata, a link (if any) and text."""
    where = h.get("path") or h.get("id", "")
    if h.get("repo"):
        where = f"{h['repo']}  {where}"
    bits = [f"chunk {h.get('chunk', 0)}", f"score={h.get('score', 0):.3f}",
            f"tokens={h.get('tokens', '?')}"]
    if h.get("source"):
        bits.insert(0, h["source"])
    if h.get("kind"):
        bits.insert(1, h["kind"])
    out = [f"### {where}  ({', '.join(bits)})"]
    if h.get("title"):
        out.append(h["title"])
    out.append((h.get("url") or "").strip() or f"commit {h.get('commit', '')}".strip())
    out.append((h.get("text") or "").strip())
    if h.get("truncated"):
        out.append("[fragment truncated by token budget]")
    return "\n".join(x for x in out if x)


# Annotations rationale (explicit booleans, both tools alike): the tools only
# read the index (POST /search and /status are read operations), so they are
# read-only and non-destructive; repeated identical calls add no new side
# effects (index state changes only via the indexer); the interaction domain
# is closed: they touch nothing beyond the internal RAG API and its index —
# no web, LLM or third-party services are involved at call time.
@mcp.tool(annotations=ToolAnnotations(
    title="Search indexed sources",
    readOnlyHint=True,
    destructiveHint=False,
    idempotentHint=True,
    openWorldHint=False,
))
def search_code(query: str, repo: str = "", source: str = "", kb: str = "",
                limit: int = 3, max_tokens: int = 2048, hybrid: bool = False,
                model: str = "", models: str = "") -> str:
    """Search over indexed sources (ru/en/sr) — returns fragments.

    retrieval-only: the response is only relevant fragments with source attribution,
    no generation. The context budget is computed by a real tokenizer on
    the API side, there is no character math here.

    query      — a natural-language query;
    repo       — exact repository name from list_repos (for trackers — their domain);
    source     — git | github | gitlab | youtrack | jira | kiwi | confluence | logs | web | local | notion | s3 | slack | gdrive;
    kb         - knowledge-base name (as configured via RAG_KB_MAP on the server);
                 empty = search across all knowledge bases;
    limit      — how many documents to return (Top-K, default 3);
    max_tokens — context budget;
    hybrid     — true adds a lexical (BM25) channel on top of the vector one;
    model      — name of a planned embedding model (list_repos shows the plan);
                 routes the search to that model's collection;
    models     — comma-separated list of planned model names: the query fans
                 out over all of them and the fragments are merged.
    """
    payload = {"query": query, "top_k": max(1, min(limit, 20)), "max_tokens": max_tokens}
    # The API expects filters in a nested `filters` object (see SearchRequest in
    # rag/api/schemas.py): top-level filters are silently dropped by pydantic,
    # and search returns everything.
    filters: dict = {}
    if repo:
        filters["repo"] = repo
    if source:
        filters["source"] = source
    if kb:
        filters["kb"] = kb
    if filters:
        payload["filters"] = filters
    if hybrid:
        payload["hybrid"] = True
    # Multi-model selection (plan item 34): forwarded only when set, so the
    # payload stays byte-for-byte the historical one otherwise. Empty list
    # items are dropped, duplicates collapse keeping the first occurrence.
    selected_model = model.strip()
    if selected_model:
        payload["model"] = selected_model
    selected_names: list[str] = []
    for part in (models or "").split(","):
        name = part.strip()
        if name and name not in selected_names:
            selected_names.append(name)
    if selected_names:
        payload["models"] = selected_names
    res = _api("/search", payload)
    hits = [_fmt_hit(h) for h in res.get("results", []) if (h.get("text") or "").strip()]
    if not hits:
        return (f"Nothing found. Sources scanned: dense={res.get('dense_hits', 0)}, "
                f"lexical={res.get('lexical_hits', 0)}. Refine the query or remove the filter.")
    footer = (f"[context: {res.get('tokens', '?')} tokens of budget "
              f"{res.get('budget', '?')}; hybrid={res.get('hybrid', False)}]")
    return "\n\n".join(hits) + "\n\n" + footer


# Same annotation rationale as search_code: read-only view over the index,
# no side effects, closed interaction domain (internal RAG API only).
@mcp.tool(annotations=ToolAnnotations(
    title="List indexed repositories",
    readOnlyHint=True,
    destructiveHint=False,
    idempotentHint=True,
    openWorldHint=False,
))
def list_repos() -> str:
    """What is indexed: collection, chunk count by sources and repositories."""
    res = _api("/status", {})
    lines = [f"Collection: {res.get('collection')}, chunks: {res.get('points')}",
             f"Model: {res.get('embed_model')} ({res.get('embed_dim')}d), "
             f"context budget: {res.get('max_context_tokens')} tokens"]
    # Multi-model plan (plan item 34): extra lines only when the plan has
    # more than one entry -- a single-entry plan is the historical output.
    plan = res.get("embed_models") or {}
    entries = plan.get("entries") or []
    if len(entries) > 1:
        lines.append("Embed models:")
        for entry in entries:
            mark = " (default)" if entry.get("default") else ""
            lines.append(f"  {entry.get('name')} -> {entry.get('collection')}{mark}")
    by_source = res.get("by_source") or {}
    if by_source:
        lines.append("By sources: " + ", ".join(f"{k}={v}" for k, v in sorted(by_source.items())))
    by_repo = res.get("by_repo") or {}
    for name, count in sorted(by_repo.items(), key=lambda kv: -kv[1]):
        lines.append(f"{name}: {count} chunks")
    return "\n".join(lines) if len(lines) > 2 else "Index empty."


def run() -> None:
    """Entry point (``python -m rag.mcp``): transport choice + client-key policy.

    streamable-http: the app is wrapped in ClientKeyMiddleware so the client
    key is bound at connection time; keyless requests are rejected when
    RAG_MCP_REQUIRE_KEY=on. stdio: the key comes from the client's own
    RAG_MCP_API_KEY; with RAG_MCP_REQUIRE_KEY=on the server refuses to start
    without it (fail-fast, like the API's settings).
    """
    transport = os.environ.get("MCP_TRANSPORT", "streamable-http")
    if transport == "stdio":
        if auth.require_key_enabled() and not STDIO_KEY:
            raise SystemExit(
                "RAG_MCP_REQUIRE_KEY is on but RAG_MCP_API_KEY is not set: "
                "refusing to serve without a client key"
            )
        mcp.run(transport="stdio")
        return
    import uvicorn

    app = auth.ClientKeyMiddleware(mcp.streamable_http_app())
    uvicorn.run(
        app,
        host=mcp.settings.host,
        port=mcp.settings.port,
        log_level=mcp.settings.log_level.lower(),
    )


if __name__ == "__main__":
    run()