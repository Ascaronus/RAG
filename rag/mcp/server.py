#!/usr/bin/env python3
"""RAG MCP server: a thin proxy to the retrieval API.

Transport:
  streamable-http (default) — /mcp endpoint on port MCP_PORT;
  stdio — MCP_TRANSPORT=stdio, the process is launched by the client agent and talks
          to the API over the network, exposing nothing externally.

Tools: search_code, list_repos. No generation: only fragments.
"""
import json
import os
import urllib.error
import urllib.request

from mcp.server.fastmcp import FastMCP

# inside the compose network the DNS name is the api service; externally set via RAG_API_URL
API_URL = os.environ.get("RAG_API_URL", "http://api:8080").rstrip("/")
# in .env the key lives in RAG_API_KEYS (comma-separated list) — we take the first
API_KEY = os.environ.get("RAG_API_KEY") or (
    os.environ.get("RAG_API_KEYS", "").split(",")[0].strip()
)
TIMEOUT_SECONDS = float(os.environ.get("RAG_API_TIMEOUT", "60"))

mcp = FastMCP("rag", host="0.0.0.0", port=int(os.environ.get("MCP_PORT", "8081")))


def _api(path: str, payload: dict) -> dict:
    """POST to the RAG API. Errors are raised outward: a silent empty response is worse than an error."""
    req = urllib.request.Request(
        API_URL + path,
        data=json.dumps(payload).encode(),
        # X-RAG-Channel marks the request source in the API's event journal (TB-55):
        # mcp | web | api. The x-api-key stays here, server-side, and is never forwarded.
        headers={"Content-Type": "application/json", "X-API-Key": API_KEY,
                 "X-RAG-Channel": "mcp"},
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


@mcp.tool()
def search_code(query: str, repo: str = "", source: str = "", kb: str = "",
                limit: int = 3, max_tokens: int = 2048, hybrid: bool = False) -> str:
    """Search over indexed sources (ru/en/sr) — returns fragments.

    retrieval-only: the response is only relevant fragments with source attribution,
    no generation. The context budget is computed by a real tokenizer on
    the API side, there is no character math here.

    query      — a natural-language query;
    repo       — exact repository name from list_repos (for trackers — their domain);
    source     — git | gitlab | youtrack | jira | kiwi | confluence | logs | web;
    kb         - knowledge-base name (as configured via RAG_KB_MAP on the server);
                 empty = search across all knowledge bases;
    limit      — how many documents to return (Top-K, default 3);
    max_tokens — context budget;
    hybrid     — true adds a lexical (BM25) channel on top of the vector one.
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
    res = _api("/search", payload)
    hits = [_fmt_hit(h) for h in res.get("results", []) if (h.get("text") or "").strip()]
    if not hits:
        return (f"Nothing found. Sources scanned: dense={res.get('dense_hits', 0)}, "
                f"lexical={res.get('lexical_hits', 0)}. Refine the query or remove the filter.")
    footer = (f"[context: {res.get('tokens', '?')} tokens of budget "
              f"{res.get('budget', '?')}; hybrid={res.get('hybrid', False)}]")
    return "\n\n".join(hits) + "\n\n" + footer


@mcp.tool()
def list_repos() -> str:
    """What is indexed: collection, chunk count by sources and repositories."""
    res = _api("/status", {})
    lines = [f"Collection: {res.get('collection')}, chunks: {res.get('points')}",
             f"Model: {res.get('embed_model')} ({res.get('embed_dim')}d), "
             f"context budget: {res.get('max_context_tokens')} tokens"]
    by_source = res.get("by_source") or {}
    if by_source:
        lines.append("By sources: " + ", ".join(f"{k}={v}" for k, v in sorted(by_source.items())))
    by_repo = res.get("by_repo") or {}
    for name, count in sorted(by_repo.items(), key=lambda kv: -kv[1]):
        lines.append(f"{name}: {count} chunks")
    return "\n".join(lines) if len(lines) > 2 else "Index empty."


if __name__ == "__main__":
    # stdio is needed for local agents (opencode/Claude on a laptop): the server
    # runs as a normal client process and talks to the API over the network, publishing nothing.
    mcp.run(transport=os.environ.get("MCP_TRANSPORT", "streamable-http"))