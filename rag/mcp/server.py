#!/usr/bin/env python3
"""RAG MCP server: a thin proxy to the retrieval API.

Transport:
  streamable-http (default) — /mcp endpoint on port MCP_PORT;
  stdio — MCP_TRANSPORT=stdio, the process is launched by the client agent and talks
          to the API over the network, exposing nothing externally.

Tools: 11 read-only retrieval/status tools (RAG_MCP_TOOLS selects a subset),
two resources (rag://status, rag://sources) and two prompts (investigate_issue,
explore_repo). No generation: only fragments.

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

# --- Tool-set configuration (RAG_MCP_TOOLS) -------------------------------------
# Read once at import: the process is started per client (stdio) or per service
# restart (streamable-http), so a change requires a restart — like every other
# MCP setting. Resources and prompts are NOT filtered by it: they always
# register. An unknown name is a configuration error and kills the start (the
# project-wide fail-fast pattern; for stdio it deliberately ends the client
# launch with the valid names on stderr).
TOOL_NAMES = (
    "search_code", "list_repos", "search", "search_issues", "search_test_cases",
    "search_documents", "search_logs", "list_sources", "list_knowledge_bases",
    "get_index_status", "get_source_status",
)


def _parse_tools_env(raw: str | None) -> list[str] | None:
    """Parse RAG_MCP_TOOLS: None = every tool, otherwise the ordered subset.

    Unset, empty or "all" selects every tool. A comma-separated list trims
    items, drops blanks and collapses duplicates keeping the first occurrence.
    An unknown name raises SystemExit listing the valid names (fail-fast).
    """
    text = (raw or "").strip()
    if not text or text.lower() == "all":
        return None
    names: list[str] = []
    for part in text.split(","):
        name = part.strip()
        if name and name not in names:
            names.append(name)
    unknown = [name for name in names if name not in TOOL_NAMES]
    if unknown:
        raise SystemExit(
            "RAG_MCP_TOOLS: unknown tool name(s): " + ", ".join(unknown)
            + ". Valid names: " + ", ".join(TOOL_NAMES)
        )
    return names


ENABLED_TOOLS = _parse_tools_env(os.environ.get("RAG_MCP_TOOLS"))


def _tool(title: str):
    """Decorator: register a tool with the standard read-only annotations.

    RAG_MCP_TOOLS decides whether the tool registers at all; the annotations
    are explicit booleans on every tool (rationale at search_code below).
    """
    def decorator(fn):
        if ENABLED_TOOLS is None or fn.__name__ in ENABLED_TOOLS:
            mcp.tool(annotations=ToolAnnotations(
                title=title,
                readOnlyHint=True,
                destructiveHint=False,
                idempotentHint=True,
                openWorldHint=False,
            ))(fn)
        return fn
    return decorator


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


# Annotations rationale (explicit booleans, every tool alike): the tools only
# read the index (POST /search and /status are read operations), so they are
# read-only and non-destructive; repeated identical calls add no new side
# effects (index state changes only via the indexer); the interaction domain
# is closed: they touch nothing beyond the internal RAG API and its index —
# no web, LLM or third-party services are involved at call time.
# Docstrings stay short on purpose: they land in the context of every
# connected agent; the full parameter reference lives in docs/MCP.md.
@_tool("Search indexed sources")
def search_code(query: str, repo: str = "", source: str = "", kb: str = "",
                limit: int = 3, max_tokens: int = 2048, hybrid: bool = False,
                model: str = "", models: str = "") -> str:
    """Search indexed sources — retrieval-only: relevant fragments, no generation.

    Filters repo/source/kb ride nested; hybrid adds the BM25 channel; limit is
    clamped 1..20; max_tokens is the context budget; model/models pick the
    embedding plan (list_repos shows it). Full reference: docs/MCP.md.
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
@_tool("List indexed repositories")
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


# ---------------- shared search helpers -----------------------------------------
# The new tools share one renderer and one payload builder; search_code keeps
# its own historical construction (frozen byte-for-byte), the output shape is
# the same: fragments, the budget footer, or the honest empty-result line.


def _render_search(res: dict) -> str:
    """Render a /search response exactly like search_code does."""
    hits = [_fmt_hit(h) for h in res.get("results", []) if (h.get("text") or "").strip()]
    if not hits:
        return (f"Nothing found. Sources scanned: dense={res.get('dense_hits', 0)}, "
                f"lexical={res.get('lexical_hits', 0)}. Refine the query or remove the filter.")
    footer = (f"[context: {res.get('tokens', '?')} tokens of budget "
              f"{res.get('budget', '?')}; hybrid={res.get('hybrid', False)}]")
    return "\n\n".join(hits) + "\n\n" + footer


def _split_model_list(models: str) -> list[str]:
    """Comma-separated model names: trimmed, blanks dropped, deduped in order."""
    names: list[str] = []
    for part in (models or "").split(","):
        name = part.strip()
        if name and name not in names:
            names.append(name)
    return names


def _model_keys(model: str, models: str) -> dict:
    """Top-level model selection keys for /search, present only when actually set."""
    keys: dict = {}
    selected = (model or "").strip()
    if selected:
        keys["model"] = selected
    names = _split_model_list(models)
    if names:
        keys["models"] = names
    return keys


def _search_preset(query: str, filters: dict, limit: int, max_tokens: int,
                   hybrid: bool) -> str:
    """Shared body of the preset tools: clamped Top-K, nested filters, budget."""
    payload = {"query": query, "top_k": max(1, min(limit, 20)),
               "max_tokens": max_tokens, "filters": filters}
    if hybrid:
        payload["hybrid"] = True
    return _render_search(_api("/search", payload))


def _fmt_freshness(key: str, entry: dict) -> str:
    """One /status.sources record as a line; missing values render as "?"."""
    def val(field: str):
        value = entry.get(field)
        return "?" if value is None else value
    line = (f"{key}: {val('last_attempt_result')}"
            f" (attempt {val('last_attempt_at')}, success {val('last_success_at')},"
            f" documents={val('documents')}, chunks={val('chunks')},"
            f" failed={val('failed')})")
    error = entry.get("last_attempt_error")
    if error:
        line += f", error={str(error)[:200]}"
    return line


# ---------------- universal search and presets -----------------------------------


@_tool("Search indexed sources")
def search(query: str, source: str = "", kind: str = "", repo: str = "",
           kb: str = "", path_prefix: str = "", history: str = "",
           limit: int = 3, max_tokens: int = 2048, hybrid: bool = False,
           model: str = "", models: str = "") -> str:
    """Universal search over every indexed source — the full API filter surface.

    Like search_code plus kind/path_prefix/history; non-empty filters ride
    nested; hybrid adds the BM25 channel; model/models pick the embedding plan.
    Values and examples: docs/MCP.md.
    """
    payload = {"query": query, "top_k": max(1, min(limit, 20)), "max_tokens": max_tokens}
    filters: dict = {}
    for key, value in (("source", source), ("kind", kind), ("repo", repo),
                       ("kb", kb), ("path_prefix", path_prefix)):
        value = value.strip()
        if value:
            filters[key] = value
    # history: "" keeps the API default (current); only the two explicit
    # non-default values are forwarded, anything else is treated as unset.
    history_value = history.strip()
    if history_value in ("history", "all"):
        filters["history"] = history_value
    if filters:
        payload["filters"] = filters
    if hybrid:
        payload["hybrid"] = True
    payload.update(_model_keys(model, models))
    return _render_search(_api("/search", payload))


@_tool("Search issues and defects")
def search_issues(query: str, source: str = "", limit: int = 3,
                  max_tokens: int = 2048, hybrid: bool = False) -> str:
    """Search issue and defect cards (YouTrack, Jira, GitHub): preset kind="issue".

    An optional source narrows the search; hybrid adds the BM25 channel.
    """
    filters: dict = {"kind": "issue"}
    if source.strip():
        filters["source"] = source.strip()
    return _search_preset(query, filters, limit, max_tokens, hybrid)


@_tool("Search test cases")
def search_test_cases(query: str, source: str = "", limit: int = 3,
                      max_tokens: int = 2048, hybrid: bool = False) -> str:
    """Search test-case cards (Kiwi TCMS and similar): preset kind="testcase".

    An optional source narrows the search; hybrid adds the BM25 channel.
    """
    filters: dict = {"kind": "testcase"}
    if source.strip():
        filters["source"] = source.strip()
    return _search_preset(query, filters, limit, max_tokens, hybrid)


@_tool("Search documents and pages")
def search_documents(query: str, source: str = "", limit: int = 3,
                     max_tokens: int = 2048, hybrid: bool = False) -> str:
    """Search documents and pages (files, Notion, S3, gdrive): preset
    kind=["document", "page"].

    An optional source narrows the search; hybrid adds the BM25 channel.
    """
    filters: dict = {"kind": ["document", "page"]}
    if source.strip():
        filters["source"] = source.strip()
    return _search_preset(query, filters, limit, max_tokens, hybrid)


@_tool("Search logs")
def search_logs(query: str, limit: int = 3, max_tokens: int = 2048,
                hybrid: bool = False) -> str:
    """Search operational logs: source is preset to "logs".

    hybrid adds the BM25 channel; limit is clamped 1..20; max_tokens is the
    context budget.
    """
    return _search_preset(query, {"source": "logs"}, limit, max_tokens, hybrid)


# ---------------- sources, knowledge bases, status --------------------------------


@_tool("List indexed sources")
def list_sources() -> str:
    """Indexed sources: chunk counts per source plus per-source freshness
    (last attempt/success, document and chunk stats, errors).
    """
    res = _api("/status", {})
    lines: list[str] = []
    by_source = res.get("by_source")
    if by_source is None:
        lines.append("By sources: unavailable (facet failed).")
    elif not by_source:
        lines.append("By sources: none indexed.")
    else:
        lines.append("By sources: "
                     + ", ".join(f"{k}={v}" for k, v in sorted(by_source.items())))
    sources = res.get("sources")
    if sources is None:
        lines.append("Freshness: unavailable (indexer state not readable).")
    elif not sources:
        lines.append("Freshness: no source records.")
    else:
        lines.append("Freshness:")
        for key in sorted(sources):
            lines.append("  " + _fmt_freshness(key, sources[key] or {}))
    return "\n".join(lines)


@_tool("List knowledge bases")
def list_knowledge_bases() -> str:
    """Knowledge bases (kb facet): names and chunk counts, most chunks first."""
    res = _api("/status", {})
    by_kb = res.get("by_kb")
    # Defensive by contract: the facet section can be missing or null when the
    # facet call failed — that is "unavailable", never an empty list.
    if by_kb is None:
        return "Knowledge bases: unavailable (facet failed)."
    if not by_kb:
        return "No knowledge bases indexed (RAG_KB_MAP is not configured)."
    lines = [f"Knowledge bases: {len(by_kb)}"]
    for name, count in sorted(by_kb.items(), key=lambda kv: (-(kv[1] or 0), kv[0])):
        lines.append(f"  {name}: {count} chunks")
    return "\n".join(lines)


@_tool("Get index status")
def get_index_status() -> str:
    """Index state: collection, size, embedding model, history and lexical
    channel, context budget.
    """
    res = _api("/status", {})
    lines = [
        f"Collection: {res.get('collection')}",
        f"Points: {res.get('points')}",
        f"Indexed: {res.get('indexed')}",
        f"Embed model: {res.get('embed_model')} ({res.get('embed_dim')}d,"
        f" loaded={res.get('embed_model_loaded')})",
        f"Context budget: {res.get('max_context_tokens')} tokens",
    ]
    history = res.get("history") or {}
    lines.append(f"History: enabled={history.get('enabled')},"
                 f" points={history.get('points')}")
    plan = res.get("embed_models") or {}
    entries = plan.get("entries") or []
    summary = (f"Embed models: default={plan.get('default')},"
               f" entries={len(entries)}")
    if entries:
        summary += ", collections: " + ", ".join(
            str(entry.get("collection")) for entry in entries)
    lines.append(summary)
    lexical = res.get("lexical") or {}
    lines.append(f"Lexical: enabled={lexical.get('enabled')},"
                 f" points={lexical.get('points')}")
    return "\n".join(lines)


@_tool("Get source status")
def get_source_status(source: str = "") -> str:
    """Indexer freshness per source; a non-empty source filters the keys by
    substring (case-insensitive), empty lists every key.
    """
    res = _api("/status", {})
    sources = res.get("sources")
    if sources is None:
        return "Source status: unavailable (indexer state not readable)."
    needle = source.strip().lower()
    if not needle:
        if not sources:
            return "Source status: no source records."
        return "\n".join("  " + _fmt_freshness(key, sources[key] or {})
                         for key in sorted(sources))
    keys = [key for key in sorted(sources) if needle in key.lower()]
    if not keys:
        available = ", ".join(sorted(sources)) if sources else "none"
        return (f"No source key matches '{source.strip()}'. "
                f"Available keys: {available}")
    return "\n".join("  " + _fmt_freshness(key, sources[key] or {})
                     for key in keys)


# ---------------- resources and prompts -------------------------------------------
# Always registered: RAG_MCP_TOOLS filters tools only. A failing API call
# propagates — the SDK turns it into a resource-read error (the client sees an
# MCP error carrying the API message), never an empty success.


@mcp.resource(
    "rag://status",
    name="Index status",
    description=("Current RAG index state: collection, point count, embedding "
                 "model, history and lexical channel."),
    mime_type="text/plain",
)
def resource_index_status() -> str:
    """Text render of the get_index_status tool."""
    return get_index_status()


@mcp.resource(
    "rag://sources",
    name="Indexed sources",
    description=("Per-source chunk counts and indexer freshness: last attempt "
                 "and success, document/chunk stats, errors."),
    mime_type="text/plain",
)
def resource_index_sources() -> str:
    """Text render of the list_sources tool."""
    return list_sources()


@mcp.prompt()
def investigate_issue(issue_ref: str) -> str:
    """Investigation workflow for a tracker issue or defect reference."""
    return (
        f"Investigate {issue_ref}:\n"
        f"1. search_issues(query=\"{issue_ref}\") — pull the issue card(s);\n"
        "2. follow the url/commit lines in the hits to read the full context;\n"
        "3. for the related code run search(query=<symptom>, repo=<repo from the card>);\n"
        "4. add hybrid=True for exact identifiers (issue keys, error strings);\n"
        "5. cite findings as repo/path plus the chunk number from the hits."
    )


@mcp.prompt()
def explore_repo(repo: str) -> str:
    """Exploration workflow for one repository in the index."""
    return (
        f"Explore {repo}:\n"
        "1. list_repos() — confirm the repo is indexed and see its chunk count;\n"
        f"2. search(query=<topic>, repo=\"{repo}\") — targeted retrieval;\n"
        "3. hybrid=True for exact terms (identifiers, paths, error messages)."
    )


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