"""Connection info for the panel: endpoints + copyable config snippets.

The /connection view aggregates the network parameters and ready-to-paste
snippets so an operator can wire the RAG services into client tools (opencode,
Claude/Cursor MCP clients, curl) without reading the compose file.

Host resolution (in this order):
- ``RAG_PUBLIC_URL`` - optional base URL for the links (e.g. behind a reverse
  proxy or Tailscale); when set it wins and is used without a trailing "/";
- otherwise ``http://<RAG_BIND_IP>`` (the address the ports are published on,
  see docker-compose.yml), falling back to 127.0.0.1 when unset.

Key handling follows the panel's redaction pattern (see events_view.py): the
full key values are only returned to users with the ``sensitive`` right;
everyone else gets previews and ``<KEY>`` placeholders. ``QDRANT_API_KEY`` is
never disclosed and never appears in the snippets (Qdrant is internal-only).
"""
import os

# Published ports - keep in sync with docker-compose.yml (the "ports:" entries
# of the api/web services). MCP_PORT is configurable (mcp service in the same
# file: "${RAG_BIND_IP:-127.0.0.1}:8081:8081"), the other two are fixed.
API_PORT = 8080
WEB_PORT = 8082
MCP_PORT_DEFAULT = 8081


def _api_keys() -> list[str]:
    """RAG_API_KEYS split on commas: trimmed, empties dropped."""
    raw = os.environ.get("RAG_API_KEYS", "")
    return [k.strip() for k in raw.split(",") if k.strip()]


def _preview(key: str) -> str:
    """Masked form: first4...last4 for keys longer than 8, else ****."""
    if len(key) > 8:
        return f"{key[:4]}...{key[-4:]}"
    return "****"


def _host_base() -> str:
    """Base URL of the published endpoints (no trailing slash)."""
    public = os.environ.get("RAG_PUBLIC_URL", "").strip().rstrip("/")
    if public:
        return public
    bind = os.environ.get("RAG_BIND_IP", "").strip() or "127.0.0.1"
    return f"http://{bind}"


def _mcp_port() -> int:
    try:
        return int(os.environ.get("MCP_PORT", "").strip() or MCP_PORT_DEFAULT)
    except ValueError:
        return MCP_PORT_DEFAULT


def connection_response(user: dict) -> dict:
    """The /connection payload for an authenticated user."""
    base = _host_base()
    mcp_port = _mcp_port()
    api_url = f"{base}:{API_PORT}"
    mcp_url = f"{base}:{mcp_port}/mcp"
    web_url = f"{base}:{WEB_PORT}"

    keys = _api_keys()
    sensitive = bool(user.get("sensitive"))
    api_keys = [{"index": i, "preview": _preview(k),
                 "value": k if sensitive else None}
                for i, k in enumerate(keys)]

    # curl snippets carry the real key only to sensitive users (who already
    # see it in api_keys[].value); everyone else gets the <KEY> placeholder.
    # The first configured key is the one a client should use (same key the
    # panel itself proxies with - see settings.API_KEY).
    snippet_key = keys[0] if (sensitive and keys) else "<KEY>"

    return {
        "endpoints": {
            "api": {"url": api_url, "auth": "x-api-key header",
                    "scope": "loopback-only"},
            "mcp": {"url": mcp_url, "transport": "streamable-http"},
            "web": {"url": web_url},
            # informational only: Qdrant has no published port, it lives on
            # the docker network; its API key is never exposed here
            "qdrant": {"internal": True, "scope": "docker network only"},
        },
        "network": {
            "bind_ip": os.environ.get("RAG_BIND_IP", "").strip() or "127.0.0.1",
            "api_port": API_PORT,
            "mcp_port": mcp_port,
            "web_port": WEB_PORT,
        },
        "api_keys": api_keys,
        "snippets": {
            "opencode": {"mcp": {"rag": {"type": "remote", "url": mcp_url,
                                         "enabled": True}}},
            "mcp_generic": {"mcpServers": {"rag": {"type": "streamable-http",
                                                   "url": mcp_url}}},
            "curl_search": (
                "curl -sS -X POST "
                f"-H 'x-api-key: {snippet_key}' "
                "-H 'Content-Type: application/json' "
                "-d '{\"query\": \"...\", \"top_k\": 3}' "
                f"{api_url}/search"
            ),
            "curl_status": (
                "curl -sS -X POST "
                f"-H 'x-api-key: {snippet_key}' "
                f"{api_url}/status"
            ),
        },
    }
