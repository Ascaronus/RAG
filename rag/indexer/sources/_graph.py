"""Shared Microsoft Graph helper for the SharePoint and Teams connectors.

Private module (leading underscore): NOT registered in the source registry.
It carries only the two Graph-protocol primitives both connectors need:

- ``fetch_token`` — the client-credentials token request against the
  Microsoft identity platform (login.microsoftonline.com);
- ``graph_get`` — an authenticated GET against graph.microsoft.com/v1.0.

Error contract (the batches 1-3 pattern):
- 401/403 from Graph -> ``GraphAuthError`` (the connector wraps it into its
  own auth error and propagates it out of sync());
- 404 from Graph -> ``GraphNotFound`` (the object is gone — a deterministic
  skip with a log);
- 429/5xx/network/timeout/broken JSON -> ``RuntimeError`` (transient: the
  connector collects it and blocks the cycle's prune).

Retry-After / rate-limit headers are NOT read (the decision of connectors
1-3): a throttled or failing request is retried on the cadence of the next
indexer cycle. The token is NOT cached here: each connector keeps one token
per cycle in its own ``_token`` attribute (the issued token lives ~3600 s,
far longer than a cycle).

The token-endpoint response body is NEVER printed or embedded in an error:
an error body may echo the client secret, so only the HTTP code travels.

Path segments: Graph ids may contain ``:``, ``,``, ``@`` — the CALLER quotes
every path segment with ``urllib.parse.quote(s, safe="")``; ``@odata.
nextLink`` values are already encoded and must be followed verbatim (the
TestRail ``_links.next`` precedent).
"""
import json
import urllib.error
import urllib.parse
import urllib.request

from .base import USER_AGENT

GRAPH_BASE = "https://graph.microsoft.com/v1.0"
LOGIN_BASE = "https://login.microsoftonline.com"
TOKEN_SCOPE = "https://graph.microsoft.com/.default"
REQUEST_TIMEOUT = 30


class GraphAuthError(RuntimeError):
    """401/403 from Graph: the token is wrong or the app lacks the granted
    permissions — retrying is pointless, the source is down."""


class GraphNotFound(RuntimeError):
    """404 from Graph: the object is gone — a deterministic skip."""


def fetch_token(tenant_id: str, client_id: str, client_secret: str,
                timeout: int = REQUEST_TIMEOUT) -> str:
    """Client-credentials token for Graph; returns the access token.

    POST ``{LOGIN_BASE}/{quoted tenant}/oauth2/v2.0/token`` with a
    form-encoded body (grant_type/client_id/client_secret/scope). Errors:
    an HTTPError -> RuntimeError with the code only (the response body may
    echo the secret — never printed); a network failure -> RuntimeError
    with the reason. The token is not cached here (the caller keeps one
    token per cycle).
    """
    url = (f"{LOGIN_BASE}/{urllib.parse.quote(tenant_id, safe='')}"
           f"/oauth2/v2.0/token")
    body = urllib.parse.urlencode({
        "grant_type": "client_credentials",
        "client_id": client_id,
        "client_secret": client_secret,
        "scope": TOKEN_SCOPE,
    }).encode()
    req = urllib.request.Request(url, data=body, headers={
        "Content-Type": "application/x-www-form-urlencoded",
        "User-Agent": USER_AGENT,
    }, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode(errors="replace")
    except urllib.error.HTTPError as e:
        # the error body may echo the client secret — never print it
        raise RuntimeError(
            f"Graph token endpoint: HTTP {e.code}") from None
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        reason = getattr(e, "reason", e)
        raise RuntimeError(f"Graph token endpoint: {reason}") from None
    try:
        payload = json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        raise RuntimeError("Graph token endpoint: response is not JSON") from None
    token = ""
    if isinstance(payload, dict):
        token = str(payload.get("access_token") or "")
    if not token:
        raise RuntimeError("Graph token endpoint: no access_token in response")
    return token


def graph_get(url: str, token: str, timeout: int = REQUEST_TIMEOUT) -> dict:
    """GET one Graph URL with the bearer token; returns the parsed JSON dict.

    401/403 -> GraphAuthError; 404 -> GraphNotFound; 429/5xx/network/
    timeout/non-JSON/non-dict -> RuntimeError (transient). ``url`` is either
    a GRAPH_BASE-relative path or an ``@odata.nextLink`` (followed verbatim,
    already encoded by the service).
    """
    req = urllib.request.Request(url, headers={
        "Authorization": f"Bearer {token}",
        "Accept": "application/json",
        "User-Agent": USER_AGENT,
    })
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw = r.read().decode(errors="replace")
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            raise GraphAuthError(f"Microsoft Graph: HTTP {e.code} — access denied") from None
        if e.code == 404:
            raise GraphNotFound(f"Microsoft Graph: HTTP {e.code} — not found") from None
        raise RuntimeError(f"Microsoft Graph: HTTP {e.code}") from None
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        reason = getattr(e, "reason", e)
        raise RuntimeError(f"Microsoft Graph: {reason}") from None
    try:
        payload = json.loads(raw) if raw else {}
    except json.JSONDecodeError:
        raise RuntimeError("Microsoft Graph: response is not JSON") from None
    if not isinstance(payload, dict):
        raise RuntimeError("Microsoft Graph: unexpected response")
    return payload