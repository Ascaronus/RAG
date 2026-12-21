#!/usr/bin/env python3
"""Verify the RAG service integrations (REST API, MCP server, Ollama).

Runs a sequence of real HTTP checks against a running RAG deployment:

* REST API:   ``GET /health`` and ``POST /search`` (the search check needs
  an API key; without one it is reported as SKIP, not FAIL);
* MCP server (streamable HTTP): the full handshake — ``initialize`` ->
  ``notifications/initialized`` -> ``tools/list`` -> ``tools/call`` with
  ``search_code``. Replies may arrive as plain JSON or as Server-Sent
  Events (``data: {...}`` lines); both are parsed;
* Ollama (optional, opt-in): ``GET /api/version`` and a short
  ``POST /api/generate`` round-trip. The checks run only when an Ollama
  base URL is given (``--ollama-url`` / ``OLLAMA_URL``); generation runs
  only when a model is given (``--model``).

Only the Python standard library is used, so the script runs anywhere
Python 3.10+ is available (including inside the rag-test image). Every
check prints one line ``STATUS  name: detail``; the process exits 0 when
no check failed. The API key is never printed.

Usage:
    python scripts/verify-integrations.py [--api-url URL] [--mcp-url URL]
        [--ollama-url URL] [--model NAME] [--timeout SECONDS]

Environment:
    RAG_API_URL   REST API base URL (default http://127.0.0.1:8080)
    RAG_MCP_URL   streamable-HTTP MCP endpoint (default http://127.0.0.1:8081/mcp)
    OLLAMA_URL    Ollama base URL; when set, the Ollama checks are enabled
                  (typically http://127.0.0.1:11434)
    RAG_API_KEY   API key sent as ``x-api-key`` (required for /search)
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from typing import Callable, NamedTuple

DEFAULT_API_URL = "http://127.0.0.1:8080"
DEFAULT_MCP_URL = "http://127.0.0.1:8081/mcp"
DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_TIMEOUT = 10.0
GENERATE_TIMEOUT = 120.0
MCP_PROTOCOL_VERSION = "2025-06-18"

PASS = "PASS"
FAIL = "FAIL"
SKIP = "SKIP"
WARN = "WARN"

# Statuses that count as "the notification was accepted": the MCP streamable
# HTTP transport may answer a notification with 202 Accepted and no body.
_NOTIFICATION_OK = (200, 202, 204)

_SSE_DATA_RE = re.compile(r"^data:\s*(.*?)\s*$")


class Result(NamedTuple):
    """Outcome of a single check: one of PASS / FAIL / SKIP / WARN."""

    status: str
    name: str
    detail: str


class _RawResponse(NamedTuple):
    """Transport-level reply: status line, headers and the raw body text."""

    status: int
    headers: object  # email.message.Message (case-insensitive .get)
    text: str


class _NetworkError(Exception):
    """Transport failure: connection refused, DNS, TLS, timeout, etc."""


class Config:
    """Everything the checks need; built from CLI flags + environment.

    ``mcp_session_id`` is filled in by :func:`check_mcp_initialize` and is
    reused by the following MCP checks (the handshake is stateful).
    """

    def __init__(
        self,
        api_url: str = DEFAULT_API_URL,
        mcp_url: str = DEFAULT_MCP_URL,
        ollama_url: str = "",
        model: str = "",
        api_key: str = "",
        timeout: float = DEFAULT_TIMEOUT,
        generate_timeout: float = GENERATE_TIMEOUT,
        mcp_session_id: str = "",
    ) -> None:
        self.api_url = api_url
        self.mcp_url = mcp_url
        self.ollama_url = ollama_url
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self.generate_timeout = generate_timeout
        self.mcp_session_id = mcp_session_id


# --- HTTP helpers -----------------------------------------------------------------

def _request(
    method: str,
    url: str,
    *,
    headers: dict | None = None,
    data: dict | None = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> _RawResponse:
    """Perform one HTTP request; 4xx/5xx come back as normal replies.

    Only transport-level failures raise :class:`_NetworkError`; every check
    decides what an unexpected status code means. JSON bodies always carry
    ``Content-Type: application/json``.
    """
    body = json.dumps(data).encode("utf-8") if data is not None else None
    req = urllib.request.Request(url, data=body, method=method)
    if body is not None:
        req.add_header("Content-Type", "application/json")
    for key, value in (headers or {}).items():
        req.add_header(key, value)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            text = resp.read().decode("utf-8", "replace")
            return _RawResponse(resp.status, resp.headers, text)
    except urllib.error.HTTPError as exc:
        # An HTTP error still carries a response; surface it as a normal
        # reply so every check can report the actual status code.
        try:
            text = exc.read().decode("utf-8", "replace")
        except Exception:  # noqa: BLE001 - unreadable body; the code is enough
            text = ""
        return _RawResponse(exc.code, exc.headers, text)
    except (urllib.error.URLError, OSError) as exc:
        raise _NetworkError(f"{url}: {exc}") from exc


def _header(resp: _RawResponse, name: str) -> str:
    """Case-insensitive header lookup with an empty-string fallback."""
    value = resp.headers.get(name) if resp.headers is not None else None
    return str(value) if value else ""


def _parse_json(text: str):
    """json.loads with a safe fallback to None (REST replies are plain JSON)."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def _parse_mcp_reply(text: str, content_type: str):
    """Parse a JSON-RPC reply that may arrive as plain JSON or as SSE.

    The MCP streamable-HTTP transport answers with ``text/event-stream``
    when the client accepts it; the payload then sits in ``data: {...}``
    lines. The last valid ``data:`` event wins (same as the node reference
    client). Returns None when there is no parseable body.
    """
    if not text.strip():
        return None
    if "text/event-stream" in (content_type or ""):
        parsed = None
        for line in text.splitlines():
            match = _SSE_DATA_RE.match(line)
            if match:
                try:
                    parsed = json.loads(match.group(1))
                except json.JSONDecodeError:
                    continue  # skip keep-alive / non-JSON events
        return parsed
    return _parse_json(text)


def _check_name(fn: Callable) -> str:
    """Result name for a check function: ``check_rest_health`` -> ``rest_health``."""
    return fn.__name__.removeprefix("check_")


def _mcp_post(config: Config, payload: dict) -> _RawResponse:
    """POST one JSON-RPC message to the MCP endpoint (session-aware)."""
    headers = {"Accept": "application/json, text/event-stream"}
    if config.mcp_session_id:
        headers["mcp-session-id"] = config.mcp_session_id
    return _request("POST", config.mcp_url, headers=headers, data=payload,
                    timeout=config.timeout)


# --- checks ------------------------------------------------------------------------

def check_rest_health(config: Config) -> Result:
    url = config.api_url.rstrip("/") + "/health"
    try:
        resp = _request("GET", url, timeout=config.timeout)
    except _NetworkError as exc:
        return Result(FAIL, "rest_health", str(exc))
    if resp.status != 200:
        return Result(FAIL, "rest_health", f"HTTP {resp.status} from {url}")
    return Result(PASS, "rest_health", f"HTTP 200 from {url}")


def check_rest_search(config: Config) -> Result:
    name = "rest_search"
    if not config.api_key:
        return Result(SKIP, name, "no API key: set RAG_API_KEY to run this check")
    url = config.api_url.rstrip("/") + "/search"
    # NOTE: the result-count parameter of /search is ``top_k`` (there is no
    # ``limit``; unknown fields would be silently ignored by the API).
    payload = {"query": "backup restore", "top_k": 3}
    try:
        resp = _request("POST", url, headers={"x-api-key": config.api_key},
                        data=payload, timeout=config.timeout)
    except _NetworkError as exc:
        return Result(FAIL, name, str(exc))
    if resp.status != 200:
        return Result(FAIL, name, f"HTTP {resp.status} from {url}")
    body = _parse_json(resp.text)
    results = body.get("results") if isinstance(body, dict) else None
    if not isinstance(results, list):
        return Result(FAIL, name, f"HTTP 200 but no 'results' list in the body from {url}")
    if not results:
        return Result(WARN, name, "index empty: 0 results for 'backup restore'")
    return Result(PASS, name, f"{len(results)} result(s) for 'backup restore'")


def check_mcp_initialize(config: Config) -> Result:
    name = "mcp_initialize"
    payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": MCP_PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": {"name": "verify-integrations", "version": "1.0.0"},
        },
    }
    try:
        resp = _mcp_post(config, payload)
    except _NetworkError as exc:
        return Result(FAIL, name, str(exc))
    if resp.status != 200:
        return Result(FAIL, name, f"HTTP {resp.status} from {config.mcp_url}")
    body = _parse_mcp_reply(resp.text, _header(resp, "Content-Type"))
    result = body.get("result") if isinstance(body, dict) else None
    if not isinstance(result, dict):
        return Result(FAIL, name, "initialize response carries no 'result' object")
    server_info = result.get("serverInfo")
    server_name = server_info.get("name", "") if isinstance(server_info, dict) else ""
    protocol = result.get("protocolVersion", "")
    config.mcp_session_id = _header(resp, "mcp-session-id")
    problems = []
    if not server_name:
        problems.append("serverInfo.name missing")
    if not protocol:
        problems.append("protocolVersion missing")
    if problems:
        return Result(FAIL, name, "; ".join(problems))
    detail = f"server={server_name} protocol={protocol}"
    if not config.mcp_session_id:
        detail += ", no mcp-session-id header"
    return Result(PASS, name, detail)


def check_mcp_initialized_notify(config: Config) -> Result:
    name = "mcp_initialized_notify"
    payload = {"jsonrpc": "2.0", "method": "notifications/initialized"}
    try:
        resp = _mcp_post(config, payload)
    except _NetworkError as exc:
        return Result(FAIL, name, str(exc))
    if resp.status not in _NOTIFICATION_OK:
        return Result(FAIL, name, f"HTTP {resp.status}, expected one of 200/202/204")
    return Result(PASS, name, f"HTTP {resp.status} accepted")


def check_mcp_tools_list(config: Config) -> Result:
    name = "mcp_tools_list"
    payload = {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}
    try:
        resp = _mcp_post(config, payload)
    except _NetworkError as exc:
        return Result(FAIL, name, str(exc))
    if resp.status != 200:
        return Result(FAIL, name, f"HTTP {resp.status} from {config.mcp_url}")
    body = _parse_mcp_reply(resp.text, _header(resp, "Content-Type"))
    result = body.get("result") if isinstance(body, dict) else None
    tools = result.get("tools") if isinstance(result, dict) else None
    if not isinstance(tools, list) or not tools:
        return Result(FAIL, name, "tools/list returned no tools")
    names = [t.get("name", "") for t in tools if isinstance(t, dict)]
    missing = {"search_code", "search"} - set(names)
    if missing:
        return Result(FAIL, name, f"missing expected tools: {', '.join(sorted(missing))}")
    return Result(PASS, name, f"{len(tools)} tool(s): {', '.join(sorted(names))}")


def check_mcp_tool_call(config: Config) -> Result:
    name = "mcp_tool_call"
    # The MCP tool parameter is ``limit`` (unlike the REST /search endpoint).
    payload = {
        "jsonrpc": "2.0",
        "id": 3,
        "method": "tools/call",
        "params": {"name": "search_code",
                   "arguments": {"query": "backup restore", "limit": 2}},
    }
    try:
        resp = _mcp_post(config, payload)
    except _NetworkError as exc:
        return Result(FAIL, name, str(exc))
    if resp.status != 200:
        return Result(FAIL, name, f"HTTP {resp.status} from {config.mcp_url}")
    body = _parse_mcp_reply(resp.text, _header(resp, "Content-Type"))
    if not isinstance(body, dict):
        return Result(FAIL, name, "empty or unparseable tools/call reply")
    if body.get("error"):
        return Result(FAIL, name, f"JSON-RPC error: {body['error']}")
    result = body.get("result")
    if not isinstance(result, dict):
        return Result(FAIL, name, "tools/call response carries no 'result' object")
    if result.get("isError"):
        return Result(FAIL, name, "search_code reported an error")
    content = result.get("content")
    text = ""
    if isinstance(content, list) and content and isinstance(content[0], dict):
        text = str(content[0].get("text", ""))
    if not text.strip():
        return Result(WARN, name, "search_code returned empty content (index empty?)")
    return Result(PASS, name, f"search_code returned {len(text)} char(s) of content")


def check_ollama_version(config: Config) -> Result:
    name = "ollama_version"
    if not config.ollama_url:
        return Result(SKIP, name, "not configured: pass --ollama-url or set OLLAMA_URL")
    url = config.ollama_url.rstrip("/") + "/api/version"
    try:
        resp = _request("GET", url, timeout=config.timeout)
    except _NetworkError as exc:
        return Result(FAIL, name, str(exc))
    if resp.status != 200:
        return Result(FAIL, name, f"HTTP {resp.status} from {url}")
    body = _parse_json(resp.text)
    version = body.get("version") if isinstance(body, dict) else None
    if not version:
        return Result(FAIL, name, f"HTTP 200 but no 'version' field from {url}")
    return Result(PASS, name, f"Ollama {version}")


def check_ollama_generate(config: Config) -> Result:
    name = "ollama_generate"
    if not config.model:
        return Result(SKIP, name, "no model: pass --model NAME to run this check")
    if not config.ollama_url:
        return Result(SKIP, name, "no Ollama URL: pass --ollama-url or set OLLAMA_URL")
    url = config.ollama_url.rstrip("/") + "/api/generate"
    payload = {"model": config.model, "prompt": "Say OK", "stream": False,
               "think": False, "options": {"num_predict": 16}}
    try:
        resp = _request("POST", url, data=payload, timeout=config.generate_timeout)
    except _NetworkError as exc:
        return Result(FAIL, name, str(exc))
    if resp.status != 200:
        return Result(FAIL, name, f"HTTP {resp.status} from {url}")
    body = _parse_json(resp.text)
    response = body.get("response") if isinstance(body, dict) else None
    if not isinstance(response, str):
        return Result(FAIL, name, f"HTTP 200 but no 'response' field from {url}")
    if not response.strip():
        return Result(WARN, name, f"model '{config.model}' returned an empty response")
    return Result(PASS, name, f"model '{config.model}' replied: {response.strip()[:80]}")


# --- orchestration -------------------------------------------------------------------

CHECKS: tuple[Callable[[Config], Result], ...] = (
    check_rest_health,
    check_rest_search,
    check_mcp_initialize,
    check_mcp_initialized_notify,
    check_mcp_tools_list,
    check_mcp_tool_call,
    check_ollama_version,
    check_ollama_generate,
)


def run_checks(config: Config) -> list[Result]:
    """Run every check in order, printing one ``STATUS  name: detail`` line.

    A failing check never aborts the run: transport errors become FAIL
    results inside the checks, and anything unexpected is caught here.
    """
    results: list[Result] = []
    for check in CHECKS:
        try:
            result = check(config)
        except Exception as exc:  # noqa: BLE001 - keep the whole run alive
            result = Result(FAIL, _check_name(check), f"unexpected error: {exc!r}")
        print(f"{result.status}  {result.name}: {result.detail}")
        sys.stdout.flush()
        results.append(result)
    return results


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="verify-integrations.py",
        description="Verify the RAG integrations (REST API, MCP server, Ollama).",
    )
    parser.add_argument("--api-url",
                        help=f"REST API base URL (env RAG_API_URL, default {DEFAULT_API_URL})")
    parser.add_argument("--mcp-url",
                        help=f"MCP streamable-HTTP endpoint (env RAG_MCP_URL, default {DEFAULT_MCP_URL})")
    parser.add_argument("--ollama-url",
                        help=f"Ollama base URL; enables the Ollama checks "
                             f"(env OLLAMA_URL, typically {DEFAULT_OLLAMA_URL})")
    parser.add_argument("--model",
                        help="Ollama model for the generation check (skipped when unset)")
    parser.add_argument("--timeout", type=float, default=None,
                        help=f"per-request timeout in seconds (default {DEFAULT_TIMEOUT:g}; "
                             f"the generation check defaults to {GENERATE_TIMEOUT:g}s)")
    return parser.parse_args(argv)


def build_config(args: argparse.Namespace) -> Config:
    """Resolve CLI flags over environment variables into a Config."""
    timeout = DEFAULT_TIMEOUT if args.timeout is None else args.timeout
    generate_timeout = GENERATE_TIMEOUT if args.timeout is None else args.timeout
    return Config(
        api_url=args.api_url or os.environ.get("RAG_API_URL", "") or DEFAULT_API_URL,
        mcp_url=args.mcp_url or os.environ.get("RAG_MCP_URL", "") or DEFAULT_MCP_URL,
        ollama_url=(args.ollama_url or os.environ.get("OLLAMA_URL", "") or "").strip(),
        model=(args.model or "").strip(),
        api_key=os.environ.get("RAG_API_KEY", ""),
        timeout=timeout,
        generate_timeout=generate_timeout,
    )


def main(argv: list[str] | None = None) -> int:
    """Entry point: run all checks; exit 0 when none of them failed."""
    config = build_config(_parse_args(argv))
    results = run_checks(config)
    return 1 if any(result.status == FAIL for result in results) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))