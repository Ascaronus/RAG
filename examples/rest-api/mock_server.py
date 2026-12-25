"""Mock REST API server for the universal REST connector examples (RAG-12).

Stdlib only. Serves four endpoints that cover every pagination style and the
two demo auth methods the connector supports:

- GET  /api/items   — Bearer token auth, page pagination (?page=&limit=),
                      nested records under {"items": [...]}.
- POST /api/search  — API key auth (X-API-Key header or ?api_key= query),
                      offset pagination (?offset=&limit=), fixed JSON body.
- GET  /api/events  — cursor pagination (?cursor=&limit=), ETag support
                      (If-None-Match -> 304).
- GET  /api/pages   — next-link pagination (relative "next_link" in the body
                      AND a Link header with rel="next").

All tokens below are obviously fake demo values; the server is meant to be
reachable from the RAG indexer (bind 127.0.0.1 locally or 0.0.0.0 in a demo
container). Data is deterministic: 25 records per endpoint family.

Run:  python mock_server.py [--host 127.0.0.1] [--port 8099]
"""
import argparse
import hashlib
import json
import re
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# obviously fake demo credentials — safe to ship in a public repository
MOCK_BEARER_TOKEN = "mock-bearer-token-do-not-use"
MOCK_API_KEY = "mock-api-key-do-not-use"

RECORD_COUNT = 25


def _records(prefix: str) -> list[dict]:
    """Deterministic demo records with a stable schema."""
    out = []
    for i in range(1, RECORD_COUNT + 1):
        rid = f"{prefix}-{i:03d}"
        out.append({
            "id": rid,
            "title": f"{prefix.title()} record {i}",
            "body": (f"This is the full body of record {rid}. "
                     f"It exists so the connector has something meaningful "
                     f"to index and the search has a snippet to return."),
            "summary": f"Short summary of {rid}.",
            "url": f"https://example.invalid/{prefix}/{rid}",
            "type": "demo-record",
            "tags": [prefix, "demo"],
            "license": "CC0-1.0",
            "updated_at": "2026-01-01T00:00:00Z",
        })
    return out


ITEMS = _records("item")
RESULTS = _records("result")
EVENTS = _records("event")
PAGES = _records("page")


def _page(items: list[dict], page: int, size: int) -> list[dict]:
    start = max(page - 1, 0) * size
    return items[start:start + size]


class MockHandler(BaseHTTPRequestHandler):
    server_version = "RAGMockAPI/1.0"

    # ------------------------------------------------------------- helpers

    def _send_json(self, status: int, payload: dict, extra_headers: dict | None = None):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        for name, value in (extra_headers or {}).items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def _send_error_json(self, status: int, message: str):
        self._send_json(status, {"error": message})

    def _query(self) -> dict:
        parsed = urllib.parse.urlsplit(self.path)
        return {k: v[0] for k, v in urllib.parse.parse_qs(parsed.query).items()}

    def _int_param(self, params: dict, name: str, default: int) -> int:
        try:
            return int(params.get(name, "") or default)
        except ValueError:
            return default

    def _bearer_ok(self) -> bool:
        header = self.headers.get("Authorization", "")
        return header == f"Bearer {MOCK_BEARER_TOKEN}"

    def _api_key_ok(self, params: dict) -> bool:
        return (self.headers.get("X-API-Key", "") == MOCK_API_KEY
                or params.get("api_key", "") == MOCK_API_KEY)

    def _read_json_body(self):
        try:
            length = int(self.headers.get("Content-Length", "0") or 0)
        except ValueError:
            length = 0
        if length <= 0:
            return None
        raw = self.rfile.read(length)
        try:
            return json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return None

    def log_message(self, fmt, *args):  # compact, single-line access log
        print(f"[mock] {self.command} {self.path} -> {fmt % args}", flush=True)

    # ------------------------------------------------------------- routes

    def do_GET(self):  # noqa: N802 (http.server naming)
        parsed = urllib.parse.urlsplit(self.path)
        path, params = parsed.path, self._query()
        if path == "/api/items":
            self._handle_items(params)
        elif path == "/api/events":
            self._handle_events(params)
        elif path == "/api/pages":
            self._handle_pages(params)
        elif path == "/health":
            self._send_json(200, {"status": "ok"})
        else:
            self._send_error_json(404, "not found")

    def do_POST(self):  # noqa: N802 (http.server naming)
        parsed = urllib.parse.urlsplit(self.path)
        if parsed.path == "/api/search":
            self._handle_search(self._query())
        else:
            self._send_error_json(404, "not found")

    # ------------------------------------------------------------ endpoints

    def _handle_items(self, params: dict):
        if not self._bearer_ok():
            self._send_error_json(401, "missing or invalid bearer token")
            return
        size = min(max(self._int_param(params, "limit", 10), 1), 100)
        page = max(self._int_param(params, "page", 1), 1)
        total_pages = (RECORD_COUNT + size - 1) // size
        self._send_json(200, {
            "items": _page(ITEMS, page, size),
            "page": page,
            "total_pages": total_pages,
        })

    def _handle_search(self, params: dict):
        if not self._api_key_ok(params):
            self._send_error_json(403, "missing or invalid API key")
            return
        body = self._read_json_body()
        if not isinstance(body, dict) or "query" not in body:
            self._send_error_json(400, "a JSON body with a 'query' field is required")
            return
        size = min(max(self._int_param(params, "limit", 10), 1), 100)
        offset = max(self._int_param(params, "offset", 0), 0)
        window = RESULTS[offset:offset + size]
        next_offset = offset + size
        if next_offset >= len(RESULTS):
            next_offset = None
        self._send_json(200, {
            "results": window,
            "offset": offset,
            "next_offset": next_offset,
        })

    def _handle_events(self, params: dict):
        size = min(max(self._int_param(params, "limit", 10), 1), 100)
        cursor = params.get("cursor", "")
        if not cursor:
            window = EVENTS[:size]
        else:
            match = re.fullmatch(r"e(\d+)", cursor)
            if not match:
                self._send_error_json(400, "invalid cursor")
                return
            start = int(match.group(1))
            window = EVENTS[start:start + size]
        next_cursor = None
        if window and len(window) == size:
            last = int(window[-1]["id"].split("-")[1])
            if last < len(EVENTS):
                next_cursor = f"e{last}"
        payload = json.dumps({"data": window, "nextCursor": next_cursor},
                             ensure_ascii=False).encode("utf-8")
        etag = '"' + hashlib.sha256(payload).hexdigest()[:32] + '"'
        if self.headers.get("If-None-Match", "") == etag:
            self.send_response(304)
            self.send_header("ETag", etag)
            self.end_headers()
            return
        self._send_json(200, {"data": window, "nextCursor": next_cursor},
                       extra_headers={"ETag": etag})

    def _handle_pages(self, params: dict):
        size = min(max(self._int_param(params, "limit", 10), 1), 100)
        start = max(self._int_param(params, "start", 0), 0)
        window = PAGES[start:start + size]
        next_start = start + size
        next_link = None
        link_header = None
        if window and next_start < len(PAGES):
            # relative locations: the connector resolves them against base_url,
            # so the example works from the host and from a container alike
            next_link = f"/api/pages?start={next_start}&limit={size}"
            link_header = f'<{next_link}>; rel="next"'
        self._send_json(200, {"records": window, "next_link": next_link},
                       extra_headers={"Link": link_header} if link_header else None)


def main() -> int:
    parser = argparse.ArgumentParser(description="Mock REST API for RAG connector examples")
    parser.add_argument("--host", default="127.0.0.1",
                        help="bind address (0.0.0.0 inside a demo container)")
    parser.add_argument("--port", type=int, default=8099)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), MockHandler)
    print(f"[mock] listening on http://{args.host}:{args.port} "
          f"(bearer token: {MOCK_BEARER_TOKEN}, api key: {MOCK_API_KEY})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
