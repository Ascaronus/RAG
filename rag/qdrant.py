"""Minimal Qdrant HTTP client shared by the API and the indexer (stdlib only).

Error contract (kept identical to the two clients this module replaced):

- a non-2xx HTTP response raises ``QdrantError`` — it carries the status code,
  the response detail and the request context, and subclasses ``RuntimeError``
  so ``except RuntimeError`` handlers keep working; its ``str()`` has the
  ``"<METHOD> <path>: HTTP <code>: <detail>"`` form the indexer's 404 checks
  rely on;
- connection problems propagate as ``urllib.error.URLError`` unchanged — the
  callers decide whether that is fatal (indexer start) or a 503 (API health).

The API additionally redacts known secret values out of error texts before
they reach a response (see ``rag.secrets.redact``); the client itself does not
know about secrets.
"""
import json
import urllib.error
import urllib.request


class QdrantError(RuntimeError):
    """A non-2xx Qdrant response."""

    def __init__(self, method: str, path: str, code: int, detail: str):
        super().__init__(f"{method} {path}: HTTP {code}: {detail}")
        self.method = method
        self.path = path
        self.code = code
        self.detail = detail


class Qdrant:
    """Thin JSON-over-HTTP client for the Qdrant REST API."""

    def __init__(self, url: str, api_key: str = "", timeout: int = 60):
        self.url = url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def request(self, path: str, method: str = "GET", body: dict | None = None) -> dict:
        req = urllib.request.Request(
            f"{self.url}{path}",
            data=json.dumps(body).encode() if body is not None else None,
            method=method,
            headers={
                "Content-Type": "application/json",
                **({"api-key": self.api_key} if self.api_key else {}),
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                raw = resp.read().decode()
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:2000]
            raise QdrantError(method, path, e.code, detail) from None