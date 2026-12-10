"""Optional external OCR endpoint client (plan item 33, TB-58).

Stdlib only (urllib), no new dependencies: the multipart/form-data body is
assembled by hand (boundary + byte assembly). The endpoint is configured via
``RAG_OCR_URL`` (see ``rag.indexer.settings``); an empty URL means the feature
is off and ``ocr_available()`` returns False, so callers keep their historical
behaviour byte-for-byte.

Request/response contract:

- POST multipart/form-data to ``OCR_URL`` with one file part (field ``file``,
  filename from the caller); an optional ``Authorization: Bearer`` header is
  added when ``RAG_OCR_API_KEY`` is set;
- success (2xx): ``text/plain`` bodies are taken as-is; JSON bodies must carry
  the recognized text in the ``"text"`` field;
- an empty body is a successful empty string, not an error;
- every failure (network problem, non-2xx status, unreadable response,
  unreadable JSON) raises ``OcrError`` with a short message that NEVER
  contains the API key.

Testability: the HTTP transport is injectable via the ``transport=`` parameter
(the same pattern as ``QdrantStore(client=...)`` in ``rag.store``). The
transport receives ``(url, body, headers, timeout)`` and returns
``(status, content_type, body_bytes)``; tests replace the network call
without a server.
"""
import json
import urllib.error
import urllib.request
import uuid

from rag.indexer import settings


class OcrError(RuntimeError):
    """The OCR request failed (network, HTTP status, unreadable response)."""


def ocr_available() -> bool:
    """True when an external OCR endpoint is configured (RAG_OCR_URL non-empty)."""
    return bool(settings.OCR_URL.strip())


def _make_boundary() -> str:
    """A random multipart boundary (never collides with the file content)."""
    return uuid.uuid4().hex


def _sanitize_filename(filename: str) -> str:
    """Basename without quotes/CR/LF/backslashes so the part header stays valid.

    Backslashes are normalized to forward slashes BEFORE the split so the
    result is identical on every platform (``os.path.basename`` alone treats
    ``\\`` as a separator only on Windows, which made the sanitized name
    platform-dependent).
    """
    name = (filename or "").replace("\\", "/")
    name = name.rsplit("/", 1)[-1]
    for ch in ('"', "\r", "\n"):
        name = name.replace(ch, "_")
    return name or "file"


def _build_multipart(data: bytes, filename: str, boundary: str) -> bytes:
    """Assemble the multipart/form-data body by hand (one file part, field "file")."""
    head = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        "Content-Type: application/octet-stream\r\n"
        "\r\n"
    ).encode("utf-8")
    tail = f"\r\n--{boundary}--\r\n".encode("utf-8")
    return head + data + tail


def _default_transport(url: str, body: bytes, headers: dict, timeout: int):
    """POST the body via urllib; return (status, content_type, body_bytes).

    Non-2xx HTTP responses are returned with their status (the caller decides);
    connection problems propagate to the caller, which wraps them into OcrError.
    """
    req = urllib.request.Request(url, data=body, method="POST", headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.headers.get("Content-Type", ""), resp.read()
    except urllib.error.HTTPError as e:
        content_type = e.headers.get("Content-Type", "") if e.headers else ""
        try:
            payload = e.read() or b""
        except Exception:
            payload = b""
        return e.code, content_type, payload


def ocr_extract(data: bytes, filename: str, timeout: int | None = None, transport=None) -> str:
    """Send the bytes to the external OCR endpoint; return the recognized text.

    ``timeout=None`` falls back to ``settings.OCR_TIMEOUT_SEC``; ``transport``
    replaces the network call (tests inject a fake with the same signature as
    ``_default_transport``).

    Exceptions:
        OcrError : the endpoint is not configured, the request failed
                   (network/timeout), a non-2xx status was returned, or the
                   response body could not be read as text/JSON. The message
                   never contains the API key. An empty OCR result is "" (no
                   error).
    """
    url = settings.OCR_URL.strip()
    if not url:
        raise OcrError("OCR is not configured (RAG_OCR_URL is empty)")
    if transport is None:
        transport = _default_transport
    if timeout is None:
        timeout = settings.OCR_TIMEOUT_SEC
    api_key = settings.OCR_API_KEY.strip()
    boundary = _make_boundary()
    body = _build_multipart(data, _sanitize_filename(filename), boundary)
    headers = {"Content-Type": f"multipart/form-data; boundary={boundary}"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        status, content_type, payload = transport(url, body, headers, timeout)
    except Exception as e:
        # Network problems (URLError, timeouts, ...): short message without
        # secrets; the request headers (with the API key) are never included.
        raise OcrError(f"OCR request failed: {e}") from None
    if not 200 <= status < 300:
        raise OcrError(f"OCR endpoint returned HTTP {status}")
    raw = payload or b""
    if not raw.strip():
        return ""
    if "json" in (content_type or "").lower():
        try:
            obj = json.loads(raw.decode("utf-8", errors="replace"))
        except Exception:
            raise OcrError("OCR response is not readable JSON") from None
        text = obj.get("text") if isinstance(obj, dict) else None
        if not isinstance(text, str):
            raise OcrError("OCR JSON response has no 'text' field")
        return text.strip()
    return raw.decode("utf-8", errors="replace").strip()