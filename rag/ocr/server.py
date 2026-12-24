"""Local OCR sidecar service: Tesseract behind a small HTTP endpoint.

The service is the in-stack counterpart of the optional external OCR client
(``rag.indexer.extractors.ocr``): it speaks exactly the same contract, so the
indexer needs no changes to use it — point ``RAG_OCR_URL`` at this service
and scanned PDFs and image attachments are recognized here instead of
remotely.

Contract (mirrors the client):

- ``POST /ocr`` with ``multipart/form-data`` and one file part (field
  ``file``); the recognized text is returned as JSON ``{"text": "..."}``;
- ``GET /health`` -> ``200 {"status": "ok"}`` (the compose healthcheck);
- an empty recognition result is ``{"text": ""}``, not an error;
- every failure (bad request, unsupported type, engine error, busy) is a
  non-2xx JSON ``{"error": "..."}``; the client maps it to its transient
  ``OcrError`` and the indexer retries the file on a later cycle.

The engine and its helpers are system packages invoked as subprocesses (the
same pattern as git in the indexer image): ``tesseract`` for recognition,
``pdftoppm`` (poppler) to rasterize PDF pages, ``dwebp`` (webp) to convert
WebP attachments, which tesseract cannot read directly. The service code
itself is stdlib only — no new Python dependencies.

Testability: the subprocess call is injectable (``runner=`` on
:func:`recognize`, ``runner`` in the handler config), so the whole pipeline
is covered offline; no test ever spawns a real engine.
"""
import json
import os
import re
import subprocess
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# File types the sidecar accepts. Tesseract reads the native set directly;
# PDFs are rasterized with pdftoppm; WebP is converted with dwebp first.
NATIVE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"})
PDF_EXTS = frozenset({".pdf"})
CONVERT_EXTS = frozenset({".webp"})
SUPPORTED_EXTS = NATIVE_EXTS | PDF_EXTS | CONVERT_EXTS

# Engine stderr fragments in error messages are truncated to this length.
_ERROR_TAIL = 300


class OcrServiceError(RuntimeError):
    """A recognition failure (bad input, engine error); mapped to HTTP 500.

    The message never contains the uploaded bytes — only a short description
    and, for engine failures, a truncated stderr tail.
    """


def _run(cmd: list[str], timeout: int):
    """Run one engine command; the single subprocess injection point.

    Tests replace this (or pass ``runner=``) with a fake of the same
    signature returning an object with ``returncode``/``stdout``/``stderr``.
    """
    return subprocess.run(cmd, capture_output=True, timeout=timeout)


def _tail(stream: bytes) -> str:
    """A short single-line fragment of an engine output stream."""
    text = (stream or b"").decode("utf-8", errors="replace")
    text = " ".join(text.split())
    return text[-_ERROR_TAIL:] if len(text) > _ERROR_TAIL else text


def _safe_ext(filename: str) -> str:
    """The lowercased extension of ``filename`` restricted to ``[a-z0-9]``.

    Path components and unsafe characters are dropped (the name is only ever
    used for its extension, never as a filesystem path).
    """
    base = os.path.basename(filename or "")
    _, dot, ext = base.rpartition(".")
    if not dot:
        return ""
    ext = "".join(ch for ch in ext.lower() if ch.isalnum())
    return "." + ext if ext else ""


def _parse_boundary(content_type: str) -> str:
    """The boundary parameter of a multipart/form-data Content-Type."""
    m = re.search(r'boundary=("?)([^";]+)\1', content_type or "")
    return m.group(2).strip() if m else ""


def _parse_multipart(body: bytes, boundary: str) -> tuple[str, bytes]:
    """Extract the first file part (a part carrying a filename attribute).

    Mirrors the client body assembled by
    ``rag.indexer.extractors.ocr._build_multipart``: the boundary marker
    ``--<boundary>`` starts each part, parts carry their headers, then a
    blank line and the bytes. Raises :class:`OcrServiceError` when the body
    holds no file part.
    """
    marker = b"--" + boundary.encode("utf-8", errors="replace")
    for part in body.split(marker)[1:]:
        if part.startswith(b"--"):
            break  # closing delimiter: no file part before it
        if part.startswith(b"\r\n"):
            part = part[2:]
        head, sep, data = part.partition(b"\r\n\r\n")
        if not sep:
            continue
        if data.endswith(b"\r\n"):
            data = data[:-2]
        headers = head.decode("utf-8", errors="replace")
        m = re.search(r'filename="([^"]*)"', headers)
        if m:
            return m.group(1), data
    raise OcrServiceError("request body has no file part")


def _tesseract(image: str, lang: str, timeout: int, run) -> str:
    """Recognize one raster image; returns the text ("" when none)."""
    try:
        proc = run(["tesseract", image, "stdout", "-l", lang], timeout)
    except subprocess.TimeoutExpired:
        raise OcrServiceError("tesseract timed out") from None
    if proc.returncode != 0:
        raise OcrServiceError(f"tesseract failed: {_tail(proc.stderr)}")
    return (proc.stdout or b"").decode("utf-8", errors="replace").strip()


def _rasterize_pdf(data: bytes, tmpdir: str, dpi: int, timeout: int,
                   max_pages: int, run) -> list[str]:
    """Rasterize a PDF into per-page PNG paths with pdftoppm."""
    src = os.path.join(tmpdir, "page.pdf")
    with open(src, "wb") as fh:
        fh.write(data)
    prefix = os.path.join(tmpdir, "page")
    try:
        proc = run(["pdftoppm", "-r", str(dpi), "-png", src, prefix], timeout)
    except subprocess.TimeoutExpired:
        raise OcrServiceError("pdftoppm timed out") from None
    if proc.returncode != 0:
        raise OcrServiceError(f"pdftoppm failed: {_tail(proc.stderr)}")
    pages = sorted(
        os.path.join(tmpdir, name)
        for name in os.listdir(tmpdir)
        if name.startswith("page-") and name.endswith(".png")
    )
    if not pages:
        raise OcrServiceError("pdftoppm produced no pages")
    if len(pages) > max_pages:
        raise OcrServiceError(f"document has too many pages (max {max_pages})")
    return pages


def _convert_webp(data: bytes, tmpdir: str, timeout: int, run) -> str:
    """Convert a WebP attachment to PNG with dwebp; returns the PNG path."""
    src = os.path.join(tmpdir, "image.webp")
    out = os.path.join(tmpdir, "image.png")
    with open(src, "wb") as fh:
        fh.write(data)
    try:
        proc = run(["dwebp", src, "-o", out], timeout)
    except subprocess.TimeoutExpired:
        raise OcrServiceError("dwebp timed out") from None
    if proc.returncode != 0 or not os.path.exists(out):
        raise OcrServiceError(f"dwebp failed: {_tail(proc.stderr)}")
    return out


def recognize(data: bytes, filename: str, *, lang: str = "rus+eng", dpi: int = 300,
              timeout: int = 120, max_pages: int = 100, runner=None) -> str:
    """Recognize the text of one uploaded document or image.

    ``runner`` replaces the subprocess call (tests inject a fake with the
    same signature as :func:`_run`). Pages are processed in order and their
    texts joined with a blank line; a document without recognizable text
    yields "".

    Raises:
        OcrServiceError: unsupported file type, engine failure or timeout.
    """
    run = runner or _run
    ext = _safe_ext(filename)
    if ext not in SUPPORTED_EXTS:
        raise OcrServiceError(f"unsupported file type: {ext or '(none)'}")
    with tempfile.TemporaryDirectory(prefix="rag-ocr-") as tmpdir:
        if ext in PDF_EXTS:
            images = _rasterize_pdf(data, tmpdir, dpi, timeout, max_pages, run)
        elif ext in CONVERT_EXTS:
            images = [_convert_webp(data, tmpdir, timeout, run)]
        else:
            src = os.path.join(tmpdir, "image" + ext)
            with open(src, "wb") as fh:
                fh.write(data)
            images = [src]
        texts = [_tesseract(img, lang, timeout, run) for img in images]
    return "\n\n".join(text for text in texts if text)


def make_handler(config: dict):
    """Build the request handler class bound to ``config``.

    Config keys: ``lang``, ``dpi``, ``timeout``, ``max_pages``,
    ``max_body_bytes``, ``queue_wait`` (seconds to wait for a free engine
    slot before answering 503), ``semaphore`` (a bounded semaphore guarding
    engine concurrency) and ``runner`` (an optional subprocess fake).
    """

    class OcrHandler(BaseHTTPRequestHandler):
        server_version = "rag-ocr"
        # HTTP/1.0: one request per connection, no keep-alive bookkeeping.
        # The indexer client (urllib) does not need persistent connections.

        def _send_json(self, status: int, obj: dict) -> None:
            payload = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            if self.path.split("?", 1)[0] == "/health":
                self._send_json(200, {"status": "ok"})
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self):
            if self.path.split("?", 1)[0] != "/ocr":
                self._send_json(404, {"error": "not found"})
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                self._send_json(400, {"error": "invalid Content-Length"})
                return
            if length < 0:
                self._send_json(400, {"error": "invalid Content-Length"})
                return
            if length > config["max_body_bytes"]:
                self._send_json(413, {"error": "request body too large"})
                return
            body = self.rfile.read(length)
            boundary = _parse_boundary(self.headers.get("Content-Type", ""))
            if not boundary:
                self._send_json(400, {"error": "expected multipart/form-data"})
                return
            try:
                filename, data = _parse_multipart(body, boundary)
            except OcrServiceError as e:
                self._send_json(400, {"error": str(e)})
                return
            if not config["semaphore"].acquire(timeout=config["queue_wait"]):
                self._send_json(503, {"error": "OCR is busy, retry later"})
                return
            started = time.monotonic()
            try:
                text = recognize(
                    data, filename,
                    lang=config["lang"], dpi=config["dpi"],
                    timeout=config["timeout"], max_pages=config["max_pages"],
                    runner=config.get("runner"),
                )
            except OcrServiceError as e:
                self._send_json(500, {"error": str(e)})
                return
            finally:
                config["semaphore"].release()
            print("[ocr] %d bytes -> %d chars in %.2fs"
                  % (len(data), len(text), time.monotonic() - started),
                  flush=True)
            self._send_json(200, {"text": text})

    return OcrHandler


def run_server(host: str, port: int, *, lang: str = "rus+eng", dpi: int = 300,
               timeout: int = 120, max_pages: int = 100,
               max_body_bytes: int = 50 * 1024 * 1024,
               concurrency: int = 1, queue_wait: float = 10.0,
               runner=None) -> None:
    """Serve the OCR endpoint until interrupted (the container entry point)."""
    config = {
        "lang": lang, "dpi": dpi, "timeout": timeout, "max_pages": max_pages,
        "max_body_bytes": max_body_bytes, "queue_wait": queue_wait,
        "semaphore": threading.BoundedSemaphore(max(1, concurrency)),
        "runner": runner,
    }
    httpd = ThreadingHTTPServer((host, port), make_handler(config))
    httpd.daemon_threads = True
    print(f"[ocr] listening on {host}:{port} (lang={lang}, dpi={dpi}, "
          f"concurrency={max(1, concurrency)})", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
