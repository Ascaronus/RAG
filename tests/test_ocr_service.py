"""Tests for the local OCR sidecar service (``rag.ocr``).

Two levels, both fully offline:

- unit: :func:`rag.ocr.server.recognize` with an injected subprocess fake
  (``runner=``) - tesseract/pdftoppm/dwebp are never spawned for real.
  Covers native images, PDF page rasterization/joining, WebP conversion,
  the error mapping (unsupported type, engine failure with a truncated
  stderr tail, timeouts), the ``max_pages`` cap and ``_safe_ext``.
- integration: the real ``ThreadingHTTPServer`` handler on 127.0.0.1
  (health, multipart parsing, size limit, busy semaphore, error statuses)
  plus the golden contract: the indexer's real client
  (``rag.indexer.extractors.ocr.ocr_extract``) speaks the same
  multipart/JSON protocol the sidecar implements, over real urllib.

The only network traffic is loopback to the per-test server; engine
commands are recorded by the fake instead of being executed.
"""
import json
import subprocess
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from types import SimpleNamespace

import pytest

from rag.indexer import settings
from rag.indexer.extractors.ocr import _build_multipart, _make_boundary, ocr_extract
from rag.ocr import server as ocr_server
from rag.ocr.__main__ import _int_env

# boundary used by the hand-assembled multipart bodies in the HTTP tests
TEST_BOUNDARY = "test-boundary-1"


def _done(cmd, returncode, stdout=b"", stderr=b""):
    return subprocess.CompletedProcess(cmd, returncode, stdout, stderr)


class FakeRunner:
    """Offline stand-in for ``subprocess.run`` (the ``runner=`` injection).

    Signature ``(cmd, timeout)`` like :func:`rag.ocr.server._run`; records
    every command in ``calls`` and never executes anything. Engine behavior:

    - ``pdftoppm ... <src> <prefix>``: writes ``<prefix>-<n>.png`` files
      (payload ``b"PAGE-<n>"``) for ``pages`` pages; the bytes read from
      ``src`` are recorded in ``pdftoppm_src_payload``;
    - ``dwebp <src> -o <out>``: writes ``out`` with payload ``b"CONVERTED"``;
    - ``tesseract <image> stdout -l <lang>``: records the image bytes in
      ``tesseract_payloads``; stdout is looked up in ``text_map`` by the
      image payload, falling back to ``default_text``.

    ``exc`` is raised for every command (timeouts and friends); the
    ``tesseract_rc``/``tesseract_stderr`` knobs drive the failure path.
    """

    def __init__(self, *, pages=1, text_map=None, default_text=b"recognized text",
                 tesseract_rc=0, tesseract_stderr=b"", exc=None):
        self.calls = []
        self.pages = pages
        self.text_map = text_map or {}
        self.default_text = default_text
        self.tesseract_rc = tesseract_rc
        self.tesseract_stderr = tesseract_stderr
        self.exc = exc
        self.pdftoppm_src_payload = None
        self.tesseract_payloads = []

    def __call__(self, cmd, timeout):
        assert isinstance(cmd, list) and cmd, "cmd must be a non-empty list"
        self.calls.append(list(cmd))
        if self.exc is not None:
            raise self.exc
        tool = cmd[0]
        if tool == "pdftoppm":
            src, prefix = cmd[-2], cmd[-1]
            with open(src, "rb") as fh:
                self.pdftoppm_src_payload = fh.read()
            for n in range(1, self.pages + 1):
                with open("%s-%d.png" % (prefix, n), "wb") as fh:
                    fh.write(b"PAGE-%d" % n)
            return _done(cmd, 0)
        if tool == "dwebp":
            assert cmd[2] == "-o", "unexpected dwebp arguments: %r" % (cmd,)
            with open(cmd[3], "wb") as fh:
                fh.write(b"CONVERTED")
            return _done(cmd, 0)
        if tool == "tesseract":
            with open(cmd[1], "rb") as fh:
                payload = fh.read()
            self.tesseract_payloads.append(payload)
            text = self.text_map.get(payload, self.default_text)
            return _done(cmd, self.tesseract_rc, text, self.tesseract_stderr)
        raise AssertionError("unexpected engine command: %r" % (cmd,))


def _request(url, *, method=None, data=None, headers=None, timeout=5):
    """A loopback HTTP request; returns (status, body_bytes), errors included.

    The method defaults to POST when a body is given, GET otherwise.
    """
    if method is None:
        method = "POST" if data is not None else "GET"
    req = urllib.request.Request(url, data=data, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def _multipart_body(filename, data, boundary=TEST_BOUNDARY):
    """A multipart/form-data body with one file part (same shape as the client)."""
    head = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        "Content-Type: application/octet-stream\r\n"
        "\r\n"
    ).encode()
    tail = f"\r\n--{boundary}--\r\n".encode()
    return head + data + tail


def _multipart_headers(boundary=TEST_BOUNDARY):
    return {"Content-Type": f"multipart/form-data; boundary={boundary}"}


@pytest.fixture
def ocr_endpoint():
    """Start real localhost OCR servers; yield a factory; tear all down.

    The factory accepts ``make_handler`` config overrides (e.g. ``runner``,
    ``max_body_bytes``, ``queue_wait``) and returns a namespace with
    ``url`` (the base URL) and ``config``. ThreadingHTTPServer binds and
    listens in the constructor, so the first request lands in the listen
    backlog even before the serve_forever thread is scheduled - no
    readiness polling needed.
    """
    started = []

    def _start(**overrides):
        config = {
            "lang": "eng",
            "dpi": 150,
            "timeout": 5,
            "max_pages": 10,
            "max_body_bytes": 1024 * 1024,
            "queue_wait": 0.0,
            "semaphore": threading.BoundedSemaphore(1),
            "runner": FakeRunner(),
        }
        config.update(overrides)
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), ocr_server.make_handler(config))
        httpd.daemon_threads = True
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        started.append((httpd, thread))
        url = "http://127.0.0.1:%d" % httpd.server_address[1]
        return SimpleNamespace(url=url, config=config)

    yield _start
    for httpd, thread in started:
        httpd.shutdown()
        thread.join(timeout=5)
        httpd.server_close()


# --- recognize(): unit level -------------------------------------------------


@pytest.mark.parametrize("ext", [".png", ".jpg", ".tif"])
def test_recognize_native_image_uses_tesseract_directly(ext):
    runner = FakeRunner(default_text=b"  recognized text  ")
    data = b"\x89" + ext.encode() + b" fake image bytes"
    result = ocr_server.recognize(data, f"photo{ext}", lang="eng", runner=runner)
    assert result == "recognized text"  # engine stdout is stripped
    assert len(runner.calls) == 1
    cmd = runner.calls[0]
    assert cmd[0] == "tesseract"
    assert cmd[1].endswith("image" + ext)  # uploaded file staged in the tmpdir
    assert cmd[2:] == ["stdout", "-l", "eng"]
    assert runner.tesseract_payloads == [data]  # bytes written unchanged


def test_recognize_pdf_rasterizes_pages_and_joins_texts():
    runner = FakeRunner(
        pages=3,
        text_map={b"PAGE-1": b"first page\n", b"PAGE-2": b"   ", b"PAGE-3": b"third page"},
    )
    result = ocr_server.recognize(b"%PDF-1.4 fake scan", "scan.pdf",
                                  lang="eng", dpi=200, runner=runner)
    # pages joined with a blank line; the whitespace-only page 2 contributes nothing
    assert result == "first page\n\nthird page"
    pdftoppm_calls = [c for c in runner.calls if c[0] == "pdftoppm"]
    assert len(pdftoppm_calls) == 1
    assert pdftoppm_calls[0][1:3] == ["-r", "200"]  # dpi passed through
    assert runner.pdftoppm_src_payload == b"%PDF-1.4 fake scan"
    # tesseract ran once per generated page file, in sorted page order
    assert runner.tesseract_payloads == [b"PAGE-1", b"PAGE-2", b"PAGE-3"]


def test_recognize_webp_converts_with_dwebp_then_recognizes():
    runner = FakeRunner(text_map={b"CONVERTED": b"webp text"})
    result = ocr_server.recognize(b"RIFF fake webp bytes", "photo.webp", runner=runner)
    assert result == "webp text"
    assert len(runner.calls) == 2
    dwebp_cmd = runner.calls[0]
    assert dwebp_cmd[0] == "dwebp"
    assert dwebp_cmd[1].endswith("image.webp")
    assert dwebp_cmd[2] == "-o"
    assert dwebp_cmd[3].endswith("image.png")
    # tesseract then read the converted PNG (dwebp ran first)
    assert runner.calls[1][0] == "tesseract"
    assert runner.tesseract_payloads == [b"CONVERTED"]


@pytest.mark.parametrize("filename,expected", [
    ("..\\..\\scan.PDF", ".pdf"),   # path components dropped, case folded
    ("archive.tar.gz", ".gz"),      # only the last extension matters
    ("noext", ""),                  # no dot at all
    ("scan.PnG", ".png"),           # case-insensitive
    ("weird name.TIF", ".tif"),
])
def test_safe_ext(filename, expected):
    assert ocr_server._safe_ext(filename) == expected


@pytest.mark.parametrize("filename,fragment", [
    ("photo.gif", ".gif"),
    ("report.docx", ".docx"),
    ("archive.tar.gz", ".gz"),
    ("noext", "(none)"),
])
def test_recognize_unsupported_extension_raises(filename, fragment):
    runner = FakeRunner()
    with pytest.raises(ocr_server.OcrServiceError) as excinfo:
        ocr_server.recognize(b"data", filename, runner=runner)
    message = str(excinfo.value)
    assert "unsupported file type" in message
    assert fragment in message
    assert runner.calls == []  # rejected before any engine call


def test_recognize_tesseract_failure_truncates_stderr_tail():
    long_stderr = b"Error opening data file " + b"noise " * 100
    runner = FakeRunner(tesseract_rc=1, tesseract_stderr=long_stderr)
    with pytest.raises(ocr_server.OcrServiceError) as excinfo:
        ocr_server.recognize(b"img", "photo.png", runner=runner)
    message = str(excinfo.value)
    # the stderr tail is whitespace-normalized and cut to _ERROR_TAIL chars
    expected_tail = " ".join(long_stderr.decode().split())[-ocr_server._ERROR_TAIL:]
    assert message == f"tesseract failed: {expected_tail}"
    assert len(message) <= len("tesseract failed: ") + ocr_server._ERROR_TAIL


@pytest.mark.parametrize("filename,engine", [
    ("photo.png", "tesseract"),
    ("scan.pdf", "pdftoppm"),
    ("photo.webp", "dwebp"),
])
def test_recognize_timeout_maps_to_service_error(filename, engine):
    runner = FakeRunner(exc=subprocess.TimeoutExpired([engine], 5))
    with pytest.raises(ocr_server.OcrServiceError) as excinfo:
        ocr_server.recognize(b"data", filename, timeout=5, runner=runner)
    assert str(excinfo.value) == f"{engine} timed out"


def test_recognize_empty_result_returns_empty_string():
    runner = FakeRunner(default_text=b"")
    assert ocr_server.recognize(b"img", "photo.png", runner=runner) == ""
    # a whole document without recognizable text also yields ""
    empty_pages = FakeRunner(pages=2, text_map={b"PAGE-1": b"", b"PAGE-2": b"  "})
    assert ocr_server.recognize(b"%PDF-1.4", "scan.pdf", runner=empty_pages) == ""


def test_recognize_pdf_respects_max_pages():
    runner = FakeRunner(pages=5)
    with pytest.raises(ocr_server.OcrServiceError, match="too many pages"):
        ocr_server.recognize(b"%PDF-1.4", "scan.pdf", max_pages=2, runner=runner)
    # rejected before recognition: tesseract never ran
    assert not any(c[0] == "tesseract" for c in runner.calls)


# --- HTTP endpoint (integration, localhost) -----------------------------------


def test_golden_contract_indexer_client_to_sidecar(ocr_endpoint, monkeypatch):
    """The real indexer client talks the real protocol to the real server."""
    runner = FakeRunner(pages=1, default_text=b"golden contract text")
    ep = ocr_endpoint(runner=runner)
    data = b"%PDF-1.4 golden bytes"

    # the client-assembled body parses on the server side, boundary included
    boundary = _make_boundary()
    body = _build_multipart(data, "scan.pdf", boundary)
    assert ocr_server._parse_multipart(body, boundary) == ("scan.pdf", data)
    assert ocr_server._parse_boundary(
        f"multipart/form-data; boundary={boundary}") == boundary

    # real client (real urllib transport) against the test server
    monkeypatch.setattr(settings, "OCR_URL", ep.url + "/ocr")
    monkeypatch.setattr(settings, "OCR_API_KEY", "")
    assert ocr_extract(data, "scan.pdf", timeout=5) == "golden contract text"

    # the server parsed the file part, wrote the uploaded bytes to the file
    # it rasterized, and passed the configured engine arguments through
    assert runner.pdftoppm_src_payload == data
    pdftoppm_cmds = [c for c in runner.calls if c[0] == "pdftoppm"]
    assert len(pdftoppm_cmds) == 1
    assert pdftoppm_cmds[0][1:3] == ["-r", "150"]  # config dpi
    tesseract_cmds = [c for c in runner.calls if c[0] == "tesseract"]
    assert len(tesseract_cmds) == 1
    assert tesseract_cmds[0][2:] == ["stdout", "-l", "eng"]  # config lang
    assert runner.tesseract_payloads == [b"PAGE-1"]


def test_health_unknown_path_and_wrong_post(ocr_endpoint):
    ep = ocr_endpoint()
    status, payload = _request(ep.url + "/health")
    assert status == 200
    assert json.loads(payload) == {"status": "ok"}
    status, payload = _request(ep.url + "/nope")
    assert status == 404
    assert json.loads(payload)["error"]
    status, _payload = _request(ep.url + "/elsewhere", data=b"x",
                                headers={"Content-Type": "application/octet-stream"})
    assert status == 404


def test_post_without_multipart_content_type_is_400(ocr_endpoint):
    ep = ocr_endpoint()
    status, payload = _request(ep.url + "/ocr", data=b"plain body",
                               headers={"Content-Type": "application/octet-stream"})
    assert status == 400
    assert "multipart" in json.loads(payload)["error"]


def test_multipart_without_file_part_is_400(ocr_endpoint):
    ep = ocr_endpoint()
    boundary = "note-boundary"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="note"\r\n'  # a parameter, no filename
        "\r\n"
        "just a plain form field\r\n"
        f"--{boundary}--\r\n"
    ).encode()
    status, payload = _request(
        ep.url + "/ocr", data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    assert status == 400
    assert "no file part" in json.loads(payload)["error"]


def test_body_over_limit_is_413(ocr_endpoint):
    ep = ocr_endpoint(max_body_bytes=16)
    body = _multipart_body("scan.png", b"x" * 64)
    status, payload = _request(ep.url + "/ocr", data=body,
                               headers=_multipart_headers())
    assert status == 413
    assert "too large" in json.loads(payload)["error"]


def test_busy_semaphore_returns_503_then_recovers(ocr_endpoint):
    ep = ocr_endpoint()  # queue_wait=0.0: no waiting for a free slot
    semaphore = ep.config["semaphore"]
    assert semaphore.acquire()  # hold the only engine slot from the test
    try:
        status, payload = _request(ep.url + "/ocr",
                                   data=_multipart_body("scan.png", b"\x89PNG"),
                                   headers=_multipart_headers())
        assert status == 503
        assert "busy" in json.loads(payload)["error"]
    finally:
        semaphore.release()
    # after the release the server accepts requests again
    status, payload = _request(ep.url + "/ocr",
                               data=_multipart_body("scan.png", b"\x89PNG"),
                               headers=_multipart_headers())
    assert status == 200
    assert json.loads(payload) == {"text": "recognized text"}


def test_unsupported_type_over_http_is_500(ocr_endpoint):
    ep = ocr_endpoint()
    status, payload = _request(ep.url + "/ocr",
                               data=_multipart_body("photo.gif", b"GIF89a fake"),
                               headers=_multipart_headers())
    assert status == 500
    assert "unsupported" in json.loads(payload)["error"]


def test_successful_post_returns_json_text(ocr_endpoint):
    ep = ocr_endpoint(runner=FakeRunner(default_text=b"hello scan"))
    status, payload = _request(ep.url + "/ocr",
                               data=_multipart_body("photo.png", b"\x89PNG fake"),
                               headers=_multipart_headers())
    assert status == 200
    assert json.loads(payload) == {"text": "hello scan"}


def test_empty_recognition_over_http_is_200_with_empty_text(ocr_endpoint):
    ep = ocr_endpoint(runner=FakeRunner(default_text=b""))
    status, payload = _request(ep.url + "/ocr",
                               data=_multipart_body("photo.png", b"\x89PNG fake"),
                               headers=_multipart_headers())
    assert status == 200
    assert json.loads(payload) == {"text": ""}


# --- __main__._int_env ---------------------------------------------------------


def test_int_env_valid_empty_and_invalid(monkeypatch):
    monkeypatch.setenv("OCR_TEST_INT", "42")
    assert _int_env("OCR_TEST_INT", 7) == 42
    monkeypatch.setenv("OCR_TEST_INT", "  13  ")  # surrounding space tolerated
    assert _int_env("OCR_TEST_INT", 7) == 13
    monkeypatch.setenv("OCR_TEST_INT", "")
    assert _int_env("OCR_TEST_INT", 7) == 7
    monkeypatch.delenv("OCR_TEST_INT")
    assert _int_env("OCR_TEST_INT", 7) == 7
    monkeypatch.setenv("OCR_TEST_INT", "not-a-number")
    assert _int_env("OCR_TEST_INT", 7) == 7
