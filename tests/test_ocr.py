"""Tests for the optional external OCR client (plan item 33, TB-58).

Covers ``rag.indexer.extractors.ocr`` (ocr_available/ocr_extract, multipart
assembly, response formats, error contract, API-key isolation) and the OCR
fallback branch of ``rag.indexer.extractors.pdf``. The HTTP transport is
always injected or monkeypatched: no real network call is ever made.
"""
import sys
import types
import urllib.error

import pytest

from rag.indexer import settings
from rag.indexer.extractors import NoTextLayer
from rag.indexer.extractors import ocr as ocr_module
from rag.indexer.extractors.ocr import OcrError, ocr_available, ocr_extract
from rag.indexer.extractors.pdf import OCR_MAX_PAGES, OCR_MIN_CHARS, extract_pdf

OCR_URL = "http://ocr.local/ocr"


def install_fake_pypdf(monkeypatch, pages=("",), metadata=None):
    """Inject a fake ``pypdf`` module so the fallback tests do not need the
    real library (CI runs without it; it lives in the indexer image layer).

    The fake ``PdfReader`` reports one page per entry of ``pages`` (its
    ``extract_text()`` returns the entry); ``metadata`` (a dict) backs
    ``reader.metadata`` when given. The fake ``PdfWriter`` serves the
    per-page OCR path: it re-emits a single-page PDF as deterministic
    sentinel bytes. The PDF bytes passed to ``extract_pdf`` are irrelevant
    to the fake.
    """
    module = types.ModuleType("pypdf")

    class FakePage:
        def __init__(self, text):
            self._text = text

        def extract_text(self):
            return self._text

    class FakeReader:
        is_encrypted = False

        def __init__(self, stream):
            self.pages = [FakePage(t) for t in pages]
            if metadata is not None:
                self.metadata = metadata

    class FakeWriter:
        def __init__(self):
            self.pages: list = []

        def add_page(self, page):
            self.pages.append(page)

        def write(self, buf):
            buf.write(b"%PDF-1.4 fake-single-page")

    module.PdfReader = FakeReader
    module.PdfWriter = FakeWriter
    monkeypatch.setitem(sys.modules, "pypdf", module)


class FakeTransport:
    """Stand-in for the default transport: records calls, canned result.

    Signature mirrors ``ocr_module._default_transport``:
    (url, body, headers, timeout) -> (status, content_type, body_bytes).
    """

    def __init__(self, status=200, content_type="text/plain; charset=utf-8",
                 body=b"", exc=None):
        self.status = status
        self.content_type = content_type
        self.body = body
        self.exc = exc
        self.calls: list[dict] = []

    def __call__(self, url, body, headers, timeout):
        self.calls.append({"url": url, "body": body, "headers": headers, "timeout": timeout})
        if self.exc is not None:
            raise self.exc
        return self.status, self.content_type, self.body


# --- ocr_available ----------------------------------------------------------


def test_ocr_available_false_when_unset(monkeypatch):
    monkeypatch.setattr(settings, "OCR_URL", "")
    assert ocr_available() is False
    monkeypatch.setattr(settings, "OCR_URL", "   ")
    assert ocr_available() is False


def test_ocr_available_true_when_set(monkeypatch):
    monkeypatch.setattr(settings, "OCR_URL", OCR_URL)
    assert ocr_available() is True


# --- ocr_extract: success paths ---------------------------------------------


def test_ocr_extract_text_plain(monkeypatch):
    monkeypatch.setattr(settings, "OCR_URL", OCR_URL)
    monkeypatch.setattr(settings, "OCR_API_KEY", "")
    transport = FakeTransport(body=b"recognized scan text")
    result = ocr_extract(b"%PDF-1.4 data", "scan.pdf", transport=transport)
    assert result == "recognized scan text"
    assert transport.calls[0]["url"] == OCR_URL


def test_ocr_extract_json_response(monkeypatch):
    monkeypatch.setattr(settings, "OCR_URL", OCR_URL)
    transport = FakeTransport(content_type="application/json",
                              body=b'{"text": "json ocr result"}')
    assert ocr_extract(b"data", "f.pdf", transport=transport) == "json ocr result"


def test_ocr_extract_json_without_text_field(monkeypatch):
    monkeypatch.setattr(settings, "OCR_URL", OCR_URL)
    transport = FakeTransport(content_type="application/json", body=b'{"result": "x"}')
    with pytest.raises(OcrError):
        ocr_extract(b"data", "f.pdf", transport=transport)


def test_ocr_extract_unreadable_json(monkeypatch):
    monkeypatch.setattr(settings, "OCR_URL", OCR_URL)
    transport = FakeTransport(content_type="application/json", body=b"{not valid json")
    with pytest.raises(OcrError, match="JSON"):
        ocr_extract(b"data", "f.pdf", transport=transport)


def test_ocr_extract_empty_response_is_empty_string(monkeypatch):
    monkeypatch.setattr(settings, "OCR_URL", OCR_URL)
    transport = FakeTransport(body=b"")
    assert ocr_extract(b"data", "f.pdf", transport=transport) == ""
    transport2 = FakeTransport(body=b"   \n\t ")
    assert ocr_extract(b"data", "f.pdf", transport=transport2) == ""


# --- ocr_extract: request assembly ------------------------------------------


def test_ocr_extract_multipart_structure(monkeypatch):
    monkeypatch.setattr(settings, "OCR_URL", OCR_URL)
    monkeypatch.setattr(settings, "OCR_API_KEY", "")
    transport = FakeTransport()
    payload = b"%PDF-1.4\nbinary bytes"
    ocr_extract(payload, "quarterly report.pdf", transport=transport)
    call = transport.calls[0]
    content_type = call["headers"]["Content-Type"]
    assert content_type.startswith("multipart/form-data; boundary=")
    boundary = content_type.split("boundary=", 1)[1]
    body = call["body"]
    # byte-level structure: boundary, the "file" field, the filename, the data
    assert body.startswith(f"--{boundary}\r\n".encode())
    assert b'Content-Disposition: form-data; name="file"; filename="quarterly report.pdf"' in body
    assert payload in body
    assert body.endswith(f"\r\n--{boundary}--\r\n".encode())


def test_ocr_extract_filename_sanitized(monkeypatch):
    monkeypatch.setattr(settings, "OCR_URL", OCR_URL)
    monkeypatch.setattr(settings, "OCR_API_KEY", "")
    transport = FakeTransport()
    ocr_extract(b"data", r'..\etc\bad"name.pdf', transport=transport)
    body = transport.calls[0]["body"]
    assert b'name="file"' in body
    # no quotes/backslashes survive into the part header; the basename is kept
    assert b'filename="bad_name.pdf"' in body


def test_ocr_extract_timeout_from_settings(monkeypatch):
    monkeypatch.setattr(settings, "OCR_URL", OCR_URL)
    monkeypatch.setattr(settings, "OCR_TIMEOUT_SEC", 7)
    transport = FakeTransport()
    ocr_extract(b"data", "f.pdf", transport=transport)
    assert transport.calls[0]["timeout"] == 7
    # an explicit timeout wins over the settings value
    ocr_extract(b"data", "f.pdf", timeout=3, transport=transport)
    assert transport.calls[1]["timeout"] == 3


def test_ocr_extract_without_url_raises(monkeypatch):
    monkeypatch.setattr(settings, "OCR_URL", "")
    with pytest.raises(OcrError, match="not configured"):
        ocr_extract(b"data", "f.pdf", transport=FakeTransport())


# --- ocr_extract: error contract and secret isolation ------------------------


def test_ocr_extract_http_error_raises(monkeypatch):
    monkeypatch.setattr(settings, "OCR_URL", OCR_URL)
    for status in (400, 404, 500, 503):
        transport = FakeTransport(status=status, body=b"boom")
        with pytest.raises(OcrError, match=f"HTTP {status}"):
            ocr_extract(b"data", "f.pdf", transport=transport)


def test_ocr_extract_network_error_raises(monkeypatch):
    monkeypatch.setattr(settings, "OCR_URL", OCR_URL)
    transport = FakeTransport(exc=urllib.error.URLError("connection refused"))
    with pytest.raises(OcrError, match="OCR request failed"):
        ocr_extract(b"data", "f.pdf", transport=transport)


def test_ocr_extract_api_key_sent_as_header_and_never_leaked(monkeypatch):
    monkeypatch.setattr(settings, "OCR_URL", OCR_URL)
    key = "super-secret-ocr-key-12345"
    monkeypatch.setattr(settings, "OCR_API_KEY", key)
    # success path: the key travels only in the Authorization header
    transport = FakeTransport(body=b"ok text")
    assert ocr_extract(b"data", "f.pdf", transport=transport) == "ok text"
    assert transport.calls[0]["headers"]["Authorization"] == f"Bearer {key}"
    # error paths: the key must not appear in the error text
    for exc_or_transport in (
        FakeTransport(exc=urllib.error.URLError("connection refused")),
        FakeTransport(status=500),
        FakeTransport(content_type="application/json", body=b"{broken"),
    ):
        with pytest.raises(OcrError) as excinfo:
            ocr_extract(b"data", "f.pdf", transport=exc_or_transport)
        assert key not in str(excinfo.value)
    # without a key no Authorization header is sent at all
    monkeypatch.setattr(settings, "OCR_API_KEY", "")
    transport2 = FakeTransport()
    ocr_extract(b"data", "f.pdf", transport=transport2)
    assert "Authorization" not in transport2.calls[0]["headers"]


# --- pdf.py per-page OCR fallback ------------------------------------------------
#
# These tests inject a fake pypdf (install_fake_pypdf): the real library is
# optional in this repo (CI runs without it), and the per-page OCR logic under
# test does not depend on how the text layer was parsed. The fake PdfWriter
# re-emits a scanned page as single-page PDF bytes (the deterministic
# sentinel below); the OCR transport is a local fake, no network is used.

SINGLE_PAGE = b"%PDF-1.4 fake-single-page"


def test_pdf_fallback_uses_ocr_per_page(monkeypatch):
    install_fake_pypdf(monkeypatch)  # one page, empty text layer
    monkeypatch.setattr(settings, "OCR_URL", OCR_URL)
    # the recovered text has to clear MIN_CHARS=200 on its own (the total
    # final text is checked at the end, OCR result included)
    recovered = "text recovered by ocr. " * 10
    transport = FakeTransport(body=recovered.encode())
    monkeypatch.setattr(ocr_module, "_default_transport", transport)
    result = extract_pdf(b"%PDF-1.4 fake scan bytes", "scan.pdf")
    assert result == f"=== Page 1 ===\n\n{recovered.strip()}"
    # the single-page re-emission was posted (not the original document),
    # under a per-page part name
    call = transport.calls[0]
    assert SINGLE_PAGE in call["body"]
    assert b'filename="page-1.pdf"' in call["body"]


def test_pdf_fallback_not_called_without_ocr_url(monkeypatch):
    install_fake_pypdf(monkeypatch)
    monkeypatch.setattr(settings, "OCR_URL", "")
    transport = FakeTransport()
    monkeypatch.setattr(ocr_module, "_default_transport", transport)
    with pytest.raises(NoTextLayer):
        extract_pdf(b"%PDF-1.4 fake")
    assert transport.calls == []  # byte-for-byte the historical behaviour


def test_pdf_fallback_ocr_error_does_not_crash(monkeypatch):
    install_fake_pypdf(monkeypatch)
    monkeypatch.setattr(settings, "OCR_URL", OCR_URL)
    transport = FakeTransport(exc=urllib.error.URLError("connection refused"))
    monkeypatch.setattr(ocr_module, "_default_transport", transport)
    # the OcrError is logged inside; the page keeps its raw text and the
    # historical NoTextLayer branch applies (nothing was recovered)
    with pytest.raises(NoTextLayer):
        extract_pdf(b"%PDF-1.4 fake")


def test_pdf_fallback_empty_ocr_result_keeps_history(monkeypatch):
    install_fake_pypdf(monkeypatch)
    monkeypatch.setattr(settings, "OCR_URL", OCR_URL)
    transport = FakeTransport(body=b"")
    monkeypatch.setattr(ocr_module, "_default_transport", transport)
    with pytest.raises(NoTextLayer):
        extract_pdf(b"%PDF-1.4 fake")


def test_pdf_fallback_threshold_is_fixed(monkeypatch):
    # per-page OCR fires only below OCR_MIN_CHARS (16): a 15-char text layer
    # counts as "no usable text" and its page goes to OCR...
    assert OCR_MIN_CHARS == 16
    assert OCR_MAX_PAGES == 200  # the per-file safety cap on OCR calls
    monkeypatch.setattr(settings, "OCR_URL", OCR_URL)
    install_fake_pypdf(monkeypatch, pages=("x" * (OCR_MIN_CHARS - 1),))
    # the OCR result has to clear MIN_CHARS=200 on its own (the total final
    # text is checked at the end, OCR result included)
    recovered = "ocr text. " * 20
    transport = FakeTransport(body=recovered.encode())
    monkeypatch.setattr(ocr_module, "_default_transport", transport)
    assert extract_pdf(b"%PDF-1.4 fake", "short.pdf") == (
        f"=== Page 1 ===\n\n{recovered.strip()}"
    )
    assert len(transport.calls) == 1
    # ... while an 18-char text layer is kept as-is (the total stays below
    # MIN_CHARS=200 -> NoTextLayer, and no second OCR call happens)
    install_fake_pypdf(monkeypatch, pages=("y" * (OCR_MIN_CHARS + 2),))
    with pytest.raises(NoTextLayer):
        extract_pdf(b"%PDF-1.4 fake", "long.pdf")
    assert len(transport.calls) == 1  # no second call for the text-layered PDF